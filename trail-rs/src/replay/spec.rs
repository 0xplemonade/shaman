use super::trace::{Trace, IV};
use serde::Deserialize;
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};

#[derive(Deserialize)]
#[serde(untagged)]
enum Number {
    Integer(i64),
    Text(String),
}

#[derive(Clone, Copy, Default, Deserialize)]
#[serde(try_from = "Number")]
struct Decimal(i64);

impl TryFrom<Number> for Decimal {
    type Error = String;
    fn try_from(n: Number) -> Result<Self, String> {
        match n {
            Number::Integer(i) => Ok(Self(i)),
            Number::Text(s) => s
                .trim()
                .parse()
                .map(Self)
                .map_err(|_| format!("expected an integer, got {s:?}")),
        }
    }
}

#[derive(Clone, Copy, Deserialize)]
#[serde(try_from = "Number")]
struct Word(u32);

impl TryFrom<Number> for Word {
    type Error = String;
    fn try_from(n: Number) -> Result<Self, String> {
        match n {
            Number::Integer(i) => u32::try_from(i)
                .map(Self)
                .map_err(|_| format!("word out of range: {i}")),
            Number::Text(s) => {
                let hex = s.trim();
                let hex = hex.strip_prefix("0x").or_else(|| hex.strip_prefix("0X")).unwrap_or(hex);
                u32::from_str_radix(hex, 16)
                    .map(Self)
                    .map_err(|_| format!("invalid hexadecimal word {s:?}"))
            }
        }
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "kebab-case")]
enum EntryMode {
    Iv,
    Free,
    FreePair,
}

#[derive(Deserialize)]
#[serde(untagged, deny_unknown_fields)]
enum Entry {
    Mode(EntryMode),
    Fixed {
        #[serde(rename = "L")]
        left: [Word; 8],
        #[serde(rename = "R")]
        right: [Word; 8],
    },
}

impl Default for Entry {
    fn default() -> Self {
        Entry::Mode(EntryMode::Iv)
    }
}

// For each bit, a set of allowed concrete pairs. Bit (2 * left + right)
// represents that observation. Overlapping requirements intersect the sets.
type Masks = [u8; 32];
const ANY: u8 = 0b1111;
const EQUAL: u8 = 0b1001;
const DIFFERENT: u8 = 0b0110;

fn observed(left: u32, right: u32, bit: usize) -> u8 {
    let pair = (((left >> bit) & 1) << 1) | ((right >> bit) & 1);
    1 << pair
}

fn bit_conditions(row: &str) -> Result<Masks, String> {
    if row.len() != 32 {
        return Err(format!("expected a row of 32 bit conditions, got {row:?}"));
    }
    let mut masks = [ANY; 32];
    for (mask, c) in masks.iter_mut().zip(row.bytes().rev()) {
        *mask = match c {
            b'?' => ANY,
            b'-' => EQUAL,
            b'x' => DIFFERENT,
            b'0' => 1,
            b'n' => 2,
            b'u' => 4,
            b'1' => 8,
            _ => return Err(format!("unknown bit condition in {row:?}")),
        };
    }
    Ok(masks)
}

#[derive(Deserialize)]
#[serde(untagged, deny_unknown_fields)]
enum WordRule {
    Mode(String),
    Xor {
        xor: Word,
    },
    Gc {
        gc: String,
    },
    Fixed {
        #[serde(rename = "L")]
        left: Word,
        #[serde(rename = "R")]
        right: Word,
    },
}

impl WordRule {
    fn allowed(&self) -> Result<Masks, String> {
        match self {
            Self::Mode(mode) if mode == "common" => Ok([EQUAL; 32]),
            Self::Mode(mode) if mode == "free" => Ok([ANY; 32]),
            Self::Mode(mode) => Err(format!("unknown word condition {mode:?}")),
            Self::Xor { xor } => Ok(std::array::from_fn(|b| {
                if (xor.0 >> b) & 1 == 0 {
                    EQUAL
                } else {
                    DIFFERENT
                }
            })),
            Self::Gc { gc } => bit_conditions(gc),
            Self::Fixed { left, right } => Ok(std::array::from_fn(|b| observed(left.0, right.0, b))),
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd, Deserialize)]
enum Register {
    W,
    A,
    E,
}

impl Register {
    fn value(self, trace: &Trace, i: i64) -> u32 {
        match self {
            Self::W => trace.w[i as usize],
            Self::A => trace.a[(i + 4) as usize],
            Self::E => trace.e[(i + 4) as usize],
        }
    }
}

type Rows = BTreeMap<Register, BTreeMap<i64, String>>;

struct RowChecks {
    rounds: usize,
    rows: BTreeMap<(Register, i64), Masks>,
}

impl RowChecks {
    fn new(rounds: usize) -> Self {
        Self {
            rounds,
            rows: BTreeMap::new(),
        }
    }

    fn require(&mut self, reg: Register, i: i64, allowed: Masks) -> Result<(), String> {
        let start = if reg == Register::W { 0 } else { -4 };
        if !(start..self.rounds as i64).contains(&i) {
            return Err(format!("{reg:?}_{i} is not a word of this spec"));
        }
        let old = self.rows.entry((reg, i)).or_insert([ANY; 32]);
        for (bit, (mask, new)) in old.iter_mut().zip(allowed).enumerate() {
            *mask &= new;
            if *mask == 0 {
                return Err(format!("conflicting conditions on {reg:?}_{i} bit {bit}"));
            }
        }
        Ok(())
    }

    fn read_rows(&mut self, rows: &Rows) -> Result<(), String> {
        for (&reg, rows) in rows {
            for (&i, row) in rows {
                self.require(reg, i, bit_conditions(row)?)?;
            }
        }
        Ok(())
    }

    fn equal_state(&mut self, k: i64) -> Result<(), String> {
        if !(0..=self.rounds as i64).contains(&k) {
            return Err(format!("state_equal {k} outside 0..{}", self.rounds));
        }
        for i in k - 4..k {
            self.require(Register::A, i, [EQUAL; 32])?;
            self.require(Register::E, i, [EQUAL; 32])?;
        }
        Ok(())
    }

    fn failures(&self, left: &Trace, right: &Trace) -> Vec<String> {
        let mut failed = Vec::new();
        let entries: Vec<_> = self.rows.iter().collect();
        for chunk in entries.chunks(16) {
            let mut l_arr = [0u32; 16];
            let mut r_arr = [0u32; 16];
            let mut p0 = [u32::MAX; 16];
            let mut p1 = [u32::MAX; 16];
            let mut p2 = [u32::MAX; 16];
            let mut p3 = [u32::MAX; 16];
            for (k, (&(reg, i), masks)) in chunk.iter().enumerate() {
                l_arr[k] = reg.value(left, i);
                r_arr[k] = reg.value(right, i);
                let (mut b0, mut b1, mut b2, mut b3) = (0u32, 0u32, 0u32, 0u32);
                for (bit, &m) in masks.iter().enumerate() {
                    let bit_mask = 1u32 << bit;
                    if m & 1 != 0 { b0 |= bit_mask; }
                    if m & 2 != 0 { b1 |= bit_mask; }
                    if m & 4 != 0 { b2 |= bit_mask; }
                    if m & 8 != 0 { b3 |= bit_mask; }
                }
                p0[k] = b0;
                p1[k] = b1;
                p2[k] = b2;
                p3[k] = b3;
            }
            let mut fail_mask = crate::simd::check_bitplanes_16(&l_arr, &r_arr, &p0, &p1, &p2, &p3)
                & ((1u32 << chunk.len()) - 1) as u16;
            while fail_mask != 0 {
                let k = fail_mask.trailing_zeros() as usize;
                fail_mask &= fail_mask - 1;
                let &(reg, i) = chunk[k].0;
                failed.push(format!("{reg:?}_{i}"));
            }
        }
        failed
    }
}

#[derive(Deserialize)]
struct RecordedTrail {
    file: PathBuf,
    #[serde(default)]
    offset: Decimal,
    #[serde(default)]
    swap_signs: bool,
    #[serde(rename = "as", default)]
    usage: String,
}

// Read the difference and sign bits in a saved STP counterexample.
fn recorded_bit(after_assert: &str) -> Option<(Register, bool, i64, usize, bool)> {
    let (body, _) = after_assert.split_once(");")?;
    let (name, value) = body.split_once('=')?;
    let mut parts = name.trim().split('_');
    let (reg, sign) = match parts.next()? {
        "wd" => (Register::W, false),
        "wv" => (Register::W, true),
        "xd" => (Register::A, false),
        "xv" => (Register::A, true),
        "yd" => (Register::E, false),
        "yv" => (Register::E, true),
        _ => return None,
    };
    let row = parts.next()?.parse().ok()?;
    let bit = parts.next()?.parse().ok()?;
    let value = match value.trim() {
        "0b0" | "0x0" => false,
        "0b1" | "0x1" => true,
        _ => return None,
    };
    parts.next().is_none().then_some((reg, sign, row, bit, value))
}

impl RecordedTrail {
    fn check_rows(&self, dir: &Path, rows: &mut RowChecks) -> Result<(), String> {
        #[derive(Default)]
        struct SavedBit {
            difference: Option<bool>,
            sign: bool,
        }
        let path = dir.join(&self.file);
        let error = |e| format!("{}: {e}", path.display());
        let file = File::open(&path).map_err(error)?;
        let mut bits = BTreeMap::new();
        for line in BufReader::new(file).lines() {
            let line = line.map_err(error)?;
            if let Some((reg, is_sign, row, bit, value)) = line.split("ASSERT(").skip(1).find_map(recorded_bit) {
                let entry: &mut SavedBit = bits.entry((reg, row, bit)).or_default();
                if is_sign {
                    entry.sign = value;
                } else {
                    entry.difference = Some(value);
                }
            }
        }
        for ((reg, i, bit), SavedBit { difference, sign }) in bits {
            let Some(difference) = difference else { continue };
            if bit >= 32 {
                return Err(format!("invalid bit {bit} of {reg:?}_{i}"));
            }
            let mut allowed = [ANY; 32];
            allowed[bit] = if !difference {
                EQUAL
            } else if sign ^ self.swap_signs {
                4
            } else {
                2
            };
            let shifted = i.checked_add(self.offset.0).ok_or("row offset overflow")?;
            rows.require(reg, shifted, allowed)?;
        }
        Ok(())
    }
}

#[derive(Deserialize)]
struct Cap {
    words: [Decimal; 2],
    max: Decimal,
}

#[derive(Deserialize)]
struct Active {
    words: [Decimal; 2],
    min: Decimal,
}

#[derive(Deserialize)]
pub(super) struct Spec {
    rounds: Decimal,
    #[serde(default)]
    entry: Entry,
    #[serde(default)]
    words: BTreeMap<String, WordRule>,
    #[serde(default)]
    state_equal: Vec<Decimal>,
    #[serde(default)]
    rows: Rows,
    #[serde(default)]
    assume: Rows,
    autosha2: Option<RecordedTrail>,
    #[serde(default)]
    mod_zero: Vec<Vec<(Decimal, Decimal)>>,
    #[serde(default)]
    weight_caps: Vec<Cap>,
    #[serde(default)]
    active: Vec<Active>,
}

impl Spec {
    pub fn rounds(&self) -> Result<usize, String> {
        if !(16..=64).contains(&self.rounds.0) {
            return Err("rounds must be 16..64".into());
        }
        Ok(self.rounds.0 as usize)
    }

    fn check_rows(
        &self,
        dir: &Path,
        left: &Trace,
        right: &Trace,
        checks: &mut BTreeMap<String, bool>,
    ) -> Result<(), String> {
        let mut rows = RowChecks::new(left.w.len());
        let mut assumed = RowChecks::new(left.w.len());
        let cv_l = left.state(0);
        let cv_r = right.state(0);
        match &self.entry {
            Entry::Mode(EntryMode::FreePair) => {}
            Entry::Mode(mode) => {
                rows.equal_state(0)?;
                let valid = cv_l == cv_r && (matches!(mode, EntryMode::Free) || cv_l == IV);
                checks.insert("entry".into(), valid);
            }
            Entry::Fixed { left, right } => {
                checks.insert("entry".into(), left.map(|x| x.0) == cv_l && right.map(|x| x.0) == cv_r);
                for (j, (l, r)) in left.iter().zip(right).enumerate() {
                    let reg = if j < 4 { Register::A } else { Register::E };
                    rows.require(reg, -1 - (j % 4) as i64, std::array::from_fn(|b| observed(l.0, r.0, b)))?;
                }
            }
        }
        for (key, rule) in &self.words {
            let (lo, hi) = key.split_once('-').unwrap_or((key, key));
            let index = |s: &str| s.parse::<usize>().map_err(|_| format!("invalid word range {key:?}"));
            let (lo, hi) = (index(lo)?, index(hi)?);
            if lo > hi || hi >= left.w.len() {
                return Err(format!("word range {key:?} outside schedule"));
            }
            let allowed = rule.allowed()?;
            for i in lo..=hi {
                rows.require(Register::W, i as i64, allowed)?;
            }
        }
        for &Decimal(k) in &self.state_equal {
            rows.equal_state(k)?;
            checks.insert(format!("S{k}_equal"), left.state(k as usize) == right.state(k as usize));
        }
        rows.read_rows(&self.rows)?;
        assumed.read_rows(&self.assume)?;
        if let Some(trail) = &self.autosha2 {
            trail.check_rows(
                dir,
                if trail.usage == "assume" {
                    &mut assumed
                } else {
                    &mut rows
                },
            )?;
        }
        let failed = rows.failures(left, right);
        checks.insert("word_and_row_conditions".into(), failed.is_empty());
        for key in failed {
            checks.insert(key, false);
        }
        if !assumed.rows.is_empty() {
            checks.insert("assumed_conditions".into(), assumed.failures(left, right).is_empty());
        }
        Ok(())
    }

    fn check_mod_zero(&self, left: &Trace, right: &Trace, checks: &mut BTreeMap<String, bool>) -> Result<(), String> {
        for terms in &self.mod_zero {
            if terms.is_empty() {
                return Err("mod_zero: expected at least one word".into());
            }
            let mut sum = 0u32;
            let mut name = "mod_zero".to_owned();
            for &(Decimal(i), Decimal(sign)) in terms {
                if !(0..self.rounds.0).contains(&i) {
                    return Err(format!("mod_zero: W{i} outside schedule"));
                }
                let difference = right.w[i as usize].wrapping_sub(left.w[i as usize]);
                sum = if sign > 0 {
                    sum.wrapping_add(difference)
                } else {
                    sum.wrapping_sub(difference)
                };
                name.push_str(&format!("_{}W{i}", if sign > 0 { '+' } else { '-' }));
            }
            checks.insert(name, sum == 0);
        }
        Ok(())
    }

    pub fn inspect(
        &self,
        dir: &Path,
        left: &Trace,
        right: &Trace,
        checks: &mut BTreeMap<String, bool>,
    ) -> Result<BTreeMap<String, u32>, String> {
        self.check_rows(dir, left, right, checks)?;
        self.check_mod_zero(left, right, checks)?;
        let mut weights = BTreeMap::new();
        let caps = self.weight_caps.iter().map(|c| (c.words, c.max, false));
        let minimums = self.active.iter().map(|c| (c.words, c.min, true));
        for ([Decimal(lo), Decimal(hi)], Decimal(bound), minimum) in caps.chain(minimums) {
            if lo < 0 || hi < lo || hi >= self.rounds.0 {
                return Err(format!("weight range {lo}..{hi} outside schedule"));
            }
            let lo_u = lo as usize;
            let hi_u = hi as usize;
            let count: u32 = crate::simd::xor_popcnt_u32(&left.w[lo_u..=hi_u], &right.w[lo_u..=hi_u]);
            let name = format!("W{lo}..W{hi}");
            let (op, valid) = if minimum {
                (">=", i64::from(count) >= bound)
            } else {
                ("<=", i64::from(count) <= bound)
            };
            checks.insert(format!("weight_{name}{op}{bound}"), valid);
            weights.insert(name, count);
        }
        Ok(weights)
    }
}
