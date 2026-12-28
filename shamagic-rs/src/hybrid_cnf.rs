//! Pure-Rust Hybrid Message-Expansion CNF Appender (`--mode append-exp` / `--mode append-exp40`).
//!
//! Takes a compact `pairspec -r R_S` CNF (e.g. R_S = 17 for 8R or R_S = 20 for 11R, or chained
//! output of a prior `append-exp` run) and appends ONLY the message expansion `W[w_start..target_order-1]`
//! (`s0`, `s1`, `add.W.r0`, `add.W.r1`, `W`, plus `d = f ^ g` and `gc.spec` W-masks) in
//! `shaman`'s exact variable naming and 2-carry adder format, setting:
//!   `c order <target_order>`
//!   `c state_steps <R_S>`
//!
//! v0.2 upgrades & soundness fixes:
//!   - Generalized to `target_order in 17..=64` (R=40..64) and `nin in 4..=7` with `OnceLock` cache.
//!   - Full DIMACS clause-body scan: never trusts stale `old_vars`/`old_clauses`; detects unterminated
//!     final clauses; rejects literal `0` / invalid or overlapping `W_i_*` variable blocks / collisions.
//!   - Preserves original `c state_steps` and strips stale `c order` / `c state_steps` for safe chaining
//!     (`16 -> 17 -> 18 -> ... -> 45`).
//!   - Whitespace-safe `c order` / `c state_steps` / `p cnf` parsing matching `src/model.cpp` (`sscanf`).
//!   - Single-unit emission for 2-value masks `{3, 5, 10, 12}` and safe atomic temp-file + rename output.

use crate::encoder::{BIT_00, BIT_01, BIT_10, BIT_11, MASK_ALL, MASK_EQ, MASK_X};
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

/// A cube `(mask, val)` over `k <= 10` variables: matches assignment `a` iff `(a & mask) == val`.
/// Encodes the blocking clause falsified iff `(a & mask) == val`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct ClauseTemplate {
    pub mask: u16,
    pub val: u16,
}

static TPL_CACHE_4: OnceLock<Vec<ClauseTemplate>> = OnceLock::new();
static TPL_CACHE_5: OnceLock<Vec<ClauseTemplate>> = OnceLock::new();
static TPL_CACHE_6: OnceLock<Vec<ClauseTemplate>> = OnceLock::new();
static TPL_CACHE_7: OnceLock<Vec<ClauseTemplate>> = OnceLock::new();

/// Returns a cached exact prime-implicant CNF template for `nin in 4..=7`.
pub fn get_adder_column_clauses(nin: usize) -> &'static [ClauseTemplate] {
    match nin {
        4 => TPL_CACHE_4.get_or_init(|| build_adder_column_clauses(4)),
        5 => TPL_CACHE_5.get_or_init(|| build_adder_column_clauses(5)),
        6 => TPL_CACHE_6.get_or_init(|| build_adder_column_clauses(6)),
        7 => TPL_CACHE_7.get_or_init(|| build_adder_column_clauses(7)),
        _ => panic!("expected nin in 4..=7, got {nin}"),
    }
}

/// Build an exact, auxiliary-variable-free prime-implicant CNF cover for a
/// SHA-256 2-carry adder column with `nin` input bits (`4..=7`) and
/// 3 output bits `(z, r0, r1)` at bit indices `nin, nin+1, nin+2`:
///   `popcount(inputs) == z + 2*r0 + 4*r1`.
pub fn build_adder_column_clauses(nin: usize) -> Vec<ClauseTemplate> {
    assert!((4..=7).contains(&nin), "expected nin in 4..=7, got {nin}");
    let k = nin + 3;
    let total = 1usize << k;
    let in_mask = (1usize << nin) - 1;

    let is_valid = |a: usize| -> bool {
        let s = (a & in_mask).count_ones() as usize;
        let rhs = ((a >> nin) & 1) + 2 * ((a >> (nin + 1)) & 1) + 4 * ((a >> (nin + 2)) & 1);
        s == rhs
    };

    let mut forbidden = vec![false; total];
    let mut level: Vec<(u16, u16)> = Vec::new();
    let full_mask = ((1u32 << k) - 1) as u16;
    for a in 0..total {
        if !is_valid(a) {
            forbidden[a] = true;
            level.push((full_mask, a as u16));
        }
    }

    // Quine-McCluskey merging with early dedup per level.
    let mut primes: Vec<(u16, u16)> = Vec::new();
    while !level.is_empty() {
        level.sort_unstable();
        level.dedup();
        let mut used = vec![false; level.len()];
        let mut next: Vec<(u16, u16)> = Vec::new();
        // Since `level` is sorted by `(mask, val)`, identical masks are contiguous!
        let mut grp_start = 0usize;
        while grp_start < level.len() {
            let m = level[grp_start].0;
            let mut grp_end = grp_start + 1;
            while grp_end < level.len() && level[grp_end].0 == m {
                grp_end += 1;
            }
            for i in grp_start..grp_end {
                let v1 = level[i].1;
                for j in (i + 1)..grp_end {
                    let v2 = level[j].1;
                    let diff = v1 ^ v2;
                    if diff.count_ones() == 1 {
                        used[i] = true;
                        used[j] = true;
                        let nm = m & !diff;
                        let nv = v1 & nm;
                        next.push((nm, nv));
                    }
                }
            }
            grp_start = grp_end;
        }
        for (i, &c) in level.iter().enumerate() {
            if !used[i] {
                primes.push(c);
            }
        }
        next.sort_unstable();
        next.dedup();
        level = next;
    }
    primes.sort_unstable();
    primes.dedup();

    let mut covered = vec![false; total];
    let mut remaining = 0usize;
    for a in 0..total {
        if forbidden[a] {
            remaining += 1;
        } else {
            covered[a] = true;
        }
    }

    let prime_cov: Vec<Vec<usize>> = primes
        .iter()
        .map(|&(m, v)| (0..total).filter(|&a| ((a as u16) & m) == v).collect())
        .collect();

    let mut chosen: Vec<ClauseTemplate> = Vec::new();
    let mut picked = vec![false; primes.len()];
    let mut changed = true;
    while changed && remaining > 0 {
        changed = false;
        for a in 0..total {
            if covered[a] {
                continue;
            }
            let mut count = 0usize;
            let mut who = 0usize;
            for (pi, &(m, v)) in primes.iter().enumerate() {
                if !picked[pi] && ((a as u16) & m) == v {
                    count += 1;
                    who = pi;
                    if count > 1 {
                        break;
                    }
                }
            }
            if count == 1 {
                picked[who] = true;
                chosen.push(ClauseTemplate {
                    mask: primes[who].0,
                    val: primes[who].1,
                });
                for &x in &prime_cov[who] {
                    if !covered[x] {
                        covered[x] = true;
                        remaining -= 1;
                    }
                }
                changed = true;
            }
        }
    }

    while remaining > 0 {
        let mut best_pi = usize::MAX;
        let mut best_score = (0usize, 0i32);
        for (pi, &(m, _)) in primes.iter().enumerate() {
            if picked[pi] {
                continue;
            }
            let mut gain = 0usize;
            for &x in &prime_cov[pi] {
                if !covered[x] {
                    gain += 1;
                }
            }
            if gain == 0 {
                continue;
            }
            let score = (gain, -(m.count_ones() as i32));
            if best_pi == usize::MAX || score > best_score {
                best_score = score;
                best_pi = pi;
            }
        }
        assert!(best_pi != usize::MAX, "failed to cover all forbidden minterms");
        picked[best_pi] = true;
        chosen.push(ClauseTemplate {
            mask: primes[best_pi].0,
            val: primes[best_pi].1,
        });
        for &x in &prime_cov[best_pi] {
            if !covered[x] {
                covered[x] = true;
                remaining -= 1;
            }
        }
    }

    // Exactness self-check over all 2^k truth assignments.
    for a in 0..total {
        let mut sat = true;
        for ct in &chosen {
            if ((a as u16) & ct.mask) == ct.val {
                sat = false;
                break;
            }
        }
        assert_eq!(
            sat,
            is_valid(a),
            "adder clause table mismatch for nin={nin} assignment={a:#x}"
        );
    }

    chosen
}

#[inline]
fn push_i32(out: &mut Vec<u8>, v: i32) {
    let mut buf = [0u8; 16];
    let mut n = 0usize;
    let mut u = if v < 0 {
        out.push(b'-');
        v.unsigned_abs()
    } else {
        v as u32
    };
    if u == 0 {
        out.push(b'0');
        return;
    }
    while u > 0 {
        buf[n] = b'0' + (u % 10) as u8;
        u /= 10;
        n += 1;
    }
    while n > 0 {
        n -= 1;
        out.push(buf[n]);
    }
}

fn emit_clause(out: &mut Vec<u8>, lits: &[i32], count: &mut usize) {
    for &l in lits {
        debug_assert!(l != 0 && l != i32::MIN, "invalid literal {l} in emit_clause");
        push_i32(out, l);
        out.push(b' ');
    }
    out.extend_from_slice(b"0\n");
    *count += 1;
}

fn emit_xor2_eq(out: &mut Vec<u8>, z: i32, a: i32, b: i32, count: &mut usize) {
    emit_clause(out, &[-a, -b, -z], count);
    emit_clause(out, &[a, b, -z], count);
    emit_clause(out, &[a, -b, z], count);
    emit_clause(out, &[-a, b, z], count);
}

fn emit_xor3_eq(out: &mut Vec<u8>, z: i32, a: i32, b: i32, c: i32, count: &mut usize) {
    emit_clause(out, &[a, b, c, -z], count);
    emit_clause(out, &[a, -b, -c, -z], count);
    emit_clause(out, &[-a, b, -c, -z], count);
    emit_clause(out, &[-a, -b, c, -z], count);
    emit_clause(out, &[-a, -b, -c, z], count);
    emit_clause(out, &[-a, b, c, z], count);
    emit_clause(out, &[a, -b, c, z], count);
    emit_clause(out, &[a, b, -c, z], count);
}

fn emit_template_clauses(
    out: &mut Vec<u8>,
    vars: &[i32],
    templates: &[ClauseTemplate],
    count: &mut usize,
) {
    assert!(vars.len() <= 16, "vars.len()={} exceeds template buffer 16", vars.len());
    let mut buf = [0i32; 16];
    for ct in templates {
        let mut n = 0usize;
        for (j, &v) in vars.iter().enumerate() {
            if ((ct.mask >> j) & 1) != 0 {
                buf[n] = if ((ct.val >> j) & 1) != 0 { -v } else { v };
                n += 1;
            }
        }
        emit_clause(out, &buf[..n], count);
    }
}

fn emit_bit_mask(
    out: &mut Vec<u8>,
    f: i32,
    g: i32,
    d: i32,
    mask: u8,
    count: &mut usize,
) -> Result<(), String> {
    if mask == 0 || mask > MASK_ALL {
        return Err(format!("invalid 16-state mask {mask:#x} in append_exp"));
    }
    if mask == MASK_ALL {
        return Ok(());
    }
    match mask {
        BIT_00 => {
            emit_clause(out, &[-f], count);
            emit_clause(out, &[-g], count);
            emit_clause(out, &[-d], count);
        }
        BIT_11 => {
            emit_clause(out, &[f], count);
            emit_clause(out, &[g], count);
            emit_clause(out, &[-d], count);
        }
        BIT_10 => {
            emit_clause(out, &[f], count);
            emit_clause(out, &[-g], count);
            emit_clause(out, &[d], count);
        }
        BIT_01 => {
            emit_clause(out, &[-f], count);
            emit_clause(out, &[g], count);
            emit_clause(out, &[d], count);
        }
        MASK_EQ => {
            emit_clause(out, &[-d], count);
        }
        MASK_X => {
            emit_clause(out, &[d], count);
        }
        3 => emit_clause(out, &[-f], count),
        5 => emit_clause(out, &[-g], count),
        10 => emit_clause(out, &[g], count),
        12 => emit_clause(out, &[f], count),
        _ => {
            if (mask & BIT_00) == 0 {
                emit_clause(out, &[f, g], count);
            }
            if (mask & BIT_01) == 0 {
                emit_clause(out, &[f, -g], count);
            }
            if (mask & BIT_10) == 0 {
                emit_clause(out, &[-f, g], count);
            }
            if (mask & BIT_11) == 0 {
                emit_clause(out, &[-f, -g], count);
            }
        }
    }
    Ok(())
}

#[derive(Clone, Debug)]
pub struct AppendStats {
    pub state_steps: usize,
    pub w_start: usize,
    pub target_order: usize,
    pub old_vars: usize,
    pub new_vars: usize,
    pub old_clauses: usize,
    pub new_clauses: usize,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum LineKind {
    Header,
    OrderComment,
    StateStepsComment,
    ShowComment,
    Other,
}

/// Classifies a DIMACS line using whitespace-safe tokenization matching `src/model.cpp`'s `sscanf`.
fn classify_line(line: &str) -> LineKind {
    let trimmed = line.trim_start();
    if trimmed.is_empty() {
        return LineKind::Other;
    }
    let mut it = trimmed.split_whitespace();
    let Some(first) = it.next() else {
        return LineKind::Other;
    };
    if first == "p" {
        if it.next() == Some("cnf") {
            return LineKind::Header;
        }
    } else if first == "c" {
        match it.next() {
            Some("order") => return LineKind::OrderComment,
            Some("state_steps") => return LineKind::StateStepsComment,
            Some("p") if it.next() == Some("show") => return LineKind::ShowComment,
            _ => {}
        }
    }
    LineKind::Other
}

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Append message expansion rounds `w_start..target_order` onto a compact CNF
/// (supporting `target_order in 17..=64` and multi-pass chaining `16 -> 17 -> 18 -> ...`).
pub fn append_exp_cnf(
    in_cnf_path: &str,
    out_cnf_path: &str,
    target_order: usize,
    w_masks: &[[u8; 32]],
) -> Result<AppendStats, String> {
    if !(17..=64).contains(&target_order) {
        return Err(format!(
            "target_order must be in 17..=64, got {target_order}"
        ));
    }
    if w_masks.len() < target_order {
        return Err(format!(
            "w_masks length {} < target_order ({target_order})",
            w_masks.len()
        ));
    }

    let raw_bytes = fs::read(in_cnf_path)
        .map_err(|e| format!("failed to read input CNF '{in_cnf_path}': {e}"))?;
    let content = String::from_utf8_lossy(&raw_bytes);

    let mut header_seen = false;
    let mut header_vars = 0usize;
    let mut _header_clauses = 0usize;
    let mut max_body_var = 0usize;
    let mut actual_old_clauses = 0usize;
    let mut in_clause = false;
    let mut names: HashMap<String, i64> = HashMap::new();

    for (line_no_0, line) in content.lines().enumerate() {
        let line_no = line_no_0 + 1;
        let trimmed = line.trim_start();
        if trimmed.is_empty() {
            continue;
        }
        let first_byte = trimmed.as_bytes()[0];
        if first_byte == b'p' {
            let toks: Vec<&str> = trimmed.split_whitespace().collect();
            if toks.len() < 4 || toks[0] != "p" || toks[1] != "cnf" {
                return Err(format!(
                    "{in_cnf_path}:{line_no}: malformed problem line '{trimmed}'"
                ));
            }
            if header_seen {
                return Err(format!(
                    "{in_cnf_path}:{line_no}: duplicate 'p cnf' header"
                ));
            }
            header_vars = toks[2]
                .parse::<usize>()
                .map_err(|_| format!("{in_cnf_path}:{line_no}: invalid var count '{}'", toks[2]))?;
            _header_clauses = toks[3].parse::<usize>().map_err(|_| {
                format!(
                    "{in_cnf_path}:{line_no}: invalid clause count '{}'",
                    toks[3]
                )
            })?;
            header_seen = true;
            continue;
        }
        if first_byte == b'c' && (trimmed.len() == 1 || trimmed.as_bytes()[1].is_ascii_whitespace())
        {
            // Match src/model.cpp's `sscanf(line, "c %s %d", k, &num)` whitespace semantics
            // (allowing leading spaces, tabs, multiple spaces, and trailing `# ...` comments).
            let rest = trimmed[1..].trim_start();
            let mut it = rest.split_whitespace();
            if let (Some(k), Some(v)) = (it.next(), it.next()) {
                let trailing_ok = match it.next() {
                    None => true,
                    Some(t) => t.starts_with('#'),
                };
                if trailing_ok {
                    if let Ok(num) = v.parse::<i64>() {
                        if k == "quotient_model" && num != 0 {
                            return Err(format!(
                                "{in_cnf_path}:{line_no}: cannot apply plain Nejati append-exp to a quotient_model CNF"
                            ));
                        }
                        if (k == "order" || k == "state_steps")
                            && (num < 0 || num >= (i32::MAX - 64) as i64)
                        {
                            return Err(format!(
                                "{in_cnf_path}:{line_no}: invalid 'c {k} {num}' (must be in 0..{})",
                                i32::MAX - 64
                            ));
                        }
                        names.insert(k.to_string(), num);
                    }
                }
            }
            continue;
        }
        if first_byte == b'x' {
            return Err(format!(
                "{in_cnf_path}:{line_no}: unsupported inline XOR clause ('x ...')"
            ));
        }

        // Clause body line: parse every literal, track true max var & 0-termination!
        for tok in trimmed.split_whitespace() {
            let lit = tok.parse::<i32>().map_err(|_| {
                format!("{in_cnf_path}:{line_no}: invalid clause literal '{tok}'")
            })?;
            if lit == i32::MIN {
                return Err(format!("{in_cnf_path}:{line_no}: invalid literal i32::MIN"));
            }
            if lit == 0 {
                actual_old_clauses += 1;
                in_clause = false;
            } else {
                in_clause = true;
                max_body_var = max_body_var.max(lit.unsigned_abs() as usize);
            }
        }
    }

    if !header_seen {
        return Err(format!("missing 'p cnf' header in {in_cnf_path}"));
    }
    if in_clause {
        return Err(format!(
            "{in_cnf_path}: unterminated final clause (missing trailing 0)"
        ));
    }

    let w_start_i64 = *names
        .get("order")
        .ok_or_else(|| format!("missing 'c order' comment in {in_cnf_path}"))?;
    let state_steps_i64 = names.get("state_steps").copied().unwrap_or(w_start_i64);
    let w_start = w_start_i64 as usize;
    let state_steps = state_steps_i64 as usize;

    if state_steps < 16 || state_steps > w_start || w_start >= target_order {
        return Err(format!(
            "invalid order/state_steps: state_steps={state_steps}, order={w_start}, target_order={target_order} (need 16 <= state_steps <= order < target_order <= 64)"
        ));
    }

    // Never trust stale header `old_vars` if clause body uses higher variables!
    let true_old_vars = header_vars.max(max_body_var);
    let max_allowed_var = (i32::MAX - 64) as usize;
    if true_old_vars > max_allowed_var {
        return Err(format!(
            "input CNF variable count {true_old_vars} exceeds safe i32 limit {max_allowed_var}"
        ));
    }

    // Reject colliding pre-existing variable names in the rounds we are about to append.
    for i in w_start..target_order {
        for name in [
            format!("W_{i}_f"),
            format!("W_{i}_g"),
            format!("DW_{i}_g"),
            format!("s0_{i}_f"),
            format!("s1_{i}_f"),
            format!("add.W.r0_{i}_f"),
            format!("add.W.r1_{i}_f"),
        ] {
            if names.contains_key(&name) {
                return Err(format!(
                    "input CNF already defines '{name}' in appended range {w_start}..{target_order}"
                ));
            }
        }
    }

    // Validate every W_i_f / W_i_g / DW_i_g base (>= 1, base+31 <= true_old_vars, pairwise disjoint!).
    let mut w_f = vec![0i32; target_order];
    let mut w_g = vec![0i32; target_order];
    let mut w_d = vec![0i32; target_order];
    let mut used_blocks: Vec<(usize, usize, String)> = Vec::with_capacity(w_start * 3);

    for i in 0..w_start {
        let specs = [
            (format!("W_{i}_f"), &mut w_f[i]),
            (format!("W_{i}_g"), &mut w_g[i]),
            (format!("DW_{i}_g"), &mut w_d[i]),
        ];
        for (name, dst) in specs {
            let base = *names
                .get(&name)
                .ok_or_else(|| format!("missing '{name}' comment in {in_cnf_path}"))?;
            if base <= 0 {
                return Err(format!(
                    "invalid variable base '{name} {base}': must be >= 1 (0 would corrupt clauses)"
                ));
            }
            let base_u = base as usize;
            let end_u = base_u
                .checked_add(31)
                .ok_or_else(|| format!("variable block '{name} {base}' overflows"))?;
            if end_u > true_old_vars {
                return Err(format!(
                    "variable block '{name}' ({base_u}..={end_u}) exceeds input CNF var bound {true_old_vars}"
                ));
            }
            used_blocks.push((base_u, end_u, name));
            *dst = base as i32;
        }
    }

    // Check pairwise disjointness of all 32-variable W blocks (O(N log N)).
    used_blocks.sort_unstable_by_key(|&(lo, hi, _)| (lo, hi));
    for win in used_blocks.windows(2) {
        let (lo1, hi1, ref n1) = win[0];
        let (lo2, hi2, ref n2) = win[1];
        if lo2 <= hi1 {
            return Err(format!(
                "overlapping variable blocks '{n1}' ({lo1}..={hi1}) and '{n2}' ({lo2}..={hi2})"
            ));
        }
    }

    let rounds_added = target_order - w_start;
    let added_vars = rounds_added
        .checked_mul(15 * 32)
        .ok_or_else(|| "variable count overflow".to_string())?;
    let new_vars_usize = true_old_vars
        .checked_add(added_vars)
        .ok_or_else(|| "variable count overflow".to_string())?;
    if new_vars_usize > max_allowed_var {
        return Err(format!(
            "output CNF variable count {new_vars_usize} exceeds safe i32 limit {max_allowed_var}"
        ));
    }

    let tpl4 = get_adder_column_clauses(4);
    let tpl5 = get_adder_column_clauses(5);
    let tpl6 = get_adder_column_clauses(6);

    let mut next_var = (true_old_vars as i32) + 1;
    let mut alloc_word = || -> i32 {
        let base = next_var;
        next_var += 32;
        base
    };

    let mut added_clauses: Vec<u8> = Vec::with_capacity(rounds_added * 256 * 1024);
    let mut added_comments: Vec<u8> = Vec::with_capacity(rounds_added * 1024);
    let mut added_count = 0usize;

    for i in w_start..target_order {
        let wf = alloc_word();
        let wg = alloc_word();
        let wd = alloc_word();
        let s0f = alloc_word();
        let s0g = alloc_word();
        let s0d = alloc_word();
        let s1f = alloc_word();
        let s1g = alloc_word();
        let s1d = alloc_word();
        let r0f = alloc_word();
        let r0g = alloc_word();
        let r0d = alloc_word();
        let r1f = alloc_word();
        let r1g = alloc_word();
        let r1d = alloc_word();

        w_f[i] = wf;
        w_g[i] = wg;
        w_d[i] = wd;

        writeln!(added_comments, "c W_{i}_f {wf}").unwrap();
        writeln!(added_comments, "c W_{i}_g {wg}").unwrap();
        writeln!(added_comments, "c DW_{i}_g {wd}").unwrap();
        writeln!(added_comments, "c s0_{i}_f {s0f}").unwrap();
        writeln!(added_comments, "c s0_{i}_g {s0g}").unwrap();
        writeln!(added_comments, "c Ds0_{i}_g {s0d}").unwrap();
        writeln!(added_comments, "c s1_{i}_f {s1f}").unwrap();
        writeln!(added_comments, "c s1_{i}_g {s1g}").unwrap();
        writeln!(added_comments, "c Ds1_{i}_g {s1d}").unwrap();
        writeln!(added_comments, "c add.W.r0_{i}_f {r0f}").unwrap();
        writeln!(added_comments, "c add.W.r0_{i}_g {r0g}").unwrap();
        writeln!(added_comments, "c Dadd.W.r0_{i}_g {r0d}").unwrap();
        writeln!(added_comments, "c add.W.r1_{i}_f {r1f}").unwrap();
        writeln!(added_comments, "c add.W.r1_{i}_g {r1g}").unwrap();
        writeln!(added_comments, "c Dadd.W.r1_{i}_g {r1d}").unwrap();

        // 1. d = f ^ g for all 5 words
        for &(bf, bg, bd) in &[
            (wf, wg, wd),
            (s0f, s0g, s0d),
            (s1f, s1g, s1d),
            (r0f, r0g, r0d),
            (r1f, r1g, r1d),
        ] {
            for j in 0..32 {
                emit_xor2_eq(&mut added_clauses, bd + j, bf + j, bg + j, &mut added_count);
            }
        }

        // 2. s0[i], s1[i], and 4-operand 2-carry adder W[i] = W[i-16] + s0[i] + W[i-7] + s1[i] on both lanes.
        for lane in 0..2 {
            let (w_cur, w16, w15, w7, w2, s0, s1, r0, r1) = if lane == 0 {
                (
                    wf,
                    w_f[i - 16],
                    w_f[i - 15],
                    w_f[i - 7],
                    w_f[i - 2],
                    s0f,
                    s1f,
                    r0f,
                    r1f,
                )
            } else {
                (
                    wg,
                    w_g[i - 16],
                    w_g[i - 15],
                    w_g[i - 7],
                    w_g[i - 2],
                    s0g,
                    s1g,
                    r0g,
                    r1g,
                )
            };

            for j in 0..32i32 {
                let a0 = w15 + ((j + 7) & 31);
                let b0 = w15 + ((j + 18) & 31);
                if j < 29 {
                    emit_xor3_eq(
                        &mut added_clauses,
                        s0 + j,
                        a0,
                        b0,
                        w15 + (j + 3),
                        &mut added_count,
                    );
                } else {
                    emit_xor2_eq(&mut added_clauses, s0 + j, a0, b0, &mut added_count);
                }

                let a1 = w2 + ((j + 17) & 31);
                let b1 = w2 + ((j + 19) & 31);
                if j < 22 {
                    emit_xor3_eq(
                        &mut added_clauses,
                        s1 + j,
                        a1,
                        b1,
                        w2 + (j + 10),
                        &mut added_count,
                    );
                } else {
                    emit_xor2_eq(&mut added_clauses, s1 + j, a1, b1, &mut added_count);
                }

                if j == 0 {
                    let vars = [w16, s0, w7, s1, w_cur, r0, r1];
                    emit_template_clauses(&mut added_clauses, &vars, tpl4, &mut added_count);
                } else if j == 1 {
                    let vars = [w16 + 1, s0 + 1, w7 + 1, s1 + 1, r0, w_cur + 1, r0 + 1, r1 + 1];
                    emit_template_clauses(&mut added_clauses, &vars, tpl5, &mut added_count);
                } else {
                    let vars = [
                        w16 + j,
                        s0 + j,
                        w7 + j,
                        s1 + j,
                        r0 + (j - 1),
                        r1 + (j - 2),
                        w_cur + j,
                        r0 + j,
                        r1 + j,
                    ];
                    emit_template_clauses(&mut added_clauses, &vars, tpl6, &mut added_count);
                }
            }
        }

        // 3. Enforce W[i] differential bit masks (defaults to MASK_ALL = free when unspecified!).
        for j in 0..32 {
            emit_bit_mask(
                &mut added_clauses,
                wf + (j as i32),
                wg + (j as i32),
                wd + (j as i32),
                w_masks[i][j],
                &mut added_count,
            )?;
        }
    }

    let new_vars = (next_var - 1) as usize;
    let new_clauses = actual_old_clauses + added_count;

    // Safe atomic output write: sibling temp file + flush + sync_all + atomic rename!
    let seq = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let tmp_path = format!("{out_cnf_path}.tmp.{}.{seq}", std::process::id());
    let write_res = (|| -> std::io::Result<()> {
        let file = File::create(&tmp_path)?;
        let mut w = BufWriter::with_capacity(1 << 20, file);
        writeln!(w, "p cnf {new_vars} {new_clauses}")?;
        writeln!(w, "c order {target_order}")?;
        writeln!(w, "c state_steps {state_steps}")?;
        let mut show_lines: Vec<&str> = Vec::new();
        for line in content.lines() {
            match classify_line(line) {
                LineKind::Header | LineKind::OrderComment | LineKind::StateStepsComment => {
                    continue;
                }
                LineKind::ShowComment => {
                    show_lines.push(line);
                    continue;
                }
                LineKind::Other => {
                    w.write_all(line.as_bytes())?;
                    w.write_all(b"\n")?;
                }
            }
        }
        w.write_all(&added_clauses)?;
        w.write_all(&added_comments)?;
        for sl in show_lines {
            w.write_all(sl.as_bytes())?;
            w.write_all(b"\n")?;
        }
        w.flush()?;
        w.get_ref().sync_all()?;
        Ok(())
    })();

    if let Err(e) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(format!("failed to write output hybrid CNF '{out_cnf_path}': {e}"));
    }
    if let Err(e) = fs::rename(&tmp_path, out_cnf_path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(format!(
            "failed to atomically rename '{tmp_path}' -> '{out_cnf_path}': {e}"
        ));
    }

    Ok(AppendStats {
        state_steps,
        w_start,
        target_order,
        old_vars: true_old_vars,
        new_vars,
        old_clauses: actual_old_clauses,
        new_clauses,
    })
}

/// Backward-compatible alias for `append_exp_cnf`.
pub fn append_exp40_cnf(
    in_cnf_path: &str,
    out_cnf_path: &str,
    target_order: usize,
    w_masks: &[[u8; 32]],
) -> Result<AppendStats, String> {
    append_exp_cnf(in_cnf_path, out_cnf_path, target_order, w_masks)
}
