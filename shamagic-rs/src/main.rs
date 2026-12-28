//! shamagic-rs v0.2: Native Rust In-Memory Dual-Lane SHA-256 GC SAT Encoder & Engine
//!
//! Combines:
//!   1. Ultra-compact in-memory dual-lane SHA-256 SAT encoder (active rounds `lo..=hi` + `W[16..=exp_hi]`
//!      up to `MAX_ROUNDS = 64`, dynamic `dW[11]`, optional `R42_05FE` `F_14` XOR parity clauses),
//!   2. 16-state generalized-conditions + parameterized `--uf-k 1|2|3|4` Parity Union-Find propagator (`gc2bit`),
//!   3. Multi-threaded Coupled GC+UF+CaDiCaL (`gc`), Warm-Incremental LNS (`lns`), Hybrid CNF Expander
//!      (`append-exp` / `append-exp40`), and Independent JSON Verifier (`verify-json`),
//!   4. Tri-state `SearchResult { Sat, Unsat, Unknown }`, atomic hit-JSON export with stdout fallback,
//!      and `stop`-aware CaDiCaL termination.

use shamagic_rs::cadical::{mix_seed, SolveStatus, Solver};
use shamagic_rs::encoder::{
    format_gc_word, r42_05fe_f14_parity_eqs, try_parse_gc_word, CompactModel, CompactSpec,
    F14ParityMode, HitRecord, BIT_00, BIT_01, BIT_10, BIT_11, MASK_ALL, MASK_EQ, MASK_X,
};
use shamagic_rs::gc2bit::{w_a, w_e, w_w, GcState, Tables, UfMode};
use shamagic_rs::hybrid_cnf;
use shamagic_rs::sha256::{
    check_dynamic_dw11, expand_rounds, gc_row, sha256_trace, verify_pair_ext, EntryMode, ExitMode,
    VerifyOptions, MAX_ROUNDS,
};
use std::collections::{BTreeMap, HashSet};
use std::fs::{self, File};
use std::io::Write;
use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{mpsc, Arc};
use std::thread;
use std::time::{Duration, Instant};

struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_add(0x9e37_79b9_7f4a_7c15))
    }
    #[inline]
    fn next_u64(&mut self) -> u64 {
        let mut z = self.0;
        self.0 = z.wrapping_add(0x9e37_79b9_7f4a_7c15);
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    #[inline]
    fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }
}

#[inline]
fn splitmix_tid_seed(base: u64, tid: usize) -> u64 {
    let mut z = base ^ (tid as u64).wrapping_add(1).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SearchResult {
    Sat,
    Unsat,
    Unknown,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DefaultWMask {
    Free,
    Eq,
}

#[derive(Clone, Debug)]
struct RunConfig {
    mode: String, // "selftest", "gc", "lns", "append-exp", "append-exp40", "verify-json"
    preset: String,
    spec_path: String,
    in_cnf: String,
    out_cnf: String,
    in_json: String,
    target_order: usize,
    default_w_mask: DefaultWMask,
    out_hit: String,
    threads: usize,
    time_s: f64,
    seed: u64,
    uf_mode: UfMode,
    max_word_hw_a: u32,
    max_hw_a: u32,
    max_word_hw_e: u32,
    a_word_conf: i64,
    e_word_conf: i64,
    leaf_conf: i64,
    near_leaf_open: usize,
    lns_probe_conf: i64,
    lns_probe_ms: u64,
    free_active_w: bool,
    free_w_lo_inclusive: bool,
    dynamic_dw11: bool,
    f14_parities: F14ParityMode,
    force_exit_mode: Option<ExitMode>,
    force_entry_mode: Option<EntryMode>,
    stabilize_portfolio: bool,
}

impl Default for RunConfig {
    fn default() -> Self {
        Self {
            mode: "gc".into(),
            preset: String::new(),
            spec_path: String::new(),
            in_cnf: String::new(),
            out_cnf: String::new(),
            in_json: String::new(),
            target_order: 40,
            default_w_mask: DefaultWMask::Free,
            out_hit: String::new(),
            threads: 1,
            time_s: 60.0,
            seed: 42,
            uf_mode: UfMode::Bits2,
            max_word_hw_a: 9,
            max_hw_a: 30,
            max_word_hw_e: 14,
            a_word_conf: 25,
            e_word_conf: 40,
            leaf_conf: 150_000,
            near_leaf_open: 0,
            lns_probe_conf: 40_000,
            lns_probe_ms: 8_000,
            free_active_w: false,
            free_w_lo_inclusive: false,
            dynamic_dw11: false,
            f14_parities: F14ParityMode::None,
            force_exit_mode: None,
            force_entry_mode: None,
            stabilize_portfolio: false,
        }
    }
}

fn apply_preset(cfg: &mut RunConfig, name: &str) -> Result<(), String> {
    match name {
        "r42-05fe-dyn11" => {
            cfg.preset = name.into();
            cfg.target_order = 42;
            cfg.dynamic_dw11 = true;
            cfg.f14_parities = F14ParityMode::UnionAB;
            cfg.max_word_hw_a = 32;
            cfg.max_hw_a = 999;
            cfg.max_word_hw_e = 32;
            cfg.stabilize_portfolio = true;
            Ok(())
        }
        "r42-fuse30" => {
            cfg.preset = name.into();
            cfg.target_order = 43;
            cfg.force_exit_mode = Some(ExitMode::OpenTail);
            cfg.force_entry_mode = Some(EntryMode::PairCv);
            cfg.max_word_hw_a = 32;
            cfg.max_hw_a = 999;
            cfg.max_word_hw_e = 32;
            cfg.stabilize_portfolio = true;
            Ok(())
        }
        "r42-p7-free8" => {
            cfg.preset = name.into();
            cfg.target_order = 42;
            cfg.free_active_w = true;
            cfg.free_w_lo_inclusive = true;
            cfg.max_word_hw_a = 32;
            cfg.max_hw_a = 999;
            cfg.max_word_hw_e = 32;
            cfg.stabilize_portfolio = true;
            Ok(())
        }
        _ => Err(format!(
            "unknown --preset '{name}'; valid presets: r42-05fe-dyn11, r42-fuse30, r42-p7-free8"
        )),
    }
}

#[derive(Clone)]
struct ParsedSpec {
    compact: CompactSpec,
    acap: [u32; MAX_ROUNDS],
    ecap: [u32; MAX_ROUNDS],
}

fn load_gc_spec(path: &str, cfg: &RunConfig) -> Result<ParsedSpec, String> {
    let txt = fs::read_to_string(path)
        .map_err(|e| format!("failed to read spec file '{path}': {e}"))?;
    let mut lo = 9usize;
    let mut hi = 16usize;
    let mut exp_hi_opt: Option<usize> = None;
    let mut w_default = MASK_EQ;
    let mut w_set = [false; MAX_ROUNDS];
    let mut w_masks: Vec<[u8; 32]> = vec![[MASK_ALL; 32]; MAX_ROUNDS];
    let mut a_masks: Vec<(usize, [u8; 32])> = Vec::new();
    let mut e_masks: Vec<(usize, [u8; 32])> = Vec::new();
    let mut acap = [32u32; MAX_ROUNDS];
    let mut ecap = [32u32; MAX_ROUNDS];
    let mut exit_mode_explicit: Option<ExitMode> = None;
    let mut entry_mode = EntryMode::SharedCv;
    let mut dynamic_dw11 = cfg.dynamic_dw11;
    let mut f14_mode = cfg.f14_parities;

    for (line_no_0, raw_line) in txt.lines().enumerate() {
        let line_no = line_no_0 + 1;
        let line = raw_line.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        let tok: Vec<&str> = line.split_whitespace().collect();
        match tok[0] {
            "LO" => {
                if tok.len() != 2 {
                    return Err(format!("{path}:{line_no}: LO expects 1 argument"));
                }
                lo = tok[1]
                    .parse()
                    .map_err(|_| format!("{path}:{line_no}: invalid LO '{}'", tok[1]))?;
            }
            "HI" => {
                if tok.len() != 2 {
                    return Err(format!("{path}:{line_no}: HI expects 1 argument"));
                }
                hi = tok[1]
                    .parse()
                    .map_err(|_| format!("{path}:{line_no}: invalid HI '{}'", tok[1]))?;
            }
            "EXP" => {
                if tok.len() != 3 {
                    return Err(format!("{path}:{line_no}: EXP expects 2 arguments (start end)"));
                }
                let _exp_lo: usize = tok[1]
                    .parse()
                    .map_err(|_| format!("{path}:{line_no}: invalid EXP start '{}'", tok[1]))?;
                let eh: usize = tok[2]
                    .parse()
                    .map_err(|_| format!("{path}:{line_no}: invalid EXP end '{}'", tok[2]))?;
                exp_hi_opt = Some(eh);
            }
            "ACAP" => {
                if tok.len() != 3 {
                    return Err(format!("{path}:{line_no}: ACAP expects 2 arguments (round cap)"));
                }
                let r: usize = tok[1]
                    .parse()
                    .map_err(|_| format!("{path}:{line_no}: invalid ACAP round '{}'", tok[1]))?;
                if r >= MAX_ROUNDS {
                    return Err(format!(
                        "{path}:{line_no}: ACAP round {r} >= MAX_ROUNDS ({MAX_ROUNDS})"
                    ));
                }
                acap[r] = tok[2]
                    .parse()
                    .map_err(|_| format!("{path}:{line_no}: invalid ACAP cap '{}'", tok[2]))?;
            }
            "ECAP" => {
                if tok.len() != 3 {
                    return Err(format!("{path}:{line_no}: ECAP expects 2 arguments (round cap)"));
                }
                let r: usize = tok[1]
                    .parse()
                    .map_err(|_| format!("{path}:{line_no}: invalid ECAP round '{}'", tok[1]))?;
                if r >= MAX_ROUNDS {
                    return Err(format!(
                        "{path}:{line_no}: ECAP round {r} >= MAX_ROUNDS ({MAX_ROUNDS})"
                    ));
                }
                ecap[r] = tok[2]
                    .parse()
                    .map_err(|_| format!("{path}:{line_no}: invalid ECAP cap '{}'", tok[2]))?;
            }
            "W" => {
                if tok.len() != 3 {
                    return Err(format!("{path}:{line_no}: W expects 2 arguments (round 32-char-mask)"));
                }
                let r: usize = tok[1]
                    .parse()
                    .map_err(|_| format!("{path}:{line_no}: invalid W round '{}'", tok[1]))?;
                if r >= MAX_ROUNDS {
                    return Err(format!(
                        "{path}:{line_no}: W round {r} >= MAX_ROUNDS ({MAX_ROUNDS})"
                    ));
                }
                let parsed = try_parse_gc_word(tok[2])
                    .map_err(|e| format!("{path}:{line_no}: W {r}: {e}"))?;
                if w_set[r] {
                    for b in 0..32 {
                        w_masks[r][b] &= parsed[b];
                        if w_masks[r][b] == 0 {
                            return Err(format!(
                                "{path}:{line_no}: contradictory duplicate W {r} at bit {b}"
                            ));
                        }
                    }
                } else {
                    w_masks[r] = parsed;
                    w_set[r] = true;
                }
            }
            "A" => {
                if tok.len() != 3 {
                    return Err(format!("{path}:{line_no}: A expects 2 arguments (round 32-char-mask)"));
                }
                let r: isize = tok[1]
                    .parse()
                    .map_err(|_| format!("{path}:{line_no}: invalid A round '{}'", tok[1]))?;
                if r < 0 || (r as usize) >= MAX_ROUNDS {
                    return Err(format!(
                        "{path}:{line_no}: A round {r} out of range 0..{MAX_ROUNDS}"
                    ));
                }
                let parsed = try_parse_gc_word(tok[2])
                    .map_err(|e| format!("{path}:{line_no}: A {r}: {e}"))?;
                a_masks.push((r as usize, parsed));
            }
            "E" => {
                if tok.len() != 3 {
                    return Err(format!("{path}:{line_no}: E expects 2 arguments (round 32-char-mask)"));
                }
                let r: isize = tok[1]
                    .parse()
                    .map_err(|_| format!("{path}:{line_no}: invalid E round '{}'", tok[1]))?;
                if r < 0 || (r as usize) >= MAX_ROUNDS {
                    return Err(format!(
                        "{path}:{line_no}: E round {r} out of range 0..{MAX_ROUNDS}"
                    ));
                }
                let parsed = try_parse_gc_word(tok[2])
                    .map_err(|e| format!("{path}:{line_no}: E {r}: {e}"))?;
                e_masks.push((r as usize, parsed));
            }
            "W_DEFAULT" => {
                if tok.len() != 2 {
                    return Err(format!("{path}:{line_no}: W_DEFAULT expects EQ or FREE"));
                }
                w_default = match tok[1].to_ascii_uppercase().as_str() {
                    "EQ" => MASK_EQ,
                    "FREE" => MASK_ALL,
                    other => {
                        return Err(format!(
                            "{path}:{line_no}: invalid W_DEFAULT '{other}' (expected EQ or FREE)"
                        ))
                    }
                };
            }
            "EXIT" => {
                if tok.len() != 2 {
                    return Err(format!("{path}:{line_no}: EXIT expects FULL, OPEN, or AE"));
                }
                exit_mode_explicit = Some(match tok[1].to_ascii_uppercase().as_str() {
                    "FULL" | "FULL8" => ExitMode::FullState8,
                    "OPEN" | "OPENTAIL" => ExitMode::OpenTail,
                    "AE" | "AEONLY" => ExitMode::ExitAEOnly,
                    other => {
                        return Err(format!(
                            "{path}:{line_no}: invalid EXIT '{other}' (expected FULL, OPEN, or AE)"
                        ))
                    }
                });
            }
            "ENTRY" => {
                if tok.len() != 2 {
                    return Err(format!("{path}:{line_no}: ENTRY expects SHARED or PAIR"));
                }
                entry_mode = match tok[1].to_ascii_uppercase().as_str() {
                    "SHARED" => EntryMode::SharedCv,
                    "PAIR" => EntryMode::PairCv,
                    other => {
                        return Err(format!(
                            "{path}:{line_no}: invalid ENTRY '{other}' (expected SHARED or PAIR)"
                        ))
                    }
                };
            }
            "DYN_DW11" => {
                if tok.len() != 2 {
                    return Err(format!("{path}:{line_no}: DYN_DW11 expects 0 or 1"));
                }
                dynamic_dw11 = match tok[1] {
                    "1" | "true" => true,
                    "0" | "false" => false,
                    other => return Err(format!("{path}:{line_no}: invalid DYN_DW11 '{other}'")),
                };
            }
            "F14_PARITY" => {
                if tok.len() != 2 {
                    return Err(format!(
                        "{path}:{line_no}: F14_PARITY expects NONE, A, B, or UNION"
                    ));
                }
                f14_mode = parse_f14_mode(tok[1])
                    .map_err(|e| format!("{path}:{line_no}: {e}"))?;
            }
            other => {
                return Err(format!(
                    "{path}:{line_no}: unknown spec directive '{other}'"
                ));
            }
        }
    }

    if lo < 4 {
        return Err(format!("{path}: invalid LO={lo} (must be >= 4)"));
    }
    if hi < lo || hi >= MAX_ROUNDS {
        return Err(format!(
            "{path}: invalid HI={hi} (must satisfy LO={lo} <= HI < {MAX_ROUNDS})"
        ));
    }
    let exp_hi = exp_hi_opt.unwrap_or_else(|| hi.max(15));
    if exp_hi < hi || exp_hi < 15 || exp_hi >= MAX_ROUNDS {
        return Err(format!(
            "{path}: invalid EXP end={exp_hi} (must satisfy max(15, HI={hi}) <= exp_hi < {MAX_ROUNDS})"
        ));
    }
    for r in 0..MAX_ROUNDS {
        if w_set[r] && r > exp_hi {
            return Err(format!(
                "{path}: W {r} exceeds exp_hi={exp_hi} (set EXP 16 {r} or higher)"
            ));
        }
        if !w_set[r] {
            w_masks[r] = [w_default; 32];
        }
    }
    w_masks.truncate(exp_hi + 1);

    for &(r, _) in &a_masks {
        if r < lo - 4 || r > hi {
            return Err(format!(
                "{path}: A round r={r} outside active window {}..={hi}",
                lo - 4
            ));
        }
    }
    for &(r, _) in &e_masks {
        if r < lo - 4 || r > hi {
            return Err(format!(
                "{path}: E round r={r} outside active window {}..={hi}",
                lo - 4
            ));
        }
    }

    if let Some(em) = cfg.force_entry_mode {
        entry_mode = em;
    }

    let exit_mode = if let Some(em) = cfg.force_exit_mode {
        em
    } else if let Some(em) = exit_mode_explicit {
        em
    } else {
        // Auto-detect OpenTail if any A/E mask in (hi-3)..=hi explicitly allows diffs.
        let tail_has_diff = a_masks
            .iter()
            .chain(e_masks.iter())
            .any(|&(r, m)| r >= hi - 3 && r <= hi && m.iter().any(|&x| (x & MASK_X) != 0));
        if tail_has_diff {
            ExitMode::OpenTail
        } else {
            ExitMode::FullState8
        }
    };

    if dynamic_dw11 && exp_hi >= 18 {
        w_masks[11] = [MASK_ALL; 32];
        // Leave W[18][31] open/active for dW[18] = 0x80000000 if unset.
        if !w_set[18] {
            w_masks[18] = [MASK_EQ; 32];
            w_masks[18][31] = MASK_X;
        }
    }

    let parity_eqs = r42_05fe_f14_parity_eqs(f14_mode);

    Ok(ParsedSpec {
        compact: CompactSpec {
            lo,
            hi,
            exp_hi,
            w_masks,
            a_masks,
            e_masks,
            exit_mode,
            entry_mode,
            dynamic_dw11,
            mod_diff_eqs: Vec::new(),
            parity_eqs,
        },
        acap,
        ecap,
    })
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

fn exit_mode_str(m: ExitMode) -> &'static str {
    match m {
        ExitMode::FullState8 => "full8",
        ExitMode::OpenTail => "open_tail",
        ExitMode::ExitAEOnly => "ae_only",
    }
}

fn entry_mode_str(m: EntryMode) -> &'static str {
    match m {
        EntryMode::SharedCv => "shared_cv",
        EntryMode::PairCv => "pair_cv",
    }
}

fn format_hit_json(
    tag: &str,
    lo: usize,
    hi: usize,
    exp_hi: usize,
    exit_mode: ExitMode,
    entry_mode: EntryMode,
    dynamic_dw11: bool,
    hit: &HitRecord,
    wall_s: f64,
) -> String {
    let hex_arr = |xs: &[u32]| -> String {
        xs.iter()
            .map(|x| format!("\"{:08x}\"", x))
            .collect::<Vec<_>>()
            .join(", ")
    };
    let u_arr = |xs: &[u32]| -> String {
        xs.iter()
            .map(|x| x.to_string())
            .collect::<Vec<_>>()
            .join(", ")
    };
    let rounds_exp = (exp_hi + 1).max(hi + 1).max(16);
    let wl = expand_rounds(&hit.m_l, rounds_exp);
    let wr = expand_rounds(&hit.m_r, rounds_exp);
    let xors16: Vec<u32> = (0..16).map(|i| hit.m_l[i] ^ hit.m_r[i]).collect();
    let xors_exp: Vec<u32> = (0..rounds_exp).map(|i| wl[i] ^ wr[i]).collect();
    let act: Vec<u32> = (0..16)
        .filter(|&i| hit.m_l[i] != hit.m_r[i])
        .map(|i| i as u32)
        .collect();
    let w_win: Vec<u32> = (lo..=hi)
        .map(|r| (wl[r] ^ wr[r]).count_ones())
        .collect();
    let esc_tag = json_escape(tag);
    format!(
        "{{\n  \"engine\": \"shamagic-rs\",\n  \"version\": \"0.2.0\",\n  \"tag\": \"{esc_tag}\",\n  \"verdict\": true,\n  \"wall_s\": {wall_s:.3},\n  \"lo\": {lo},\n  \"hi\": {hi},\n  \"exp_hi\": {exp_hi},\n  \"exit_mode\": \"{exm}\",\n  \"entry_mode\": \"{enm}\",\n  \"dynamic_dw11\": {dyn11},\n  \"dw11\": \"{dw11:08x}\",\n  \"dw18\": \"{dw18:08x}\",\n  \"active_words\": [{act}],\n  \"hwA\": [{hwa}],\n  \"sumA\": {sa},\n  \"hwE\": [{hwe}],\n  \"sumE\": {se},\n  \"hwW_window\": [{ww}],\n  \"lanes\": {{\n    \"L\": {{ \"cv\": [{cvl}], \"W\": [{ml}] }},\n    \"R\": {{ \"cv\": [{cvr}], \"W\": [{mr}] }}\n  }},\n  \"xor_differences\": [{xors16}],\n  \"xor_differences_expanded\": [{xors_exp}]\n}}\n",
        exm = exit_mode_str(exit_mode),
        enm = entry_mode_str(entry_mode),
        dyn11 = if dynamic_dw11 { "true" } else { "false" },
        dw11 = hit.dw11,
        dw18 = hit.dw18,
        act = u_arr(&act),
        hwa = u_arr(&hit.hwa),
        sa = hit.hwa.iter().sum::<u32>(),
        hwe = u_arr(&hit.hwe),
        se = hit.hwe.iter().sum::<u32>(),
        ww = u_arr(&w_win),
        cvl = hex_arr(&hit.cv_l),
        cvr = hex_arr(&hit.cv_r),
        ml = hex_arr(&hit.m_l),
        mr = hex_arr(&hit.m_r),
        xors16 = hex_arr(&xors16),
        xors_exp = hex_arr(&xors_exp),
    )
}

static HIT_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Atomically writes `hit.json` via temp file + `sync_all` + `rename`.
/// Never panics: returns `Err` so caller can print the full verified JSON witness to stdout!
fn write_hit_json_atomic(path: &str, json: &str) -> Result<(), String> {
    let seq = HIT_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp = format!("{path}.tmp.{}.{seq}", std::process::id());
    let res = (|| -> std::io::Result<()> {
        let mut f = File::create(&tmp)?;
        f.write_all(json.as_bytes())?;
        f.flush()?;
        f.sync_all()?;
        Ok(())
    })();
    if let Err(e) = res {
        let _ = fs::remove_file(&tmp);
        return Err(format!("failed writing temp hit file '{tmp}': {e}"));
    }
    if let Err(e) = fs::rename(&tmp, path) {
        let _ = fs::remove_file(&tmp);
        return Err(format!("failed renaming '{tmp}' -> '{path}': {e}"));
    }
    Ok(())
}

fn emit_verified_hit(
    out_hit_path: &str,
    tag: &str,
    sp: &CompactSpec,
    hit: &HitRecord,
    wall_s: f64,
) {
    let json = format_hit_json(
        tag,
        sp.lo,
        sp.hi,
        sp.exp_hi,
        sp.exit_mode,
        sp.entry_mode,
        sp.dynamic_dw11,
        hit,
        wall_s,
    );
    if out_hit_path.is_empty() {
        println!("WITNESS_JSON {json}");
    } else if let Err(e) = write_hit_json_atomic(out_hit_path, &json) {
        eprintln!("[WARN] {e}; printing verified witness JSON to stdout so it is never lost:");
        println!("WITNESS_JSON {json}");
    }
}

fn init_gc_state(ps: &ParsedSpec, cfg: &RunConfig, tab: &Tables) -> Option<GcState> {
    let sp = &ps.compact;
    let mut st = GcState::new_with_uf(sp.lo, sp.hi, sp.exp_hi, cfg.uf_mode);
    st.max_word_hw_a = cfg.max_word_hw_a;
    st.max_hw_a = cfg.max_hw_a;
    st.max_word_hw_e = cfg.max_word_hw_e;
    st.acap = ps.acap;
    st.ecap = ps.ecap;
    if sp.entry_mode == EntryMode::SharedCv {
        for r in (sp.lo - 4)..sp.lo {
            if !st.set_word_mask(w_a(r), &[MASK_EQ; 32]) { return None; }
            if !st.set_word_mask(w_e(r), &[MASK_EQ; 32]) { return None; }
        }
    }
    match sp.exit_mode {
        ExitMode::FullState8 => {
            for r in (sp.hi - 3)..=sp.hi {
                if !st.set_word_mask(w_a(r), &[MASK_EQ; 32]) { return None; }
                if !st.set_word_mask(w_e(r), &[MASK_EQ; 32]) { return None; }
            }
        }
        ExitMode::ExitAEOnly => {
            if !st.set_word_mask(w_a(sp.hi), &[MASK_EQ; 32]) { return None; }
            if !st.set_word_mask(w_e(sp.hi), &[MASK_EQ; 32]) { return None; }
        }
        ExitMode::OpenTail => {}
    }
    for r in 0..=sp.exp_hi {
        if !st.set_word_mask(w_w(r), &sp.w_masks[r]) { return None; }
    }
    for &(r, m) in &sp.a_masks {
        if r >= sp.lo - 4 && r <= sp.hi && !st.set_word_mask(w_a(r), &m) { return None; }
    }
    for &(r, m) in &sp.e_masks {
        if r >= sp.lo - 4 && r <= sp.hi && !st.set_word_mask(w_e(r), &m) { return None; }
    }
    if !st.propagate(tab) {
        return None;
    }
    Some(st)
}

#[derive(Clone, Copy)]
struct BranchVar {
    word: usize,
    bit: usize,
    is_e: bool,
    score_base: f64,
    jitter_off: f64,
}

#[derive(Clone)]
struct Nogood {
    lits: Vec<(usize, u8, u8)>,
}

struct WorkerOutcome {
    nodes: u64,
    confl: u64,
    orc_calls: u64,
    orc_ns: u64,
    leaves: u64,
    leaves_alive: u64,
    bj_gain: u64,
    uf_conf: u64,
    uf_ded: u64,
    min_open_a: usize,
    min_open_all: usize,
    exhausted: bool,
    verify_failed: bool,
}

struct GcWorker {
    tid: usize,
    st: GcState,
    tab: Arc<Tables>,
    model: Arc<CompactModel>,
    solver: Solver,
    vars: Vec<BranchVar>,
    nogoods: Vec<Nogood>,
    div_blocks: Vec<Nogood>,
    dec_stack: Vec<(usize, u8, u8)>,
    backjump_to: i32,
    force_restart: bool,
    root_unsat: bool,
    verify_failed: bool,
    cfg: RunConfig,
    rng: Rng,
    deadline: Instant,
    stop: Arc<AtomicBool>,
    hit_tx: mpsc::Sender<(usize, HitRecord)>,
    nodes: u64,
    confl: u64,
    orc_calls: u64,
    orc_ns: u64,
    leaves: u64,
    leaves_alive: u64,
    bj_gain: u64,
    min_open_a: usize,
    min_open_all: usize,
}

impl GcWorker {
    fn build_vars(lo: usize, hi: usize) -> Vec<BranchVar> {
        let mut order_r = Vec::new();
        let (mut l, mut r) = (lo, hi);
        while l <= r {
            order_r.push(l);
            if l < r { order_r.push(r); }
            l += 1;
            if r == 0 { break; }
            r -= 1;
        }
        let mut vars = Vec::new();
        for (rank, &rr) in order_r.iter().enumerate() {
            let r_prio = (order_r.len() - rank) as f64 * 100.0;
            for is_e in [false, true] {
                let w = if is_e { w_e(rr) } else { w_a(rr) };
                let base = r_prio + if is_e { 0.0 } else { 40.0 };
                for b in 0..32 {
                    vars.push(BranchVar {
                        word: w,
                        bit: b,
                        is_e,
                        score_base: base + (31 - b) as f64 * 0.05,
                        jitter_off: 0.0,
                    });
                }
            }
        }
        vars
    }

    fn resample_jitter(&mut self) {
        for v in &mut self.vars {
            v.jitter_off = (self.rng.next_f64() - 0.5) * 1.5;
        }
    }

    #[inline]
    fn is_open(m: u8) -> bool {
        ((m & MASK_EQ) != 0 && (m & MASK_X) != 0) || m == MASK_X
    }

    fn prop_nogoods(&mut self) -> bool {
        let mut changed = true;
        while changed {
            changed = false;
            let total_n = self.nogoods.len() + self.div_blocks.len();
            for idx in 0..total_n {
                let ng = if idx < self.nogoods.len() {
                    &self.nogoods[idx]
                } else {
                    &self.div_blocks[idx - self.nogoods.len()]
                };
                let mut open_idx: isize = -1;
                let mut sat = false;
                let mut n_open = 0;
                for (k, &(w, b, forb)) in ng.lits.iter().enumerate() {
                    let cur = self.st.m[w][b as usize];
                    if (cur & forb) == 0 {
                        sat = true;
                        break;
                    }
                    if (cur & !forb) != 0 {
                        n_open += 1;
                        open_idx = k as isize;
                        if n_open >= 2 { break; }
                    }
                }
                if sat { continue; }
                if n_open == 0 { return false; }
                if n_open == 1 {
                    let (w, b, forb) = ng.lits[open_idx as usize];
                    if !self.st.narrow(w, b as usize, !forb) { return false; }
                    if !self.st.propagate(&self.tab) { return false; }
                    changed = true;
                }
            }
        }
        true
    }

    fn handle_assume_conflict(&mut self, w: usize, b: usize, is_leaf: bool) -> SearchResult {
        self.solver.clear_assumptions();
        if is_leaf {
            self.leaves += 1;
        }
        let dl = self.st.assign_depth[w][b];
        let cur_d = self.dec_stack.len() as i32;
        if dl < 0 {
            self.root_unsat = true;
            self.force_restart = true;
        } else if dl < cur_d {
            self.backjump_to = dl;
            self.bj_gain += (cur_d - dl) as u64;
        }
        SearchResult::Unsat
    }

    /// Query warm in-memory compact CaDiCaL with all currently decided A/E masks.
    /// Strictly returns 3-valued `SearchResult::{Sat, Unsat, Unknown}`.
    fn check_oracle(&mut self, conf: i64, is_leaf: bool) -> SearchResult {
        let t0 = Instant::now();
        self.orc_calls += 1;
        self.solver.clear_assumptions();
        let mut lits: Vec<(i32, usize, u8)> = Vec::with_capacity(512);
        let lo = self.st.lo;
        let hi = self.st.hi;
        for r in lo..=hi {
            let idx = r + 4;
            let a_closed = self.count_open_word(w_a(r)) == 0;
            let e_closed = self.count_open_word(w_e(r)) == 0;
            for b in 0..32 {
                if a_closed {
                    let ma = self.st.m[w_a(r)][b];
                    let am = if (ma & MASK_X) == 0 {
                        MASK_EQ
                    } else if ma == BIT_01 || ma == BIT_10 || ma == MASK_X {
                        ma
                    } else {
                        MASK_ALL
                    };
                    if am != MASK_ALL {
                        if !CompactModel::assume_bit_mask(
                            &mut self.solver,
                            self.model.a_l[idx][b],
                            self.model.a_r[idx][b],
                            self.model.a_d[idx][b],
                            am,
                            &mut lits,
                            w_a(r),
                            b as u8,
                        ) {
                            self.orc_ns += t0.elapsed().as_nanos() as u64;
                            return self.handle_assume_conflict(w_a(r), b, is_leaf);
                        }
                    }
                }
                if e_closed {
                    let me = self.st.m[w_e(r)][b];
                    let em = if (me & MASK_X) == 0 {
                        MASK_EQ
                    } else if me == BIT_01 || me == BIT_10 || me == MASK_X {
                        me
                    } else {
                        MASK_ALL
                    };
                    if em != MASK_ALL {
                        if !CompactModel::assume_bit_mask(
                            &mut self.solver,
                            self.model.e_l[idx][b],
                            self.model.e_r[idx][b],
                            self.model.e_d[idx][b],
                            em,
                            &mut lits,
                            w_e(r),
                            b as u8,
                        ) {
                            self.orc_ns += t0.elapsed().as_nanos() as u64;
                            return self.handle_assume_conflict(w_e(r), b, is_leaf);
                        }
                    }
                }
            }
        }
        let rem = self.deadline.saturating_duration_since(Instant::now());
        if rem.is_zero() || self.stop.load(Ordering::Relaxed) {
            self.solver.clear_assumptions();
            return SearchResult::Unknown;
        }
        let status = self.solver.solve_status(conf, Some(rem));
        self.orc_ns += t0.elapsed().as_nanos() as u64;
        match status {
            SolveStatus::Sat => match self.model.extract_hit(&mut self.solver) {
                Ok(verified) => {
                    self.stop.store(true, Ordering::Relaxed);
                    let _ = self.hit_tx.send((self.tid, verified));
                    SearchResult::Sat
                }
                Err(e) => {
                    eprintln!("[T{} VERIFY_FAIL] {e}", self.tid);
                    self.verify_failed = true;
                    self.stop.store(true, Ordering::Relaxed);
                    SearchResult::Unknown
                }
            },
            SolveStatus::Unsat => {
                let mut core: Vec<(usize, u8, u8)> = Vec::new();
                let mut seen: HashSet<(usize, u8)> = HashSet::new();
                let mut max_d: i32 = -1;
                for &(lit, w, b) in &lits {
                    if self.solver.failed(lit) && seen.insert((w, b)) {
                        let cur = self.st.m[w][b as usize];
                        let forb = if (cur & MASK_X) == 0 { MASK_EQ } else { cur };
                        core.push((w, b, forb));
                        let dl = self.st.assign_depth[w][b as usize];
                        if dl > max_d { max_d = dl; }
                    }
                }
                if max_d < 0 {
                    // Empty core or root-only failed assumptions -> formula is root-UNSAT!
                    self.root_unsat = true;
                    self.force_restart = true;
                    if is_leaf { self.leaves += 1; }
                    return SearchResult::Unsat;
                }
                if !core.is_empty() && core.len() <= 160 {
                    if self.nogoods.len() >= 512 {
                        if let Some((wi, _)) = self
                            .nogoods
                            .iter()
                            .enumerate()
                            .max_by_key(|(_, g)| g.lits.len())
                        {
                            if core.len() < self.nogoods[wi].lits.len() {
                                self.nogoods[wi] = Nogood { lits: core };
                            }
                        }
                    } else {
                        self.nogoods.push(Nogood { lits: core });
                    }
                }
                let cur_d = self.dec_stack.len() as i32;
                if max_d < cur_d {
                    self.backjump_to = max_d;
                    self.bj_gain += (cur_d - max_d) as u64;
                }
                if is_leaf {
                    self.leaves += 1;
                }
                SearchResult::Unsat
            }
            SolveStatus::Unknown => {
                if is_leaf {
                    self.leaves += 1;
                    self.leaves_alive += 1;
                    let plen = self.dec_stack.len().min(12);
                    if plen > 0 {
                        if self.div_blocks.len() >= 64 {
                            self.div_blocks.remove(0);
                        }
                        self.div_blocks.push(Nogood {
                            lits: self.dec_stack[..plen].to_vec(),
                        });
                    }
                    self.force_restart = true;
                }
                SearchResult::Unknown
            }
        }
    }

    fn pick_var(&mut self) -> Option<usize> {
        let mut open_a = 0usize;
        let mut open_all = 0usize;
        let mut best: Option<(usize, f64)> = None;
        for (i, v) in self.vars.iter().enumerate() {
            let m = self.st.m[v.word][v.bit];
            if !Self::is_open(m) { continue; }
            open_all += 1;
            if !v.is_e { open_a += 1; }
            let pop = m.count_ones() as f64;
            let sc = v.score_base + v.jitter_off + if pop == 2.0 { 4.0 } else { 0.0 };
            if best.map_or(true, |(_, bs)| sc > bs) {
                best = Some((i, sc));
            }
        }
        if open_a < self.min_open_a { self.min_open_a = open_a; }
        if open_all < self.min_open_all { self.min_open_all = open_all; }
        if open_all == 0
            || (open_a == 0
                && self.cfg.near_leaf_open > 0
                && open_all <= self.cfg.near_leaf_open)
        {
            return None;
        }
        best.map(|(i, _)| i)
    }

    fn count_open_word(&self, w: usize) -> usize {
        self.st.m[w].iter().filter(|&&m| Self::is_open(m)).count()
    }

    fn dfs(&mut self, depth: usize, confl_limit: u64) -> SearchResult {
        if self.stop.load(Ordering::Relaxed)
            || self.force_restart
            || self.verify_failed
            || self.backjump_to >= 0
            || Instant::now() >= self.deadline
            || self.confl >= confl_limit
        {
            return SearchResult::Unknown;
        }
        self.nodes += 1;
        let vidx = match self.pick_var() {
            None => {
                let rc = self.check_oracle(self.cfg.leaf_conf, true);
                match rc {
                    SearchResult::Sat => return SearchResult::Sat,
                    SearchResult::Unsat => {
                        self.confl += 1;
                        return SearchResult::Unsat;
                    }
                    SearchResult::Unknown => return SearchResult::Unknown,
                }
            }
            Some(i) => i,
        };
        let v = self.vars[vidx];
        let cur = self.st.m[v.word][v.bit];
        let mut order: [u8; 3] = [0; 3];
        let mut n_ord = 0usize;
        let zprob = if v.is_e { 0.78 } else { 0.88 };
        let try_eq_first = self.rng.next_f64() < zprob;
        let eq_part = cur & MASK_EQ;
        let x_part = cur & MASK_X;
        let (x1, x2) = if self.rng.next_f64() < 0.5 {
            (x_part & BIT_10, x_part & BIT_01)
        } else {
            (x_part & BIT_01, x_part & BIT_10)
        };
        if try_eq_first {
            if eq_part != 0 { order[n_ord] = eq_part; n_ord += 1; }
            if x1 != 0 { order[n_ord] = x1; n_ord += 1; }
            if x2 != 0 { order[n_ord] = x2; n_ord += 1; }
        } else {
            if x1 != 0 { order[n_ord] = x1; n_ord += 1; }
            if x2 != 0 { order[n_ord] = x2; n_ord += 1; }
            if eq_part != 0 { order[n_ord] = eq_part; n_ord += 1; }
        }

        let was_open_word = self.count_open_word(v.word) > 0;
        let mut saw_unknown = false;
        for &branch_m in &order[..n_ord] {
            if self.stop.load(Ordering::Relaxed)
                || self.force_restart
                || self.verify_failed
                || Instant::now() >= self.deadline
                || self.confl >= confl_limit
            {
                return SearchResult::Unknown;
            }
            let mk = self.st.mark();
            self.st.cur_depth = depth as i32;
            self.dec_stack.push((v.word, v.bit as u8, branch_m));
            let ok = self.st.narrow(v.word, v.bit, branch_m)
                && self.st.propagate(&self.tab)
                && self.prop_nogoods();
            let mut branch_res = SearchResult::Unsat;
            if ok {
                let mut alive = true;
                if was_open_word && self.count_open_word(v.word) == 0 {
                    let bud = if v.is_e {
                        self.cfg.e_word_conf
                    } else {
                        self.cfg.a_word_conf
                    };
                    if bud > 0 {
                        match self.check_oracle(bud, false) {
                            SearchResult::Sat => {
                                self.dec_stack.pop();
                                self.st.undo(mk);
                                return SearchResult::Sat;
                            }
                            SearchResult::Unsat => {
                                alive = false;
                            }
                            SearchResult::Unknown => {
                                if self.verify_failed || self.stop.load(Ordering::Relaxed) {
                                    self.dec_stack.pop();
                                    self.st.undo(mk);
                                    return SearchResult::Unknown;
                                }
                            }
                        }
                    }
                }
                if alive {
                    branch_res = self.dfs(depth + 1, confl_limit);
                }
            }
            self.dec_stack.pop();
            self.st.undo(mk);

            if branch_res == SearchResult::Sat {
                return SearchResult::Sat;
            }
            if branch_res == SearchResult::Unknown {
                saw_unknown = true;
            }
            if self.root_unsat {
                return SearchResult::Unsat;
            }
            if self.verify_failed || self.force_restart || self.stop.load(Ordering::Relaxed) {
                return SearchResult::Unknown;
            }
            if branch_res == SearchResult::Unsat {
                self.confl += 1;
            }
            if self.backjump_to >= 0 {
                if (depth as i32) > self.backjump_to {
                    return if saw_unknown {
                        SearchResult::Unknown
                    } else {
                        SearchResult::Unsat
                    };
                }
                self.backjump_to = -1;
            }
        }
        if saw_unknown {
            SearchResult::Unknown
        } else {
            SearchResult::Unsat
        }
    }

    fn run(mut self) -> WorkerOutcome {
        let mut luby_i = 1u64;
        let mut exhausted = false;
        while !self.stop.load(Ordering::Relaxed) && Instant::now() < self.deadline {
            self.force_restart = false;
            self.backjump_to = -1;
            self.resample_jitter();
            let luby = {
                let mut k = 1u64;
                while (1u64 << k) - 1 < luby_i { k += 1; }
                let mut n = luby_i;
                while n != (1u64 << k) - 1 {
                    let prev = (1u64 << (k - 1)) - 1;
                    if n > prev { n -= prev; }
                    k = 1;
                    while (1u64 << k) - 1 < n { k += 1; }
                }
                1u64 << (k - 1)
            };
            luby_i += 1;
            let lim = self.confl + 256 * luby;
            let rc = self.dfs(0, lim);
            if rc == SearchResult::Sat || self.verify_failed {
                break;
            }
            if self.root_unsat {
                exhausted = true;
                break;
            }
            if rc == SearchResult::Unsat && !self.force_restart && self.confl < lim {
                if !self.div_blocks.is_empty() {
                    self.div_blocks.clear();
                } else {
                    exhausted = true;
                    break;
                }
            }
        }
        WorkerOutcome {
            nodes: self.nodes,
            confl: self.confl,
            orc_calls: self.orc_calls,
            orc_ns: self.orc_ns,
            leaves: self.leaves,
            leaves_alive: self.leaves_alive,
            bj_gain: self.bj_gain,
            uf_conf: self.st.total_uf_conflicts(),
            uf_ded: self.st.total_uf_deductions(),
            min_open_a: self.min_open_a,
            min_open_all: self.min_open_all,
            exhausted,
            verify_failed: self.verify_failed,
        }
    }
}

/// Harvest a fast UF-consistent A-spine directly inside Rust gc2bit.
fn harvest_fast_aspine(
    ps: &ParsedSpec,
    cfg: &RunConfig,
    tab: &Tables,
    rng: &mut Rng,
) -> Option<Vec<(usize, [u8; 32])>> {
    let mut st = init_gc_state(ps, cfg, tab)?;
    let lo = st.lo;
    let hi = st.hi;
    let mid = 0.5 * (lo + hi) as f64;
    let mut vars = Vec::new();
    for r in lo..=hi {
        let dist = (r as f64 - mid).abs();
        for b in 0..32 {
            vars.push((w_a(r), b, dist));
        }
    }
    let mut confl = 0u32;
    fn dfs_a(
        st: &mut GcState,
        tab: &Tables,
        vars: &[(usize, usize, f64)],
        rng: &mut Rng,
        confl: &mut u32,
    ) -> bool {
        if *confl > 600 { return false; }
        let mut best: Option<(usize, f64)> = None;
        for (i, &(w, b, d)) in vars.iter().enumerate() {
            let m = st.m[w][b];
            if ((m & MASK_EQ) != 0 && (m & MASK_X) != 0) || m == MASK_X {
                let sc = d * 20.0 - (m.count_ones() as f64) * 2.5 + rng.next_f64() * 2.0;
                if best.map_or(true, |(_, bs)| sc > bs) { best = Some((i, sc)); }
            }
        }
        let Some((vi, _)) = best else { return true; };
        let (w, b, _) = vars[vi];
        let cur = st.m[w][b];
        let eq = cur & MASK_EQ;
        let x1 = cur & if rng.next_f64() < 0.5 { BIT_10 } else { BIT_01 };
        let x2 = (cur & MASK_X) & !x1;
        let opts = if rng.next_f64() < 0.88 { [eq, x1, x2] } else { [x1, x2, eq] };
        for &m in &opts {
            if m == 0 { continue; }
            let mk = st.mark();
            if st.narrow(w, b, m) && st.propagate(tab) {
                if dfs_a(st, tab, vars, rng, confl) { return true; }
            }
            st.undo(mk);
            *confl += 1;
        }
        false
    }
    if dfs_a(&mut st, tab, &vars, rng, &mut confl) {
        Some((lo..=hi).map(|r| (r, st.m[w_a(r)])).collect())
    } else {
        None
    }
}

/// Multi-threaded Warm-Incremental Random Pin/Unpin LNS on ONE warm compact CaDiCaL solver per thread!
fn run_lns(ps: ParsedSpec, cfg: RunConfig, tab: Arc<Tables>) -> ExitCode {
    let t_start = Instant::now();
    let mut ps_model = ps.clone();
    if cfg.free_active_w {
        let w_lo = if cfg.free_w_lo_inclusive {
            ps_model.compact.lo.min(ps_model.compact.exp_hi)
        } else {
            (ps_model.compact.lo + 1).min(ps_model.compact.exp_hi)
        };
        let w_hi = ps_model.compact.hi.min(ps_model.compact.exp_hi);
        for r in w_lo..=w_hi {
            let is_eq_word = ps_model.compact.w_masks[r].iter().all(|&m| (m & MASK_X) == 0);
            if !is_eq_word {
                ps_model.compact.w_masks[r] = [MASK_ALL; 32];
            }
        }
    }
    let t_enc = Instant::now();
    let model = match CompactModel::try_build(&ps_model.compact) {
        Ok(m) => Arc::new(m),
        Err(e) => {
            eprintln!("[LNS ERROR] failed to build CompactModel: {e}");
            return ExitCode::from(2);
        }
    };
    eprintln!(
        "[LNS INIT] lo={} hi={} exp_hi={} vars={} clauses={} build_ms={:.2} threads={} uf_k={} free_active_w={}",
        ps_model.compact.lo,
        ps_model.compact.hi,
        ps_model.compact.exp_hi,
        model.nvars,
        model.nclauses,
        t_enc.elapsed().as_secs_f64() * 1000.0,
        cfg.threads,
        cfg.uf_mode.k(),
        cfg.free_active_w
    );

    let stop = Arc::new(AtomicBool::new(false));
    let deadline = Instant::now() + Duration::from_secs_f64(cfg.time_s);
    let (hit_tx, hit_rx) = mpsc::channel::<(usize, u64, u64, HitRecord)>();
    let mut handles = Vec::new();
    let mid_r = (ps.compact.lo + ps.compact.hi) / 2;

    for tid in 0..cfg.threads {
        let model = Arc::clone(&model);
        let tab = Arc::clone(&tab);
        let ps_harv = ps_model.clone();
        let ps_orig = ps.clone();
        let cfg = cfg.clone();
        let stop = Arc::clone(&stop);
        let hit_tx = hit_tx.clone();
        handles.push(thread::spawn(move || {
            let mut rng = Rng::new(splitmix_tid_seed(cfg.seed, tid));
            let stabilize_only = if cfg.stabilize_portfolio {
                tid % 2 == 1
            } else {
                true
            };
            let mut solver =
                Solver::new_configured(mix_seed(cfg.seed, tid), stabilize_only, Some(Arc::clone(&stop)));
            model.load_into(&mut solver);

            let mut probes = 0u64;
            let mut unsats = 0u64;
            let mut verify_failed = false;
            let mut root_gc_unsat = false;
            let mut cur_spine = harvest_fast_aspine(&ps_harv, &cfg, &tab, &mut rng);
            if cur_spine.is_none() && init_gc_state(&ps_harv, &cfg, &tab).is_none() {
                root_gc_unsat = true;
            }

            while !stop.load(Ordering::Relaxed) && Instant::now() < deadline {
                probes += 1;
                if !root_gc_unsat && (cur_spine.is_none() || probes % 6 == 0) {
                    if let Some(sp) = harvest_fast_aspine(&ps_harv, &cfg, &tab, &mut rng) {
                        cur_spine = Some(sp);
                    }
                }
                solver.clear_assumptions();
                let mut lits = Vec::with_capacity(512);
                let strat = (probes + tid as u64) % 5;
                let mut assume_ok = true;
                if let Some(ref sp) = cur_spine {
                    'sp_loop: for &(r, wm) in sp {
                        let idx = r + 4;
                        let is_zero_row = wm.iter().all(|&m| (m & MASK_X) == 0);
                        for b in 0..32 {
                            let m = wm[b];
                            let mut use_m = m;
                            if !is_zero_row {
                                match strat {
                                    0 => {}
                                    1 => {
                                        if (m & MASK_EQ) == 0 { use_m = MASK_X; }
                                    }
                                    2 => {
                                        if rng.next_f64() < 0.35 { use_m = MASK_ALL; }
                                    }
                                    3 => {
                                        // Parameterized middle-window unpin (never hardcoded 11/12!).
                                        if r == mid_r || r == mid_r + 1 { use_m = MASK_ALL; }
                                    }
                                    _ => {
                                        if (m & MASK_EQ) == 0 {
                                            use_m = if rng.next_f64() < 0.5 { MASK_X } else { m };
                                        } else if rng.next_f64() < 0.5 {
                                            use_m = MASK_ALL;
                                        }
                                    }
                                }
                            }
                            if use_m != MASK_ALL {
                                if !CompactModel::assume_bit_mask(
                                    &mut solver,
                                    model.a_l[idx][b],
                                    model.a_r[idx][b],
                                    model.a_d[idx][b],
                                    use_m,
                                    &mut lits,
                                    w_a(r),
                                    b as u8,
                                ) {
                                    assume_ok = false;
                                    break 'sp_loop;
                                }
                            }
                        }
                    }
                }
                if assume_ok && cfg.free_active_w && (probes % 2 == 0) {
                    let p_keep = 0.3 + 0.5 * rng.next_f64();
                    let w_lo = if cfg.free_w_lo_inclusive {
                        ps_orig.compact.lo.min(ps_orig.compact.exp_hi)
                    } else {
                        (ps_orig.compact.lo + 1).min(ps_orig.compact.exp_hi)
                    };
                    let w_hi = ps_orig.compact.hi.min(ps_orig.compact.exp_hi);
                    'w_loop: for r in w_lo..=w_hi {
                        let is_eq_word = ps_orig.compact.w_masks[r].iter().all(|&m| (m & MASK_X) == 0);
                        if !is_eq_word {
                            for b in 0..32 {
                                if rng.next_f64() < p_keep {
                                    let m = ps_orig.compact.w_masks[r][b];
                                    if !CompactModel::assume_bit_mask(
                                        &mut solver,
                                        model.w_l[r][b],
                                        model.w_r[r][b],
                                        model.w_d[r][b],
                                        m,
                                        &mut lits,
                                        w_w(r),
                                        b as u8,
                                    ) {
                                        assume_ok = false;
                                        break 'w_loop;
                                    }
                                }
                            }
                        }
                    }
                }
                if !assume_ok {
                    solver.clear_assumptions();
                    cur_spine = None;
                    continue;
                }

                let rem = deadline.saturating_duration_since(Instant::now());
                if rem.is_zero() || stop.load(Ordering::Relaxed) {
                    solver.clear_assumptions();
                    break;
                }
                let dur = rem.min(Duration::from_millis(cfg.lns_probe_ms));
                match solver.solve_status(cfg.lns_probe_conf, Some(dur)) {
                    SolveStatus::Sat => match model.extract_hit(&mut solver) {
                        Ok(verified) => {
                            stop.store(true, Ordering::Relaxed);
                            let _ = hit_tx.send((tid, probes, strat, verified));
                            break;
                        }
                        Err(e) => {
                            eprintln!("[LNS T{tid} VERIFY_FAIL] {e}");
                            verify_failed = true;
                            stop.store(true, Ordering::Relaxed);
                            break;
                        }
                    },
                    SolveStatus::Unsat => {
                        unsats += 1;
                        if strat == 0 {
                            cur_spine = None;
                        }
                    }
                    SolveStatus::Unknown => {}
                }
            }
            (probes, unsats, verify_failed)
        }));
    }
    drop(hit_tx);

    // Immediately save & report the first verified SAT hit as soon as any worker finds it!
    let mut found_sat = false;
    if let Ok((tid, pnum, strat, hit)) = hit_rx.recv() {
        stop.store(true, Ordering::Relaxed);
        let wall = t_start.elapsed().as_secs_f64();
        let sa: u32 = hit.hwa.iter().sum();
        let se: u32 = hit.hwe.iter().sum();
        emit_verified_hit(&cfg.out_hit, "rust_lns", &ps_model.compact, &hit, wall);
        println!(
            "RESULT SAT mode=lns tid={tid} probe={pnum} strat={strat} time={wall:.3} dw11={:#010x} hwA={:?}({sa}) hwE={:?}({se})",
            hit.dw11, hit.hwa, hit.hwe
        );
        found_sat = true;
    }

    let mut tot_probes = 0u64;
    let mut tot_unsats = 0u64;
    let mut any_verify_fail = false;
    for h in handles {
        let (pr, un, vf) = h.join().unwrap();
        tot_probes += pr;
        tot_unsats += un;
        any_verify_fail |= vf;
    }

    if found_sat {
        ExitCode::SUCCESS
    } else if any_verify_fail {
        println!(
            "RESULT ERROR mode=lns reason=verify_fail time={:.3} probes={tot_probes} unsats={tot_unsats}",
            t_start.elapsed().as_secs_f64()
        );
        ExitCode::from(1)
    } else {
        println!(
            "RESULT UNKNOWN mode=lns time={:.3} probes={tot_probes} unsats={tot_unsats}",
            t_start.elapsed().as_secs_f64()
        );
        ExitCode::SUCCESS
    }
}

/// Minimal zero-dependency JSON parser for `--mode verify-json`.
#[derive(Debug, Clone)]
enum JsonVal {
    Null,
    Bool(bool),
    Int(i64),
    Float,
    Str(String),
    Arr(Vec<JsonVal>),
    Obj(BTreeMap<String, JsonVal>),
}

struct JsonParser<'a> {
    b: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn new(s: &'a str) -> Self {
        Self { b: s.as_bytes(), pos: 0 }
    }
    fn skip_ws(&mut self) {
        while self.pos < self.b.len() && self.b[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }
    fn peek(&self) -> Option<u8> {
        self.b.get(self.pos).copied()
    }
    fn parse_value(&mut self) -> Result<JsonVal, String> {
        self.skip_ws();
        match self.peek() {
            Some(b'{') => self.parse_obj(),
            Some(b'[') => self.parse_arr(),
            Some(b'"') => self.parse_str().map(JsonVal::Str),
            Some(b't') => self.expect_kw(b"true").map(|_| JsonVal::Bool(true)),
            Some(b'f') => self.expect_kw(b"false").map(|_| JsonVal::Bool(false)),
            Some(b'n') => self.expect_kw(b"null").map(|_| JsonVal::Null),
            Some(c) if c == b'-' || c.is_ascii_digit() => self.parse_num(),
            Some(c) => Err(format!("unexpected JSON byte '{}' at offset {}", c as char, self.pos)),
            None => Err("unexpected EOF in JSON".into()),
        }
    }
    fn expect_kw(&mut self, kw: &[u8]) -> Result<(), String> {
        if self.b[self.pos..].starts_with(kw) {
            self.pos += kw.len();
            Ok(())
        } else {
            Err(format!("expected '{}' at offset {}", String::from_utf8_lossy(kw), self.pos))
        }
    }
    fn parse_str(&mut self) -> Result<String, String> {
        if self.peek() != Some(b'"') {
            return Err(format!("expected '\"' at offset {}", self.pos));
        }
        self.pos += 1;
        let mut out = String::new();
        while self.pos < self.b.len() {
            let c = self.b[self.pos];
            self.pos += 1;
            if c == b'"' {
                return Ok(out);
            }
            if c == b'\\' {
                if self.pos >= self.b.len() {
                    return Err("unterminated JSON escape".into());
                }
                let esc = self.b[self.pos];
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'b' => out.push('\u{0008}'),
                    b'f' => out.push('\u{000c}'),
                    b'u' => {
                        if self.pos + 4 > self.b.len() {
                            return Err("short \\uXXXX escape".into());
                        }
                        let hex = std::str::from_utf8(&self.b[self.pos..self.pos + 4])
                            .map_err(|_| "invalid utf8 in \\u escape")?;
                        let code = u32::from_str_radix(hex, 16)
                            .map_err(|_| format!("invalid \\u hex '{hex}'"))?;
                        self.pos += 4;
                        if let Some(ch) = char::from_u32(code) {
                            out.push(ch);
                        }
                    }
                    other => return Err(format!("invalid JSON escape '\\{}'", other as char)),
                }
            } else {
                out.push(c as char);
            }
        }
        Err("unterminated JSON string".into())
    }
    fn parse_num(&mut self) -> Result<JsonVal, String> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        let mut is_float = false;
        while let Some(c) = self.peek() {
            if c.is_ascii_digit() {
                self.pos += 1;
            } else if matches!(c, b'.' | b'e' | b'E' | b'+' | b'-') {
                is_float = true;
                self.pos += 1;
            } else {
                break;
            }
        }
        let s = std::str::from_utf8(&self.b[start..self.pos]).map_err(|_| "invalid num utf8")?;
        if is_float {
            let _f: f64 = s.parse().map_err(|_| format!("invalid JSON float '{s}'"))?;
            Ok(JsonVal::Float)
        } else {
            let i: i64 = s.parse().map_err(|_| format!("invalid JSON int '{s}'"))?;
            Ok(JsonVal::Int(i))
        }
    }
    fn parse_arr(&mut self) -> Result<JsonVal, String> {
        self.pos += 1; // '['
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonVal::Arr(items));
        }
        loop {
            items.push(self.parse_value()?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(JsonVal::Arr(items));
                }
                _ => return Err(format!("expected ',' or ']' at offset {}", self.pos)),
            }
        }
    }
    fn parse_obj(&mut self) -> Result<JsonVal, String> {
        self.pos += 1; // '{'
        let mut map = BTreeMap::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonVal::Obj(map));
        }
        loop {
            self.skip_ws();
            let key = self.parse_str()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(format!("expected ':' after key '{key}' at offset {}", self.pos));
            }
            self.pos += 1;
            let val = self.parse_value()?;
            if map.insert(key.clone(), val).is_some() {
                return Err(format!("duplicate JSON key '{key}'"));
            }
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(JsonVal::Obj(map));
                }
                _ => return Err(format!("expected ',' or '}}' at offset {}", self.pos)),
            }
        }
    }
}

fn parse_json_root(s: &str) -> Result<BTreeMap<String, JsonVal>, String> {
    let mut p = JsonParser::new(s);
    let v = p.parse_value()?;
    p.skip_ws();
    if p.pos != p.b.len() {
        return Err(format!("trailing garbage at byte offset {}", p.pos));
    }
    match v {
        JsonVal::Obj(m) => Ok(m),
        _ => Err("JSON root must be an object".into()),
    }
}

fn parse_hex_u32_arr<const N: usize>(v: &JsonVal, field: &str) -> Result<[u32; N], String> {
    let JsonVal::Arr(xs) = v else {
        return Err(format!("field '{field}' must be an array"));
    };
    if xs.len() != N {
        return Err(format!("field '{field}' expected {N} words, got {}", xs.len()));
    }
    let mut out = [0u32; N];
    for (i, item) in xs.iter().enumerate() {
        let JsonVal::Str(s) = item else {
            return Err(format!("field '{field}[{i}]' must be a hex string"));
        };
        let clean = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")).unwrap_or(s);
        if clean.len() != 8 {
            return Err(format!("field '{field}[{i}]' must be 8 hex digits, got '{s}'"));
        }
        out[i] = u32::from_str_radix(clean, 16)
            .map_err(|_| format!("field '{field}[{i}]' invalid hex '{s}'"))?;
    }
    Ok(out)
}

fn run_verify_json(cfg: &RunConfig) -> ExitCode {
    if cfg.in_json.is_empty() {
        eprintln!("error: --mode verify-json requires --in-json <PATH>");
        return ExitCode::from(2);
    }
    let raw = match fs::read_to_string(&cfg.in_json) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("error: failed to read '{}': {e}", cfg.in_json);
            return ExitCode::from(2);
        }
    };
    let root = match parse_json_root(&raw) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("error: JSON parse failed: {e}");
            return ExitCode::from(2);
        }
    };

    let get_usize = |k: &str| -> Result<usize, String> {
        match root.get(k) {
            Some(JsonVal::Int(v)) if *v >= 0 => Ok(*v as usize),
            _ => Err(format!("missing or invalid non-negative int field '{k}'")),
        }
    };

    let lo = match get_usize("lo") {
        Ok(v) => v,
        Err(e) => { eprintln!("error: {e}"); return ExitCode::from(2); }
    };
    let hi = match get_usize("hi") {
        Ok(v) => v,
        Err(e) => { eprintln!("error: {e}"); return ExitCode::from(2); }
    };
    let exp_hi = match root.get("exp_hi") {
        Some(JsonVal::Int(v)) if *v >= 0 => *v as usize,
        _ => hi.max(39).min(MAX_ROUNDS - 1),
    };

    let exit_mode = match root.get("exit_mode") {
        Some(JsonVal::Str(s)) => match s.as_str() {
            "full8" => ExitMode::FullState8,
            "open_tail" => ExitMode::OpenTail,
            "ae_only" => ExitMode::ExitAEOnly,
            other => {
                eprintln!("error: unknown exit_mode '{other}' in JSON");
                return ExitCode::from(2);
            }
        },
        _ => ExitMode::FullState8,
    };
    let entry_mode = match root.get("entry_mode") {
        Some(JsonVal::Str(s)) => match s.as_str() {
            "shared_cv" => EntryMode::SharedCv,
            "pair_cv" => EntryMode::PairCv,
            other => {
                eprintln!("error: unknown entry_mode '{other}' in JSON");
                return ExitCode::from(2);
            }
        },
        _ => EntryMode::SharedCv,
    };

    let lanes = match root.get("lanes") {
        Some(JsonVal::Obj(m)) => m,
        _ => {
            eprintln!("error: missing 'lanes' object in JSON");
            return ExitCode::from(2);
        }
    };
    let (cv_l, m_l, cv_r, m_r) = match (lanes.get("L"), lanes.get("R")) {
        (Some(JsonVal::Obj(l)), Some(JsonVal::Obj(r))) => {
            let res = (|| -> Result<([u32; 8], [u32; 16], [u32; 8], [u32; 16]), String> {
                let cvl = parse_hex_u32_arr::<8>(l.get("cv").ok_or("missing lanes.L.cv")?, "lanes.L.cv")?;
                let ml = parse_hex_u32_arr::<16>(l.get("W").ok_or("missing lanes.L.W")?, "lanes.L.W")?;
                let cvr = parse_hex_u32_arr::<8>(r.get("cv").ok_or("missing lanes.R.cv")?, "lanes.R.cv")?;
                let mr = parse_hex_u32_arr::<16>(r.get("W").ok_or("missing lanes.R.W")?, "lanes.R.W")?;
                Ok((cvl, ml, cvr, mr))
            })();
            match res {
                Ok(t) => t,
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::from(2);
                }
            }
        }
        _ => {
            eprintln!("error: missing lanes.L or lanes.R in JSON");
            return ExitCode::from(2);
        }
    };

    let mut errors: Vec<String> = Vec::new();
    let opts = VerifyOptions {
        exit_mode,
        entry_mode,
        exp_hi,
        check_davies_meyer: false,
    };

    let vp = match verify_pair_ext(&cv_l, &cv_r, &m_l, &m_r, lo, hi, &opts) {
        Ok(v) => Some(v),
        Err(e) => {
            errors.push(e);
            None
        }
    };

    if let Some(ref vp) = vp {
        // Cross-check reported hwA / hwE / dw11 if present in JSON!
        if let Some(JsonVal::Arr(arr)) = root.get("hwA") {
            let got: Vec<u32> = arr
                .iter()
                .filter_map(|x| match x { JsonVal::Int(i) if *i >= 0 => Some(*i as u32), _ => None })
                .collect();
            if got != vp.hwa {
                errors.push(format!("hwA mismatch: json={got:?} vs recomputed={:?}", vp.hwa));
            }
        }
        if let Some(JsonVal::Arr(arr)) = root.get("hwE") {
            let got: Vec<u32> = arr
                .iter()
                .filter_map(|x| match x { JsonVal::Int(i) if *i >= 0 => Some(*i as u32), _ => None })
                .collect();
            if got != vp.hwe {
                errors.push(format!("hwE mismatch: json={got:?} vs recomputed={:?}", vp.hwe));
            }
        }
        if let Some(JsonVal::Str(s)) = root.get("dw11") {
            let clean = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")).unwrap_or(s);
            if let Ok(v) = u32::from_str_radix(clean, 16) {
                if v != vp.dw11 {
                    errors.push(format!("dw11 mismatch: json={v:#010x} vs recomputed={:#010x}", vp.dw11));
                }
            }
        }
        if matches!(root.get("dynamic_dw11"), Some(JsonVal::Bool(true))) {
            if let Err(e) = check_dynamic_dw11(&m_l, &m_r, 0x8000_0000) {
                errors.push(e);
            }
        }
        // Optional spec conformance verification
        if !cfg.spec_path.is_empty() {
            match load_gc_spec(&cfg.spec_path, cfg) {
                Ok(ps) => {
                    let (al, el) = sha256_trace(&cv_l, &vp.wl[..=hi]);
                    let (ar, er) = sha256_trace(&cv_r, &vp.wr[..=hi]);
                    let bit_matches = |l: u32, r: u32, m: &[u8; 32]| -> Option<usize> {
                        for b in 0..32 {
                            let idx = (((l >> b) & 1) << 1) | ((r >> b) & 1);
                            if (m[b] & (1u8 << idx)) == 0 {
                                return Some(b);
                            }
                        }
                        None
                    };
                    for r in 0..=ps.compact.exp_hi.min(vp.wl.len() - 1) {
                        if let Some(b) = bit_matches(vp.wl[r], vp.wr[r], &ps.compact.w_masks[r]) {
                            errors.push(format!("spec W[{r}] violated at bit {b}"));
                        }
                    }
                    for &(r, m) in &ps.compact.a_masks {
                        if r <= hi {
                            if let Some(b) = bit_matches(al[r + 4], ar[r + 4], &m) {
                                errors.push(format!("spec A[{r}] violated at bit {b}"));
                            }
                        }
                    }
                    for &(r, m) in &ps.compact.e_masks {
                        if r <= hi {
                            if let Some(b) = bit_matches(el[r + 4], er[r + 4], &m) {
                                errors.push(format!("spec E[{r}] violated at bit {b}"));
                            }
                        }
                    }
                }
                Err(e) => {
                    eprintln!("error: failed to load spec '{}': {e}", cfg.spec_path);
                    return ExitCode::from(2);
                }
            }
        }
    }

    if errors.is_empty() {
        let vp = vp.unwrap();
        let sa: u32 = vp.hwa.iter().sum();
        let se: u32 = vp.hwe.iter().sum();
        println!(
            "{{\"verdict\":\"VALID\",\"lo\":{lo},\"hi\":{hi},\"exp_hi\":{exp_hi},\"sumA\":{sa},\"sumE\":{se},\"dw11\":\"{:08x}\",\"errors\":[]}}",
            vp.dw11
        );
        ExitCode::SUCCESS
    } else {
        let errs_json = errors
            .iter()
            .map(|e| format!("\"{}\"", json_escape(e)))
            .collect::<Vec<_>>()
            .join(",");
        println!(
            "{{\"verdict\":\"INVALID\",\"lo\":{lo},\"hi\":{hi},\"exp_hi\":{exp_hi},\"errors\":[{errs_json}]}}"
        );
        ExitCode::from(1)
    }
}

/// Built-in soundness + speed self-test covering FIPS-180-4, `--uf-k 1|2|3|4`, `CompactModel`, and CaDiCaL FFI!
fn run_selftest(tab: &Tables) {
    let t0 = Instant::now();
    let cv: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
        0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    ];
    let m_l: [u32; 16] = [
        0x11111111, 0x22222222, 0x33333333, 0x44444444,
        0x55555555, 0x66666666, 0x77777777, 0x88888888,
        0x99999999, 0xdeadbeef, 0xcafebabe, 0x12345678,
        0x9abcdef0, 0x0fedcba9, 0x87654321, 0xabcdef01,
    ];
    let wl = expand_rounds(&m_l, 42);
    let (al, el) = sha256_trace(&cv, &wl);

    // 1. Test gc2bit propagation soundness across ALL 4 parameterized UF modes k=1,2,3,4 on a 42-round trace!
    for mode in [UfMode::Bits1, UfMode::Bits2, UfMode::Bits3, UfMode::Bits4] {
        let mut st = GcState::new_with_uf(5, 41, 41, mode);
        for r in 1..=41 {
            let mut ma = [0u8; 32];
            let mut me = [0u8; 32];
            for b in 0..32 {
                ma[b] = if ((al[r + 4] >> b) & 1) == 0 { BIT_00 } else { BIT_11 };
                me[b] = if ((el[r + 4] >> b) & 1) == 0 { BIT_00 } else { BIT_11 };
            }
            assert!(st.set_word_mask(w_a(r), &ma));
            assert!(st.set_word_mask(w_e(r), &me));
        }
        for r in 0..42 {
            let mut mw = [0u8; 32];
            for b in 0..32 {
                mw[b] = if ((wl[r] >> b) & 1) == 0 { BIT_00 } else { BIT_11 };
            }
            assert!(st.set_word_mask(w_w(r), &mw));
        }
        assert!(
            st.propagate(tab),
            "gc2bit (uf-k={}) rejected valid 42-round concrete trace!",
            mode.k()
        );
    }

    // 2. Test Parity UF cycle contradiction detection + undo!
    let mut uf = shamagic_rs::gc2bit::ParityUF::new(100);
    let mk = uf.mark();
    assert!(uf.unite(1, 2, 0));
    assert!(uf.unite(2, 3, 0));
    assert!(!uf.unite(1, 3, 1), "2-bit UF missed odd parity cycle!");
    assert_eq!(uf.conflicts_2bit, 1);
    uf.undo_to(mk);
    assert!(uf.rel(1, 3).is_none(), "2-bit UF undo failed!");

    // 3. Test CompactModel build speed & bit-exact FIPS-180-4 fidelity on a 20-step SFS window.
    let mut w_masks = vec![[MASK_EQ; 32]; 20];
    for r in [5, 6, 8, 13] {
        w_masks[r] = [MASK_ALL; 32];
    }
    let spec = CompactSpec::new(
        5,
        19,
        19,
        w_masks,
        vec![
            (16, [MASK_EQ; 32]),
            (17, [MASK_EQ; 32]),
            (18, [MASK_EQ; 32]),
            (19, [MASK_EQ; 32]),
        ],
        vec![
            (16, [MASK_EQ; 32]),
            (17, [MASK_EQ; 32]),
            (18, [MASK_EQ; 32]),
            (19, [MASK_EQ; 32]),
        ],
    );
    let t_b = Instant::now();
    let cm = CompactModel::build(&spec);
    let build_ms = t_b.elapsed().as_secs_f64() * 1000.0;
    let mut s = Solver::new(42);
    cm.load_into(&mut s);
    for r in 0..16 {
        for b in 0..32 {
            let bit = ((m_l[r] >> b) & 1) != 0;
            s.assume(if bit { cm.w_l[r][b] } else { -cm.w_l[r][b] });
            if cm.w_r[r][b] != cm.w_l[r][b] {
                s.assume(if bit { cm.w_r[r][b] } else { -cm.w_r[r][b] });
            }
        }
    }
    for r in 1..5 {
        for b in 0..32 {
            s.assume(if ((al[r + 4] >> b) & 1) != 0 { cm.a_l[r + 4][b] } else { -cm.a_l[r + 4][b] });
            s.assume(if ((el[r + 4] >> b) & 1) != 0 { cm.e_l[r + 4][b] } else { -cm.e_l[r + 4][b] });
        }
    }
    assert_eq!(
        s.solve_status(10_000, Some(Duration::from_secs(2))),
        SolveStatus::Sat,
        "compact 20-step SFS model rejected valid FIPS-180-4 trace!"
    );
    for r in 5..=19 {
        let mut got_a = 0u32;
        let mut got_e = 0u32;
        for b in 0..32 {
            if s.val(cm.a_l[r + 4][b]) { got_a |= 1u32 << b; }
            if s.val(cm.e_l[r + 4][b]) { got_e |= 1u32 << b; }
        }
        assert_eq!(got_a, al[r + 4], "CompactModel A[{r}] mismatch!");
        assert_eq!(got_e, el[r + 4], "CompactModel E[{r}] mismatch!");
    }
    for r in 16..20 {
        let mut got_w = 0u32;
        for b in 0..32 {
            if s.val(cm.w_l[r][b]) { got_w |= 1u32 << b; }
        }
        assert_eq!(got_w, wl[r], "CompactModel W[{r}] mismatch!");
    }
    let _ = format_gc_word(&[MASK_EQ; 32]);
    let _ = gc_row(0, 0);
    println!(
        "SELFTEST OK in {:.1}ms! cadical={} compact_sfs20: vars={} clauses={}, build={:.2}ms, bit_exact_FIPS=OK, uf_k1..4_R42=OK, 2bit_UF_cycle=OK",
        t0.elapsed().as_secs_f64() * 1000.0,
        Solver::signature(),
        cm.nvars,
        cm.nclauses,
        build_ms
    );
}

fn parse_f14_mode(s: &str) -> Result<F14ParityMode, String> {
    match s.to_ascii_lowercase().as_str() {
        "none" | "0" | "off" => Ok(F14ParityMode::None),
        "a" | "branch-a" | "f14a" => Ok(F14ParityMode::BranchA),
        "b" | "branch-b" | "f14b" => Ok(F14ParityMode::BranchB),
        "union" | "ab" | "both" => Ok(F14ParityMode::UnionAB),
        _ => Err(format!(
            "invalid --f14-parities '{s}' (expected none, a, b, or union)"
        )),
    }
}

fn next_arg<'a>(args: &'a [String], i: &mut usize, flag: &str) -> Result<&'a str, String> {
    let next = *i + 1;
    match args.get(next) {
        Some(v) => {
            *i = next;
            Ok(v.as_str())
        }
        None => Err(format!("flag '{flag}' requires a value")),
    }
}

fn print_usage() {
    eprintln!(
        "shamagic-rs v0.2.0\n\
         Usage:\n  \
           shamagic-rs --mode <selftest|gc|lns|append-exp|append-exp40|verify-json> [OPTIONS]\n\
         Options:\n  \
           --preset <r42-05fe-dyn11|r42-fuse30|r42-p7-free8>\n  \
           --uf-k <1|2|3|4>             Parity UF bit-width (default: 2)\n  \
           --spec <PATH>                GC specification file\n  \
           --in-cnf <PATH> --out-cnf <PATH> --order <17..64> [--default-w-mask free|eq]\n  \
           --in-json <PATH>             Input hit JSON for --mode verify-json\n  \
           --out-hit <PATH>             Atomic JSON output path for SAT hits\n  \
           --threads <N> --time <SEC> --seed <U64>\n  \
           --dynamic-dw11               Preserve W[11] free + dW[18]=0x80000000\n  \
           --f14-parities <none|a|b|union>\n  \
           --free-active-w              Relax active W masks in LNS\n  \
           --max-word-hw-a <N> --max-hw-a <N> --max-word-hw-e <N>\n  \
           --a-word-conf <N> --e-word-conf <N> --leaf-conf <N> --near-leaf-open <N>\n  \
           --lns-probe-conf <N> --lns-probe-ms <N>"
    );
}

fn parse_cli(args: &[String]) -> Result<Option<RunConfig>, String> {
    let mut cfg = RunConfig::default();

    // First pass: apply --preset if given so explicit CLI flags override preset defaults cleanly.
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                print_usage();
                return Ok(None);
            }
            "--preset" => {
                let v = next_arg(args, &mut i, "--preset")?;
                apply_preset(&mut cfg, v)?;
            }
            _ => {}
        }
        i += 1;
    }

    // Second pass: apply all CLI arguments strictly.
    let mut i = 1;
    while i < args.len() {
        let flag = args[i].as_str();
        match flag {
            "-h" | "--help" => return Ok(None),
            "--preset" => {
                let _ = next_arg(args, &mut i, flag)?;
            }
            "--mode" => cfg.mode = next_arg(args, &mut i, flag)?.to_string(),
            "--spec" => cfg.spec_path = next_arg(args, &mut i, flag)?.to_string(),
            "--in-cnf" => cfg.in_cnf = next_arg(args, &mut i, flag)?.to_string(),
            "--out-cnf" => cfg.out_cnf = next_arg(args, &mut i, flag)?.to_string(),
            "--in-json" => cfg.in_json = next_arg(args, &mut i, flag)?.to_string(),
            "--order" => {
                let v = next_arg(args, &mut i, flag)?;
                cfg.target_order = v
                    .parse()
                    .map_err(|_| format!("invalid --order '{v}' (expected integer 17..=64)"))?;
            }
            "--default-w-mask" => {
                let v = next_arg(args, &mut i, flag)?;
                cfg.default_w_mask = match v.to_ascii_lowercase().as_str() {
                    "free" | "all" | "?" => DefaultWMask::Free,
                    "eq" | "-" => DefaultWMask::Eq,
                    _ => {
                        return Err(format!(
                            "invalid --default-w-mask '{v}' (expected free or eq)"
                        ))
                    }
                };
            }
            "--out-hit" => cfg.out_hit = next_arg(args, &mut i, flag)?.to_string(),
            "--threads" => {
                let v = next_arg(args, &mut i, flag)?;
                cfg.threads = v
                    .parse()
                    .map_err(|_| format!("invalid --threads '{v}'"))?;
            }
            "--time" => {
                let v = next_arg(args, &mut i, flag)?;
                cfg.time_s = v
                    .parse()
                    .map_err(|_| format!("invalid --time '{v}'"))?;
            }
            "--seed" => {
                let v = next_arg(args, &mut i, flag)?;
                cfg.seed = v
                    .parse()
                    .map_err(|_| format!("invalid --seed '{v}'"))?;
            }
            "--uf-k" => {
                let v = next_arg(args, &mut i, flag)?;
                let k: u8 = v
                    .parse()
                    .map_err(|_| format!("invalid --uf-k '{v}' (expected 1, 2, 3, or 4)"))?;
                cfg.uf_mode = UfMode::from_u8(k)?;
            }
            "--max-word-hw-a" => {
                let v = next_arg(args, &mut i, flag)?;
                cfg.max_word_hw_a = v
                    .parse()
                    .map_err(|_| format!("invalid --max-word-hw-a '{v}'"))?;
            }
            "--max-hw-a" => {
                let v = next_arg(args, &mut i, flag)?;
                cfg.max_hw_a = v
                    .parse()
                    .map_err(|_| format!("invalid --max-hw-a '{v}'"))?;
            }
            "--max-word-hw-e" => {
                let v = next_arg(args, &mut i, flag)?;
                cfg.max_word_hw_e = v
                    .parse()
                    .map_err(|_| format!("invalid --max-word-hw-e '{v}'"))?;
            }
            "--a-word-conf" => {
                let v = next_arg(args, &mut i, flag)?;
                cfg.a_word_conf = v
                    .parse()
                    .map_err(|_| format!("invalid --a-word-conf '{v}'"))?;
            }
            "--e-word-conf" => {
                let v = next_arg(args, &mut i, flag)?;
                cfg.e_word_conf = v
                    .parse()
                    .map_err(|_| format!("invalid --e-word-conf '{v}'"))?;
            }
            "--leaf-conf" => {
                let v = next_arg(args, &mut i, flag)?;
                cfg.leaf_conf = v
                    .parse()
                    .map_err(|_| format!("invalid --leaf-conf '{v}'"))?;
            }
            "--near-leaf-open" => {
                let v = next_arg(args, &mut i, flag)?;
                cfg.near_leaf_open = v
                    .parse()
                    .map_err(|_| format!("invalid --near-leaf-open '{v}'"))?;
            }
            "--lns-probe-conf" => {
                let v = next_arg(args, &mut i, flag)?;
                cfg.lns_probe_conf = v
                    .parse()
                    .map_err(|_| format!("invalid --lns-probe-conf '{v}'"))?;
            }
            "--lns-probe-ms" => {
                let v = next_arg(args, &mut i, flag)?;
                cfg.lns_probe_ms = v
                    .parse()
                    .map_err(|_| format!("invalid --lns-probe-ms '{v}'"))?;
            }
            "--free-active-w" => cfg.free_active_w = true,
            "--dynamic-dw11" => cfg.dynamic_dw11 = true,
            "--f14-parities" => {
                let v = next_arg(args, &mut i, flag)?;
                cfg.f14_parities = parse_f14_mode(v)?;
            }
            other => return Err(format!("unknown argument: '{other}'")),
        }
        i += 1;
    }

    // Validate mode & numeric invariants!
    match cfg.mode.as_str() {
        "selftest" | "gc" | "lns" | "append-exp" | "append-exp40" | "verify-json" => {}
        other => {
            return Err(format!(
                "unknown --mode '{other}' (expected selftest, gc, lns, append-exp, append-exp40, or verify-json)"
            ));
        }
    }
    if cfg.threads == 0 {
        return Err("--threads must be >= 1".into());
    }
    if !cfg.time_s.is_finite() || cfg.time_s <= 0.0 || cfg.time_s > 1e9 {
        return Err(format!(
            "--time must be finite and in (0, 1e9], got {}",
            cfg.time_s
        ));
    }
    if cfg.lns_probe_ms == 0 {
        return Err("--lns-probe-ms must be >= 1".into());
    }
    if matches!(cfg.mode.as_str(), "append-exp" | "append-exp40") {
        if !(17..=64).contains(&cfg.target_order) {
            return Err(format!(
                "--order must be in 17..=64, got {}",
                cfg.target_order
            ));
        }
        if cfg.in_cnf.is_empty() || cfg.out_cnf.is_empty() {
            return Err(format!(
                "--mode {} requires --in-cnf <PATH> and --out-cnf <PATH>",
                cfg.mode
            ));
        }
    }
    if matches!(cfg.mode.as_str(), "gc" | "lns") && cfg.spec_path.is_empty() {
        return Err(format!("--mode {} requires --spec <PATH>", cfg.mode));
    }

    Ok(Some(cfg))
}

fn run_append_exp(cfg: &RunConfig) -> ExitCode {
    let t0 = Instant::now();
    // Default omitted W masks to MASK_ALL (free!), NEVER silently forcing dW == 0!
    let fill = match cfg.default_w_mask {
        DefaultWMask::Free => MASK_ALL,
        DefaultWMask::Eq => MASK_EQ,
    };
    let len = cfg.target_order.max(MAX_ROUNDS);
    let mut w_masks = vec![[fill; 32]; len];
    let mut w_seen = vec![false; len];

    if !cfg.spec_path.is_empty() {
        let txt = match fs::read_to_string(&cfg.spec_path) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("error: failed to read spec '{}': {e}", cfg.spec_path);
                return ExitCode::from(2);
            }
        };
        for (line_no_0, raw_line) in txt.lines().enumerate() {
            let line_no = line_no_0 + 1;
            let line = raw_line.split('#').next().unwrap_or("").trim();
            if line.is_empty() {
                continue;
            }
            let tok: Vec<&str> = line.split_whitespace().collect();
            if tok[0] == "W" {
                if tok.len() != 3 {
                    eprintln!(
                        "error: {}:{line_no}: W directive requires 2 arguments (round mask)",
                        cfg.spec_path
                    );
                    return ExitCode::from(2);
                }
                let r: usize = match tok[1].parse() {
                    Ok(v) => v,
                    Err(_) => {
                        eprintln!(
                            "error: {}:{line_no}: invalid W round '{}'",
                            cfg.spec_path, tok[1]
                        );
                        return ExitCode::from(2);
                    }
                };
                if r >= cfg.target_order {
                    eprintln!(
                        "error: {}:{line_no}: W round {r} >= --order {}",
                        cfg.spec_path, cfg.target_order
                    );
                    return ExitCode::from(2);
                }
                let parsed = match try_parse_gc_word(tok[2]) {
                    Ok(m) => m,
                    Err(e) => {
                        eprintln!("error: {}:{line_no}: {e}", cfg.spec_path);
                        return ExitCode::from(2);
                    }
                };
                if w_seen[r] {
                    for b in 0..32 {
                        w_masks[r][b] &= parsed[b];
                        if w_masks[r][b] == 0 {
                            eprintln!(
                                "error: {}:{line_no}: contradictory duplicate W {r} at bit {b}",
                                cfg.spec_path
                            );
                            return ExitCode::from(2);
                        }
                    }
                } else {
                    w_masks[r] = parsed;
                    w_seen[r] = true;
                }
            }
        }
    }

    match hybrid_cnf::append_exp_cnf(&cfg.in_cnf, &cfg.out_cnf, cfg.target_order, &w_masks) {
        Ok(st) => {
            println!(
                "APPEND_EXP OK state_steps={} w_start={} order={} vars={}->{} clauses={}->{} wall_ms={:.1}",
                st.state_steps,
                st.w_start,
                st.target_order,
                st.old_vars,
                st.new_vars,
                st.old_clauses,
                st.new_clauses,
                t0.elapsed().as_secs_f64() * 1000.0
            );
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("error: append-exp failed: {e}");
            ExitCode::from(1)
        }
    }
}

fn run_gc(ps: ParsedSpec, cfg: RunConfig, tab: Arc<Tables>) -> ExitCode {
    let t_start = Instant::now();
    // Pre-check root gc2bit consistency cleanly (never panic on root UNSAT!).
    if init_gc_state(&ps, &cfg, &tab).is_none() {
        println!(
            "RESULT UNSAT mode=gc2bit reason=root_gc2bit_unsat uf_k={} time={:.3}",
            cfg.uf_mode.k(),
            t_start.elapsed().as_secs_f64()
        );
        return ExitCode::SUCCESS;
    }

    let t_enc = Instant::now();
    let model = match CompactModel::try_build(&ps.compact) {
        Ok(m) => Arc::new(m),
        Err(e) => {
            eprintln!("[GC2BIT ERROR] failed to build CompactModel: {e}");
            return ExitCode::from(2);
        }
    };
    eprintln!(
        "[GC2BIT INIT] lo={} hi={} exp_hi={} exit={:?} entry={:?} dyn_dw11={} uf_k={} vars={} clauses={} build_ms={:.2} threads={}",
        ps.compact.lo,
        ps.compact.hi,
        ps.compact.exp_hi,
        ps.compact.exit_mode,
        ps.compact.entry_mode,
        ps.compact.dynamic_dw11,
        cfg.uf_mode.k(),
        model.nvars,
        model.nclauses,
        t_enc.elapsed().as_secs_f64() * 1000.0,
        cfg.threads
    );

    let stop = Arc::new(AtomicBool::new(false));
    let deadline = Instant::now() + Duration::from_secs_f64(cfg.time_s);
    let (hit_tx, hit_rx) = mpsc::channel::<(usize, HitRecord)>();
    let mut handles = Vec::new();
    for tid in 0..cfg.threads {
        let model = Arc::clone(&model);
        let tab = Arc::clone(&tab);
        let ps = ps.clone();
        let cfg = cfg.clone();
        let stop = Arc::clone(&stop);
        let hit_tx = hit_tx.clone();
        handles.push(thread::spawn(move || {
            let st = init_gc_state(&ps, &cfg, &tab).expect("root gc2bit already verified");
            let stabilize_only = if cfg.stabilize_portfolio {
                tid % 2 == 1
            } else {
                true
            };
            let mut solver =
                Solver::new_configured(mix_seed(cfg.seed, tid), stabilize_only, Some(Arc::clone(&stop)));
            model.load_into(&mut solver);
            let vars = GcWorker::build_vars(ps.compact.lo, ps.compact.hi);
            let worker = GcWorker {
                tid,
                st,
                tab,
                model,
                solver,
                vars,
                nogoods: Vec::new(),
                div_blocks: Vec::new(),
                dec_stack: Vec::with_capacity(512),
                backjump_to: -1,
                force_restart: false,
                root_unsat: false,
                verify_failed: false,
                cfg: cfg.clone(),
                rng: Rng::new(splitmix_tid_seed(cfg.seed, tid)),
                deadline,
                stop,
                hit_tx,
                nodes: 0,
                confl: 0,
                orc_calls: 0,
                orc_ns: 0,
                leaves: 0,
                leaves_alive: 0,
                bj_gain: 0,
                min_open_a: usize::MAX,
                min_open_all: usize::MAX,
            };
            worker.run()
        }));
    }
    drop(hit_tx);

    // Wait for first verified hit (or all senders closing) so SAT witness is saved immediately!
    let first_hit = hit_rx.recv().ok();
    let hit_wall = t_start.elapsed().as_secs_f64();
    if let Some((_, ref hit)) = first_hit {
        stop.store(true, Ordering::Relaxed);
        emit_verified_hit(&cfg.out_hit, "rust_gc2bit", &ps.compact, hit, hit_wall);
    }

    let mut tot_nodes = 0u64;
    let mut tot_confl = 0u64;
    let mut tot_orc = 0u64;
    let mut tot_orc_ns = 0u64;
    let mut tot_leaves = 0u64;
    let mut tot_la = 0u64;
    let mut tot_bj = 0u64;
    let mut tot_uf_c = 0u64;
    let mut tot_uf_d = 0u64;
    let mut best_a = usize::MAX;
    let mut best_all = usize::MAX;
    let mut any_exhausted = false;
    let mut any_verify_fail = false;

    for h in handles {
        let out = h.join().unwrap();
        tot_nodes += out.nodes;
        tot_confl += out.confl;
        tot_orc += out.orc_calls;
        tot_orc_ns += out.orc_ns;
        tot_leaves += out.leaves;
        tot_la += out.leaves_alive;
        tot_bj += out.bj_gain;
        tot_uf_c += out.uf_conf;
        tot_uf_d += out.uf_ded;
        best_a = best_a.min(out.min_open_a);
        best_all = best_all.min(out.min_open_all);
        any_exhausted |= out.exhausted;
        any_verify_fail |= out.verify_failed;
    }

    let wall = t_start.elapsed().as_secs_f64();
    if let Some((tid, hit)) = first_hit {
        let sa: u32 = hit.hwa.iter().sum();
        let se: u32 = hit.hwe.iter().sum();
        println!(
            "RESULT SAT mode=gc2bit tid={tid} uf_k={} time={hit_wall:.3} nodes={tot_nodes} confl={tot_confl} leaves={tot_leaves}(alive={tot_la}) bj={tot_bj} orc={tot_orc}({:.2}s) uf_conf={tot_uf_c} uf_ded={tot_uf_d} dw11={:#010x} hwA={:?}({sa}) hwE={:?}({se})",
            cfg.uf_mode.k(),
            tot_orc_ns as f64 * 1e-9,
            hit.dw11,
            hit.hwa,
            hit.hwe
        );
        ExitCode::SUCCESS
    } else if any_verify_fail {
        println!(
            "RESULT ERROR mode=gc2bit reason=verify_fail uf_k={} time={wall:.3} nodes={tot_nodes} confl={tot_confl}",
            cfg.uf_mode.k()
        );
        ExitCode::from(1)
    } else if any_exhausted {
        println!(
            "RESULT UNSAT mode=gc2bit uf_k={} time={wall:.3} nodes={tot_nodes} confl={tot_confl} leaves={tot_leaves}(alive={tot_la}) bj={tot_bj} orc={tot_orc}({:.2}s) uf_conf={tot_uf_c} uf_ded={tot_uf_d}",
            cfg.uf_mode.k(),
            tot_orc_ns as f64 * 1e-9
        );
        ExitCode::SUCCESS
    } else {
        println!(
            "RESULT UNKNOWN mode=gc2bit uf_k={} time={wall:.3} nodes={tot_nodes} confl={tot_confl} leaves={tot_leaves}(alive={tot_la}) bj={tot_bj} minA={best_a} minAll={best_all} orc={tot_orc}({:.2}s) uf_conf={tot_uf_c} uf_ded={tot_uf_d}",
            cfg.uf_mode.k(),
            tot_orc_ns as f64 * 1e-9
        );
        ExitCode::SUCCESS
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    let cfg = match parse_cli(&args) {
        Ok(Some(c)) => c,
        Ok(None) => return ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::from(2);
        }
    };

    if cfg.mode == "verify-json" {
        return run_verify_json(&cfg);
    }

    if matches!(cfg.mode.as_str(), "append-exp" | "append-exp40") {
        return run_append_exp(&cfg);
    }

    let tab = Arc::new(Tables::build());
    if cfg.mode == "selftest" {
        run_selftest(&tab);
        return ExitCode::SUCCESS;
    }

    let ps = match load_gc_spec(&cfg.spec_path, &cfg) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::from(2);
        }
    };

    match cfg.mode.as_str() {
        "lns" => run_lns(ps, cfg, tab),
        "gc" => run_gc(ps, cfg, tab),
        _ => unreachable!(),
    }
}
