//! Pure-Rust Hybrid 40-Round Message-Expansion CNF Appender (`--mode append-exp40`).
//!
//! Takes a compact `pairspec -r R_S` CNF (e.g. R_S = 17 for 8R or R_S = 20 for 11R)
//! and appends ONLY the message expansion W[R_S..target_order-1] (`s0`, `s1`,
//! `add.W.r0`, `add.W.r1`, `W`, plus `d = f ^ g` and `gc.spec` W-masks) in
//! `shaman_v25_hybrid`'s exact variable naming and 2-carry adder format, setting:
//!   `c order <target_order>`
//!   `c state_steps <R_S>`
//!
//! Eliminates ALL 20-23 dead compression rounds (`A[R_S..39]`, `E[R_S..39]`,
//! `T[R_S..39]`, `Ch`, `Maj`, `Sigma0`, `Sigma1`) while giving `shaman_v25_hybrid`
//! full 40-round `W[0..39]` propagation, word-wise `W` adders, and Lean-4 `s0`/`s1`
//! cross-step chains — and passing `shaman`'s `verify_model()` with 0 errors!

use crate::encoder::{BIT_00, BIT_01, BIT_10, BIT_11, MASK_ALL, MASK_EQ, MASK_X};
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufWriter, Write};

/// A cube (mask, val) over k <= 9 variables: matches assignment `a` iff `(a & mask) == val`.
/// Encodes the blocking clause falsified iff `(a & mask) == val`.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct ClauseTemplate {
    pub mask: u16,
    pub val: u16,
}

/// Build an exact, auxiliary-variable-free prime-implicant CNF cover for a
/// SHA-256 2-carry adder column with `nin` input bits (4, 5, or 6) and
/// 3 output bits `(z, r0, r1)` at bit indices `nin, nin+1, nin+2`:
///   popcount(inputs) == z + 2*r0 + 4*r1.
pub fn build_adder_column_clauses(nin: usize) -> Vec<ClauseTemplate> {
    assert!(nin >= 4 && nin <= 6, "expected nin in 4..=6, got {nin}");
    let k = nin + 3;
    let total = 1usize << k;
    let in_mask = (1usize << nin) - 1;

    let is_valid = |a: usize| -> bool {
        let s = (a & in_mask).count_ones() as usize;
        let rhs = ((a >> nin) & 1) + 2 * ((a >> (nin + 1)) & 1) + 4 * ((a >> (nin + 2)) & 1);
        s == rhs
    };

    // Collect all forbidden minterms (where !is_valid(a))
    let mut forbidden = vec![false; total];
    let mut level: Vec<(u16, u16)> = Vec::new();
    let full_mask = ((1u32 << k) - 1) as u16;
    for a in 0..total {
        if !is_valid(a) {
            forbidden[a] = true;
            level.push((full_mask, a as u16));
        }
    }

    // Quine-McCluskey merging to enumerate all prime implicants of the forbidden set.
    let mut primes: Vec<(u16, u16)> = Vec::new();
    while !level.is_empty() {
        level.sort_unstable();
        level.dedup();
        let mut used = vec![false; level.len()];
        let mut next: Vec<(u16, u16)> = Vec::new();
        for i in 0..level.len() {
            let (m1, v1) = level[i];
            for j in (i + 1)..level.len() {
                let (m2, v2) = level[j];
                if m1 != m2 {
                    continue;
                }
                let diff = v1 ^ v2;
                if diff.count_ones() == 1 {
                    used[i] = true;
                    used[j] = true;
                    let nm = m1 & !diff;
                    let nv = v1 & nm;
                    next.push((nm, nv));
                }
            }
        }
        for (i, &c) in level.iter().enumerate() {
            if !used[i] {
                primes.push(c);
            }
        }
        level = next;
    }
    primes.sort_unstable();
    primes.dedup();

    // Greedy set-cover (preferring shorter clauses, then highest uncovered coverage)
    let mut covered = vec![false; total];
    let mut remaining = 0usize;
    for a in 0..total {
        if forbidden[a] {
            remaining += 1;
        } else {
            covered[a] = true;
        }
    }

    // Precompute covered minterms per prime
    let prime_cov: Vec<Vec<usize>> = primes
        .iter()
        .map(|&(m, v)| {
            (0..total)
                .filter(|&a| ((a as u16) & m) == v)
                .collect()
        })
        .collect();

    let mut chosen: Vec<ClauseTemplate> = Vec::new();

    // First pick any essential prime implicants (unique cover of some forbidden minterm)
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
                chosen.push(ClauseTemplate { mask: primes[who].0, val: primes[who].1 });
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
        let mut best_score = (0usize, 0i32); // (new_cov, -lit_count)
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
        chosen.push(ClauseTemplate { mask: primes[best_pi].0, val: primes[best_pi].1 });
        for &x in &prime_cov[best_pi] {
            if !covered[x] {
                covered[x] = true;
                remaining -= 1;
            }
        }
    }

    // Soundness & completeness self-check over ALL 2^k truth assignments!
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

fn emit_clause(out: &mut Vec<u8>, lits: &[i32], count: &mut usize) {
    for &l in lits {
        write!(out, "{l} ").unwrap();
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
    let mut buf = [0i32; 12];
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

fn emit_bit_mask(out: &mut Vec<u8>, f: i32, g: i32, d: i32, mask: u8, count: &mut usize) {
    assert_ne!(mask, 0, "empty 16-state mask in append_exp40");
    if mask == MASK_ALL {
        return;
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
}

pub struct AppendStats {
    pub state_steps: usize,
    pub target_order: usize,
    pub old_vars: usize,
    pub new_vars: usize,
    pub old_clauses: usize,
    pub new_clauses: usize,
}

/// Append message expansion rounds `R_S..target_order` onto a `pairspec -r R_S` CNF.
/// `w_masks` must have length >= `target_order` (masks for `i >= R_S` are enforced;
/// masks for `i < R_S` are left as encoded in `in_cnf_path`).
pub fn append_exp40_cnf(
    in_cnf_path: &str,
    out_cnf_path: &str,
    target_order: usize,
    w_masks: &[[u8; 32]],
) -> AppendStats {
    assert!(target_order >= 17 && target_order <= 64);
    assert!(w_masks.len() >= target_order);

    let content = fs::read_to_string(in_cnf_path).expect("failed to read input CNF");
    let mut old_vars = 0usize;
    let mut old_clauses = 0usize;
    let mut names: HashMap<String, i32> = HashMap::new();
    let mut header_seen = false;

    for line in content.lines() {
        if let Some(rest) = line.strip_prefix("p cnf ") {
            let mut it = rest.split_whitespace();
            old_vars = it.next().unwrap().parse().unwrap();
            old_clauses = it.next().unwrap().parse().unwrap();
            header_seen = true;
        } else if let Some(rest) = line.strip_prefix("c ") {
            let mut it = rest.split_whitespace();
            if let (Some(k), Some(v)) = (it.next(), it.next()) {
                if it.next().is_none() {
                    if let Ok(num) = v.parse::<i32>() {
                        names.insert(k.to_string(), num);
                    }
                }
            }
        }
    }
    assert!(header_seen, "missing 'p cnf' header in {in_cnf_path}");
    let r_s = *names.get("order").expect("missing 'c order' comment in input CNF") as usize;
    assert!(
        r_s >= 16 && r_s < target_order,
        "expected 16 <= order < {target_order}, got {r_s}"
    );

    let mut w_f = vec![0i32; target_order];
    let mut w_g = vec![0i32; target_order];
    let mut w_d = vec![0i32; target_order];
    for i in 0..r_s {
        w_f[i] = *names.get(&format!("W_{i}_f")).expect("missing W_i_f");
        w_g[i] = *names.get(&format!("W_{i}_g")).expect("missing W_i_g");
        w_d[i] = *names.get(&format!("DW_{i}_g")).expect("missing DW_i_g");
    }

    let tpl4 = build_adder_column_clauses(4);
    let tpl5 = build_adder_column_clauses(5);
    let tpl6 = build_adder_column_clauses(6);

    let mut next_var = (old_vars as i32) + 1;
    let mut alloc_word = || -> i32 {
        let base = next_var;
        next_var += 32;
        base
    };

    let mut added_clauses: Vec<u8> = Vec::with_capacity(8 * 1024 * 1024);
    let mut added_comments: Vec<u8> = Vec::with_capacity(64 * 1024);
    let mut added_count = 0usize;

    for i in r_s..target_order {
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

        // 2. s0[i], s1[i], and 4-operand carry-save adder W[i] = W[i-16] + s0[i] + W[i-7] + s1[i]
        //    on BOTH lanes (f and g).
        for lane in 0..2 {
            let (w_cur, w16, w15, w7, w2, s0, s1, r0, r1) = if lane == 0 {
                (wf, w_f[i - 16], w_f[i - 15], w_f[i - 7], w_f[i - 2], s0f, s1f, r0f, r1f)
            } else {
                (wg, w_g[i - 16], w_g[i - 15], w_g[i - 7], w_g[i - 2], s0g, s1g, r0g, r1g)
            };

            for j in 0..32i32 {
                // s0 = rotr(W[i-15], 7) ^ rotr(W[i-15], 18) ^ (W[i-15] >> 3)
                let a0 = w15 + ((j + 7) & 31);
                let b0 = w15 + ((j + 18) & 31);
                if j < 29 {
                    emit_xor3_eq(&mut added_clauses, s0 + j, a0, b0, w15 + (j + 3), &mut added_count);
                } else {
                    emit_xor2_eq(&mut added_clauses, s0 + j, a0, b0, &mut added_count);
                }

                // s1 = rotr(W[i-2], 17) ^ rotr(W[i-2], 19) ^ (W[i-2] >> 10)
                let a1 = w2 + ((j + 17) & 31);
                let b1 = w2 + ((j + 19) & 31);
                if j < 22 {
                    emit_xor3_eq(&mut added_clauses, s1 + j, a1, b1, w2 + (j + 10), &mut added_count);
                } else {
                    emit_xor2_eq(&mut added_clauses, s1 + j, a1, b1, &mut added_count);
                }

                // 4-operand carry-save adder column j matching model.cpp:118-130 & 514-532
                if j == 0 {
                    let vars = [w16, s0, w7, s1, w_cur, r0, r1];
                    emit_template_clauses(&mut added_clauses, &vars, &tpl4, &mut added_count);
                } else if j == 1 {
                    let vars = [w16 + 1, s0 + 1, w7 + 1, s1 + 1, r0, w_cur + 1, r0 + 1, r1 + 1];
                    emit_template_clauses(&mut added_clauses, &vars, &tpl5, &mut added_count);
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
                    emit_template_clauses(&mut added_clauses, &vars, &tpl6, &mut added_count);
                }
            }
        }

        // 3. Enforce W[i] differential bit masks from gc.spec
        for j in 0..32 {
            emit_bit_mask(
                &mut added_clauses,
                wf + (j as i32),
                wg + (j as i32),
                wd + (j as i32),
                w_masks[i][j],
                &mut added_count,
            );
        }
    }

    let new_vars = (next_var - 1) as usize;
    let new_clauses = old_clauses + added_count;

    let file = File::create(out_cnf_path).expect("failed to create output hybrid CNF");
    let mut w = BufWriter::with_capacity(1 << 20, file);
    writeln!(w, "p cnf {new_vars} {new_clauses}").unwrap();
    for line in content.lines() {
        if line.starts_with("p cnf ") {
            continue;
        }
        if line.starts_with("c order ") {
            writeln!(w, "c order {target_order}").unwrap();
            writeln!(w, "c state_steps {r_s}").unwrap();
            continue;
        }
        w.write_all(line.as_bytes()).unwrap();
        w.write_all(b"\n").unwrap();
    }
    w.write_all(&added_clauses).unwrap();
    w.write_all(&added_comments).unwrap();
    w.flush().unwrap();

    AppendStats {
        state_steps: r_s,
        target_order,
        old_vars,
        new_vars,
        old_clauses,
        new_clauses,
    }
}
