//! Comprehensive regression & verification test suite for shamagic-rs v0.2.
//! Covers every CRITICAL and HIGH bug from Audits 1-5 plus all new v0.2 features.

use shamagic_rs::cadical::{mix_seed, sanitize_seed, SolveStatus, Solver, SolverState, CADICAL_MAX_SEED};
use shamagic_rs::encoder::{
    parse_gc_word, r42_05fe_f14_parity_eqs, try_parse_gc_char, try_parse_gc_word, CompactModel,
    CompactSpec, F14ParityMode, ModDiffEq, BIT_00, BIT_01, BIT_10, BIT_11, MASK_ALL, MASK_EQ,
    MASK_X, R42_05FE_DW14, R42_05FE_F14_FIXED_MASK, R42_05FE_F14_FIXED_VAL,
};
use shamagic_rs::gc2bit::{
    node_id, w_a, w_ch, w_e, w_maj, w_s0, w_w, AffineElem, GcState, ParityUF, ParityUfK, Tables,
    UfMaskK, UfMode,
};
use shamagic_rs::hybrid_cnf::{
    append_exp_cnf, build_adder_column_clauses, get_adder_column_clauses,
};
use shamagic_rs::sha256::{
    check_dynamic_dw11, expand40, expand64, expand_rounds, gc_row, rewind_to_cv, s0, s1,
    sha256_trace, verify_pair, verify_pair_ext, EntryMode, ExitMode, VerifyOptions,
};
use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

static TEST_TMP_ID: AtomicU64 = AtomicU64::new(0);

fn tmp_path(name: &str) -> PathBuf {
    let id = TEST_TMP_ID.fetch_add(1, Ordering::Relaxed);
    let mut p = std::env::temp_dir();
    p.push(format!(
        "shamagic_rs_v02_test_{}_{}_{}",
        std::process::id(),
        id,
        name
    ));
    p
}

/// Helper to create a valid minimal clean `R_S = 16` CNF with W_0..W_15 comments.
fn make_clean_rs16_cnf(order_line: &str, extra_clauses: &str) -> String {
    let mut s = String::new();
    let base_vars = 16 * 3 * 32; // 1536
    s.push_str(&format!("p cnf {base_vars} 1\n"));
    s.push_str(order_line);
    if !order_line.ends_with('\n') {
        s.push('\n');
    }
    let mut v = 1;
    for i in 0..16 {
        s.push_str(&format!("c W_{i}_f {v}\n"));
        v += 32;
        s.push_str(&format!("c W_{i}_g {v}\n"));
        v += 32;
        s.push_str(&format!("c DW_{i}_g {v}\n"));
        v += 32;
    }
    s.push_str("1 -1 0\n");
    s.push_str(extra_clauses);
    s
}

// =========================================================================
// 1. AGENT5: CaDiCaL FFI, limits, assumptions, seeds, stop, state tracking
// =========================================================================

#[test]
fn test_cadical_limit_minus_one_clears_sticky_limit() {
    // Build a tiny pigeonhole PHP(5, 4) UNSAT instance that needs >1 conflict to refute.
    let mut s = Solver::new(42);
    let var = |p: i32, h: i32| -> i32 { p * 4 + h + 1 };
    // Every pigeon in at least one hole
    for p in 0..5 {
        s.add_clause(&[var(p, 0), var(p, 1), var(p, 2), var(p, 3)]);
    }
    // No two pigeons in the same hole
    for h in 0..4 {
        for p1 in 0..5 {
            for p2 in (p1 + 1)..5 {
                s.add_clause(&[-var(p1, h), -var(p2, h)]);
            }
        }
    }
    // First solve with tiny conflict limit 1 -> must hit budget (Unknown).
    let st1 = s.solve_status(1, None);
    assert_eq!(st1, SolveStatus::Unknown, "expected Unknown under 1-conflict limit");
    assert_eq!(s.state(), SolverState::Unknown);

    // Second solve with conf = -1 (unlimited): MUST clear sticky conflict limit via i64 -1!
    let st2 = s.solve_status(-1, None);
    assert_eq!(
        st2,
        SolveStatus::Unsat,
        "conf=-1 failed to clear sticky conflict limit (FFI-1/FFI-2 regression)"
    );
    assert_eq!(s.state(), SolverState::Unsat);
}

#[test]
fn test_cadical_negative_seed_no_clamp_and_mix() {
    let s1 = Solver::new(-1);
    let s2 = Solver::new(-2);
    let s3 = Solver::new(i32::MIN);
    let s4 = Solver::new(4269);
    assert_eq!(s4.applied_seed(), 4269);
    assert!((0..=CADICAL_MAX_SEED).contains(&s1.applied_seed()));
    assert!((0..=CADICAL_MAX_SEED).contains(&s2.applied_seed()));
    assert!((0..=CADICAL_MAX_SEED).contains(&s3.applied_seed()));
    // Must NOT collapse all negative seeds to 0!
    assert_ne!(s1.applied_seed(), s2.applied_seed());
    assert_ne!(s1.applied_seed(), s3.applied_seed());
    assert_eq!(s1.get_option("seed").unwrap(), s1.applied_seed());

    let m0 = mix_seed(0xdead_beef_u64, 0);
    let m1 = mix_seed(0xdead_beef_u64, 1);
    assert_ne!(m0, m1);
    assert!((0..CADICAL_MAX_SEED).contains(&m0));
    assert!((0..CADICAL_MAX_SEED).contains(&m1));
    assert_eq!(sanitize_seed(69), 69);
}

#[test]
fn test_cadical_buffered_assumptions_no_leak_on_early_exit() {
    let mut s = Solver::new(42);
    s.add_clause(&[1, 2]);
    s.freeze(1);
    s.freeze(2);

    // Simulate partial assumption sequence aborted before solve!
    s.assume(-1);
    s.assume(-2);
    assert_eq!(s.pending_assumptions_len(), 2);
    s.clear_assumptions();
    assert_eq!(s.pending_assumptions_len(), 0);

    // Subsequent solve without assumptions MUST be SAT (stale -1, -2 did NOT leak into C++!).
    assert_eq!(s.solve_status(-1, None), SolveStatus::Sat);
    assert_eq!(s.state(), SolverState::Sat);
}

#[test]
fn test_cadical_duration_max_and_stop_flag_and_option_check() {
    let stop = Arc::new(AtomicBool::new(false));
    let mut s = Solver::with_stop(42, Some(Arc::clone(&stop)));
    // Unknown option must return Err (not silent no-op).
    assert!(s.set_option("stablizeonly_typo", 1).is_err());
    s.add_clause(&[1]);
    // Post-Configuring non-logging option must return Err (not SIGABRT).
    assert!(s.set_option("seed", 99).is_err());

    // Duration::MAX must NOT overflow Instant::now() + d!
    assert_eq!(s.solve_status(-1, Some(Duration::MAX)), SolveStatus::Sat);
    assert!(s.val(1));

    // When stop is already true, solve_status returns Unknown immediately and clears assumptions.
    stop.store(true, Ordering::Relaxed);
    s.assume(-1);
    assert_eq!(s.solve_status(-1, Some(Duration::from_secs(5))), SolveStatus::Unknown);
    assert_eq!(s.pending_assumptions_len(), 0);
}

// =========================================================================
// 2. AGENT2: SHA-256 8/8-word verify_pair, R=42..64, encoder C3/C4/H1/H2/M2/M4,
//            dynamic dW[11], R42_05FE F_14 pop-2 XOR parities
// =========================================================================

#[test]
fn test_fips_sha256_64r_and_rewind() {
    let iv: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
        0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    ];
    let mut m = [0u32; 16];
    m[0] = 0x61626380;
    m[15] = 24;
    let w40 = expand40(&m);
    let (a, e) = sha256_trace(&iv, &w40);
    let cv_back = rewind_to_cv([a[9], a[10], a[11], a[12]], [e[9], e[10], e[11], e[12]], &w40[..9], 9);
    assert_eq!(cv_back, iv);

    let w64 = expand64(&m);
    let (a64, e64) = sha256_trace(&iv, &w64);
    assert_eq!(a64[67].wrapping_add(iv[0]), 0xba7816bf);
    assert_eq!(a64[66].wrapping_add(iv[1]), 0x8f01cfea);
    assert_eq!(e64[64].wrapping_add(iv[7]), 0xf20015ad);
}

#[test]
fn test_verify_pair_rejects_6_of_8_word_mismatch_repro() {
    // Concrete AGENT2 C1 repro: A[5] and E[5] match, but A[4] and E[4] (and earlier) differ!
    let cv: [u32; 8] = [
        0x00000001, 0x00000000, 0x00000000, 0x40080400,
        0x164a245a, 0x33f4dfd7, 0x5ad3db98, 0x5c921fb8,
    ];
    let mut m_l = [0u32; 16];
    let mut m_r = [0u32; 16];
    m_l[4] = 0xcde66970;
    m_r[4] = 0x2435c3d9;
    m_r[5] = 0xfa2b5ce3;

    // Strict verify_pair (FullState8) MUST REJECT this bogus partial match!
    let err = verify_pair(&cv, &m_l, &m_r, 4, 5).expect_err("verify_pair must reject 6/8-word mismatch!");
    assert!(err.contains("exit collision mismatch"), "unexpected error: {err}");

    // Explicitly opting into ExitAEOnly accepts it (proving the repro truly has A[5]==A'[5] and E[5]==E'[5]).
    let opts_ae = VerifyOptions {
        exit_mode: ExitMode::ExitAEOnly,
        entry_mode: EntryMode::SharedCv,
        exp_hi: 15,
        check_davies_meyer: false,
    };
    assert!(verify_pair_ext(&cv, &cv, &m_l, &m_r, 4, 5, &opts_ae).is_ok());
}

#[test]
fn test_verify_pair_r42_expand42_and_bounds_and_hi_lt_15_trivial() {
    let cv: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
        0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    ];
    let m_l = [1u32; 16];
    let mut m_r = [1u32; 16];
    m_r[15] = 2; // differs ONLY at unused W[15] when hi = 14!

    // M2 regression: hi < 15 trivial pair where W[0..=14] are identical MUST be rejected!
    let err = verify_pair(&cv, &m_l, &m_r, 4, 14).expect_err("hi < 15 trivial pair must fail");
    assert!(err.contains("trivial pair"));

    // Bounds checks: lo < 4, hi < lo, hi >= 64 must return Err (never panic!).
    assert!(verify_pair(&cv, &m_l, &m_r, 3, 16).is_err());
    assert!(verify_pair(&cv, &m_l, &m_r, 10, 9).is_err());
    assert!(verify_pair(&cv, &m_l, &m_r, 10, 64).is_err());

    // R=42 (hi = 41) OpenTail + PairCv: must NOT panic at expand40!
    let mut m_r42 = m_l;
    m_r42[11] ^= 0x8000_0000;
    let opts42 = VerifyOptions {
        exit_mode: ExitMode::OpenTail,
        entry_mode: EntryMode::PairCv,
        exp_hi: 41,
        check_davies_meyer: false,
    };
    let cv_r = [0x1111_1111u32; 8];
    let vp = verify_pair_ext(&cv, &cv_r, &m_l, &m_r42, 16, 41, &opts42)
        .expect("R=42 open-tail unequal-CV verification should succeed without panic");
    assert_eq!(vp.wl.len(), 42);
    assert_eq!(vp.wl[41], expand_rounds(&m_l, 42)[41]);
    assert_eq!(vp.hwa.len(), 41 - 16 + 1);
}

#[test]
fn test_encoder_rejects_r_lt_lo_minus_4_and_invalid_gc_chars() {
    // C3 regression: r = 4 < lo - 4 = 5 must return Err cleanly (NEVER emit empty clause [0]!).
    let w_masks = vec![[MASK_EQ; 32]; 17];
    let spec = CompactSpec::new(
        9,
        16,
        16,
        w_masks,
        vec![(4, parse_gc_word("00000000000000000000000000000000"))],
        vec![],
    );
    let err = CompactModel::try_build(&spec)
        .err()
        .expect("r < lo - 4 must be rejected cleanly");
    assert!(err.contains("outside active window"), "unexpected err: {err}");

    // M4 regression: invalid GC chars must be rejected, NEVER silently widened to MASK_ALL!
    for bad in ['#', 'a', 'f', 'U', 'N', 'X', ' ', '2', '9', '.'] {
        assert!(try_parse_gc_char(bad).is_err(), "char '{bad}' must be rejected");
    }
    assert!(try_parse_gc_word("--------------------------------").is_ok());
    assert!(try_parse_gc_word("-------------------------------#").is_err());
    assert!(try_parse_gc_word("short").is_err());
}

#[test]
fn test_encoder_assume_bit_mask_all_16_masks_exact() {
    // H1 regression: verify ALL 16 4-bit masks (0..=15), specifically including 0, 7, 11, 13, 14!
    let mut s = Solver::new(42);
    let l = 1;
    let r = 2;
    let d = 3;
    // Encode d = l ^ r
    s.add_clause(&[-l, -r, -d]);
    s.add_clause(&[l, r, -d]);
    s.add_clause(&[l, -r, d]);
    s.add_clause(&[-l, r, d]);
    s.freeze(l);
    s.freeze(r);
    s.freeze(d);

    for mask in 0u8..=15 {
        for pair in 0u8..4 {
            let lb = (pair >> 1) & 1;
            let rb = pair & 1;
            s.clear_assumptions();
            let mut lits = Vec::new();
            let ok = CompactModel::assume_bit_mask(&mut s, l, r, d, mask, &mut lits, 0, 0);
            if mask == 0 {
                assert!(!ok, "mask=0 must return false!");
                continue;
            }
            assert!(ok, "mask={mask} should succeed on non-common bit");
            s.assume(if lb != 0 { l } else { -l });
            s.assume(if rb != 0 { r } else { -r });
            let status = s.solve_status(-1, None);
            let expected_sat = (mask & (1u8 << pair)) != 0;
            assert_eq!(
                status == SolveStatus::Sat,
                expected_sat,
                "assume_bit_mask mismatch for mask={mask} pair={pair:#04b}"
            );
        }
    }
}

#[test]
fn test_encoder_dynamic_dw11_hit_record_and_multiple_w16_classes() {
    // Test dynamic per-W[16] dW[11] support across TWO distinct W[16] values producing distinct dW[11]!
    // Keep W[2]=W'[2], W[3]=W'[3] (MASK_EQ) so W[18] = W[2]+s0(W[3])+W[11]+s1(W[16]) couples dW[11]
    // purely to W[16]. Leave W[9] free so W[16] = W[0]+s0(W[1])+W[9]+s1(W[14]) can realize dW[16]=0x05fe0000!
    let mut w_masks = vec![[MASK_EQ; 32]; 19];
    w_masks[9] = [MASK_ALL; 32];
    w_masks[11] = [MASK_ALL; 32];
    w_masks[16] = [MASK_ALL; 32];
    w_masks[18] = [MASK_EQ; 32];
    w_masks[18][31] = MASK_X;
    let mut spec = CompactSpec::new(9, 10, 18, w_masks, vec![], vec![]);
    spec.exit_mode = ExitMode::OpenTail;
    spec.dynamic_dw11 = true;
    spec.mod_diff_eqs.push(ModDiffEq {
        word: 16,
        delta: 0x05fe_0000,
    });

    let cm = CompactModel::try_build(&spec).expect("dynamic_dw11 CompactModel build failed");
    let mut s = Solver::new(42);
    cm.load_into(&mut s);

    // Pin two distinct concrete W_L[16] values with different ds1(W_L[16], 0x05fe0000)
    // and verify HitRecord recomputes each distinct dynamic dw11 faithfully!
    let w16_samples = [0x020a_1555u32, 0x040a_1555u32];
    let mut observed_dw11 = Vec::new();
    for &w16_l in &w16_samples {
        s.clear_assumptions();
        for b in 0..32 {
            s.assume(if ((w16_l >> b) & 1) != 0 { cm.w_l[16][b] } else { -cm.w_l[16][b] });
        }
        assert_eq!(s.solve_status(100_000, Some(Duration::from_secs(5))), SolveStatus::Sat);
        let hit = cm.extract_hit(&mut s).expect("dynamic_dw11 extract_hit failed");
        let expected_dw11 = 0x8000_0000u32
            .wrapping_sub(s1(w16_l.wrapping_add(0x05fe_0000)).wrapping_sub(s1(w16_l)));
        assert_eq!(hit.dw18, 0x8000_0000);
        assert_eq!(hit.dw11, expected_dw11);
        assert_eq!(check_dynamic_dw11(&hit.m_l, &hit.m_r, 0x8000_0000).unwrap(), expected_dw11);
        observed_dw11.push(hit.dw11);
    }
    assert_ne!(
        observed_dw11[0], observed_dw11[1],
        "expected distinct dynamic dW[11] values across distinct W[16] classes"
    );
}

#[test]
fn test_r42_05fe_f14_pop2_xor_parities_in_encoder() {
    // Verified R42_05FE F_14a witness W14 = 0x78ce0004 satisfies ds0(W14, 0x0137be70) == 0x00406000!
    let witness_w14: u32 = 0x78ce_0004;
    let ds0_val = s0(witness_w14.wrapping_add(R42_05FE_DW14)).wrapping_sub(s0(witness_w14));
    assert_eq!(ds0_val, 0x0040_6000);
    assert_eq!(witness_w14 & R42_05FE_F14_FIXED_MASK, R42_05FE_F14_FIXED_VAL);

    let eqs_a = r42_05fe_f14_parity_eqs(F14ParityMode::BranchA);
    assert_eq!(eqs_a.len(), 9);
    assert!(eqs_a.iter().all(|e| e.mask.count_ones() == 2));

    let mut w_masks = vec![[MASK_EQ; 32]; 16];
    w_masks[14] = [MASK_ALL; 32];
    let mut spec = CompactSpec::new(4, 15, 15, w_masks, vec![], vec![]);
    spec.exit_mode = ExitMode::OpenTail;
    spec.parity_eqs = eqs_a;

    let cm = CompactModel::try_build(&spec).expect("F_14 parity build failed");
    let mut s = Solver::new(42);
    cm.load_into(&mut s);

    // Witness W14 must be SAT!
    for b in 0..32 {
        s.assume(if ((witness_w14 >> b) & 1) != 0 { cm.w_l[14][b] } else { -cm.w_l[14][b] });
    }
    assert_eq!(s.solve_status(10_000, None), SolveStatus::Sat);

    // Flipping bit 0 of W14 violates pop-2 parity 0x10000001 == 1 -> MUST be UNSAT!
    let bad_w14 = witness_w14 ^ 1;
    for b in 0..32 {
        s.assume(if ((bad_w14 >> b) & 1) != 0 { cm.w_l[14][b] } else { -cm.w_l[14][b] });
    }
    assert_eq!(s.solve_status(10_000, None), SolveStatus::Unsat);

    // UnionAB must accept BOTH BranchA witness and a BranchB element (flipping bits 18 and 21).
    let eqs_u = r42_05fe_f14_parity_eqs(F14ParityMode::UnionAB);
    assert_eq!(eqs_u.len(), 8);
    for eq in &eqs_u {
        assert_eq!(((witness_w14 & eq.mask).count_ones() as u8) & 1, eq.rhs);
    }
}

// =========================================================================
// 3. AGENT1: gc2bit StateMark dirty_q, ParityUF::unite dirty propagation,
//            prop_add allow_o_bwd, check_hw_caps tightening, --uf-k 1|2|3|4
// =========================================================================

#[test]
fn test_gc2bit_statemark_preserves_dirty_q_and_cur_depth() {
    // AGENT1 HIGH #1 repro: mark() while dirty_q is non-empty, then undo() MUST preserve dirty_q!
    let tab = Tables::build();
    let mut st = GcState::new(9, 10, 16);
    st.cur_depth = 3;
    // Narrow A[9][5] = BIT_00 without calling propagate() yet.
    assert!(st.narrow(w_a(9), 5, BIT_00));
    assert!(st.dirty_len() > 0);
    let mk = st.mark();

    // Mutate cur_depth & trigger speculative work + propagate() that drains dirty_q.
    st.cur_depth = 7;
    assert!(st.narrow(w_a(10), 5, BIT_10));
    let _ = st.propagate(&tab);
    assert_eq!(st.dirty_len(), 0);

    // Undo to mk: MUST restore dirty_q containing w_a(9) AND restore cur_depth == 3!
    st.undo(mk);
    assert_eq!(st.cur_depth, 3, "StateMark::undo failed to restore cur_depth");
    assert!(st.dirty_len() > 0, "StateMark::undo wiped pre-mark dirty_q!");
    assert_eq!(st.m[w_a(9)][5], BIT_00);
    assert_eq!(st.m[w_a(10)][5], MASK_ALL);
}

#[test]
fn test_gc2bit_prop_add_allow_o_bwd_narrowing() {
    // AGENT1 MEDIUM #4 repro: a[30]=MASK_X, b[30]=MASK_X, wo[31]=MASK_X, const_k=0
    // => backward sweep MUST narrow wo[30] from MASK_EQ (9) to BIT_00 (1)!
    let mut st = GcState::new(9, 10, 16);
    let mut ma = [BIT_00; 32];
    let mut mb = [BIT_00; 32];
    let mut mo = [MASK_ALL; 32];
    ma[30] = MASK_X;
    mb[30] = MASK_X;
    mo[31] = MASK_X;
    assert!(st.set_word_mask(w_a(9), &ma));
    assert!(st.set_word_mask(w_a(10), &mb));
    assert!(st.set_word_mask(w_e(9), &mo));

    assert!(st.prop_add(&[w_a(9), w_a(10)], 0, w_e(9)));
    assert_eq!(
        st.m[w_e(9)][30],
        BIT_00,
        "prop_add backward sweep failed to narrow wo[30] to BIT_00 (got {:#x})",
        st.m[w_e(9)][30]
    );
}

#[test]
fn test_gc2bit_parity_uf_unite_dirty_propagation_fixpoint() {
    // AGENT1 MEDIUM #3 repro: Maj unites A[9][2]==A[8][2] and A[9][13]==A[8][13] AFTER S0[10] ran;
    // dirty propagation MUST re-run S0[10] and deduce S0[10][0] == BIT_00!
    let tab = Tables::build();
    let mut st = GcState::new_with_uf(9, 10, 16, UfMode::Bits1);
    assert!(st.narrow(w_a(8), 22, BIT_00));
    assert!(st.narrow(w_s0(9), 0, BIT_00));
    assert!(st.narrow(w_a(8), 2, MASK_EQ));
    assert!(st.narrow(w_a(8), 13, MASK_EQ));

    assert!(st.narrow(w_a(9), 22, BIT_00));
    assert!(st.narrow(w_s0(10), 0, MASK_EQ));
    assert!(st.narrow(w_a(9), 2, MASK_EQ));
    assert!(st.narrow(w_a(9), 13, MASK_EQ));
    assert!(st.narrow(w_a(7), 2, BIT_10));
    assert!(st.narrow(w_maj(10), 2, MASK_EQ));
    assert!(st.narrow(w_a(7), 13, BIT_10));
    assert!(st.narrow(w_maj(10), 13, MASK_EQ));

    assert!(st.propagate(&tab));
    assert_eq!(
        st.m[w_s0(10)][0],
        BIT_00,
        "ParityUF::unite failed to dirty & re-propagate S0[10][0] to BIT_00!"
    );
}

#[test]
fn test_gc2bit_check_hw_caps_tightens_open_bits() {
    let tab = Tables::build();
    let mut st = GcState::new(9, 10, 16);
    st.max_word_hw_a = 1;
    // Force 1 active bit in A[9] -> all other 31 open bits of A[9] MUST be tightened to MASK_EQ!
    assert!(st.narrow(w_a(9), 7, BIT_10));
    assert!(st.propagate(&tab));
    for b in 0..32 {
        if b == 7 {
            assert_eq!(st.m[w_a(9)][b], BIT_10);
        } else {
            assert_eq!(
                st.m[w_a(9)][b] & MASK_X,
                0,
                "check_hw_caps did not tighten A[9][{b}] to MASK_EQ"
            );
        }
    }
}

#[test]
fn test_gc2bit_maj_and_ch_deductions() {
    let tab = Tables::build();
    let mut st = GcState::new(9, 10, 16);
    // Maj deduction
    assert!(st.narrow(w_a(8), 5, MASK_EQ));
    assert!(st.narrow(w_a(7), 5, MASK_EQ));
    assert!(st.narrow(w_a(6), 5, BIT_10));
    assert!(st.narrow(w_maj(9), 5, MASK_EQ));
    assert!(st.propagate(&tab));
    assert_eq!(st.uf.rel(node_id(w_a(8), 5), node_id(w_a(7), 5)), Some(0));
    assert!(st.narrow(w_a(8), 5, BIT_11));
    assert!(st.propagate(&tab));
    assert_eq!(st.m[w_a(7)][5], BIT_11);

    // Ch deduction (previously missing in v0.1!)
    assert!(st.narrow(w_e(8), 11, BIT_01));
    assert!(st.narrow(w_e(7), 11, MASK_EQ));
    assert!(st.narrow(w_e(6), 11, MASK_EQ));
    assert!(st.narrow(w_ch(9), 11, MASK_X));
    assert!(st.propagate(&tab));
    assert_eq!(st.uf.rel(node_id(w_e(7), 11), node_id(w_e(6), 11)), Some(1));
    assert!(st.narrow(w_e(7), 11, BIT_00));
    assert!(st.propagate(&tab));
    assert_eq!(st.m[w_e(6)][11], BIT_11);
}

#[test]
fn test_parameterized_uf_k_1_2_3_4_and_affine_group() {
    // 1. Standalone ParityUF + ParityUfK<K> for K = 1, 2, 3, 4
    let mut uf_compat = ParityUF::new(16);
    let mc = uf_compat.mark();
    assert!(uf_compat.unite(0, 1, 0));
    assert!(uf_compat.unite(1, 2, 1));
    assert_eq!(uf_compat.rel(0, 2), Some(1));
    assert!(!uf_compat.unite(0, 2, 0));
    uf_compat.undo_to(mc);
    assert_eq!(uf_compat.rel(0, 2), None);

    let mut uf1 = ParityUfK::<1>::new(16);
    let m1 = uf1.mark();
    assert!(uf1.unite(0, 1, 1));
    assert!(uf1.bind_val(0, 1));
    assert_eq!(uf1.known_val(1), Some(0));
    assert!(!uf1.bind_val(1, 1));
    uf1.undo_to(m1);
    assert_eq!(uf1.rel(0, 1), None);

    let mut uf2 = ParityUfK::<2>::new(16);
    assert!(uf2.unite(0, 1, 0b10));
    assert!(uf2.unite(1, 2, 0b11));
    assert_eq!(uf2.rel(0, 2), Some(0b01));
    assert!(!uf2.unite(0, 2, 0b10));

    let mut uf3 = ParityUfK::<3>::new(16);
    assert!(uf3.unite(0, 1, 0b101));
    assert!(uf3.unite(1, 2, 0b011));
    assert_eq!(uf3.rel(0, 2), Some(0b110));
    assert!(uf3.bind_val(0, 0b100));
    assert_eq!(uf3.known_val(2), Some(0b010));

    let mut uf4 = ParityUfK::<4>::new(16);
    let m4 = uf4.mark();
    assert!(uf4.unite(0, 1, 0b1010));
    assert!(uf4.unite(1, 2, 0b0110));
    assert_eq!(uf4.rel(0, 2), Some(0b1100));
    assert!(uf4.bind_val(2, 0b1111));
    assert_eq!(uf4.known_val(0), Some(0b0011));
    uf4.undo_to(m4);
    assert_eq!(uf4.known_val(0), None);
    assert_eq!(UfMaskK::<4>::all().0, 0xFFFF);

    // 2. AffineElem<4> AGL(4, 2) invert & mask roundtrip (no LUT blowup)
    let shear = AffineElem::<4> {
        rows: [0b0001, 0b0011, 0b0110, 0b1100],
        bias: 0b1010,
    };
    let inv = shear.invert().expect("shear matrix must be invertible");
    let id = inv.compose(shear);
    for x in 0..16u8 {
        assert_eq!(id.apply(x), x);
    }
    let m: u16 = 0b1010_0101_1100_0011;
    assert_eq!(inv.apply_mask(shear.apply_mask(m)), m);

    // 3. Published 20-step SFS collision accepted across ALL --uf-k 1|2|3|4 (zero false pruning!)
    let cv: [u32; 8] = [
        0x21935633, 0xeb7bfac1, 0x88395f21, 0x17161ab3,
        0x595d1f7d, 0x909ea0d3, 0x6e8d8032, 0xc9868e3c,
    ];
    let m_l: [u32; 16] = [
        0x5e0e2701, 0x000004b1, 0x1e06a808, 0x10660046,
        0x00102179, 0xdc4f3300, 0x6a074623, 0xf66f3fe2,
        0x509f96d1, 0x7078b87f, 0xc1567da0, 0xbe6b87f4,
        0x22968bd2, 0x099a9590, 0xa3fd046d, 0x7689a924,
    ];
    let m_r: [u32; 16] = [
        0x5e0e2701, 0x000004b1, 0x1e06a808, 0x10660046,
        0x00102179, 0xe1cf3300, 0xe89b261f, 0xf66f3fe2,
        0x961f96d1, 0x7078b87f, 0xc1567da0, 0xbe6b87f4,
        0x22968bd2, 0x041a9590, 0xa3fd046d, 0x7689a924,
    ];
    let (hwa, hwe, wl, wr) = verify_pair(&cv, &m_l, &m_r, 5, 19).unwrap();
    assert_eq!(*hwa.last().unwrap(), 0);
    assert_eq!(*hwe.last().unwrap(), 0);

    let tab = Tables::build();
    let (al, el) = sha256_trace(&cv, &wl[..20]);
    let (ar, er) = sha256_trace(&cv, &wr[..20]);
    for mode in [UfMode::Bits1, UfMode::Bits2, UfMode::Bits3, UfMode::Bits4] {
        let mut st = GcState::new_with_uf(5, 19, 19, mode);
        for r in 1..=19 {
            assert!(st.set_word_mask(w_a(r), &parse_gc_word(&gc_row(al[r + 4], ar[r + 4]))));
            assert!(st.set_word_mask(w_e(r), &parse_gc_word(&gc_row(el[r + 4], er[r + 4]))));
        }
        for r in 0..20 {
            assert!(st.set_word_mask(w_w(r), &parse_gc_word(&gc_row(wl[r], wr[r]))));
        }
        assert!(
            st.propagate(&tab),
            "gc2bit uf_mode={mode:?} falsely pruned published 20-step SFS collision!"
        );
    }
}

#[test]
#[should_panic(expected = "invalid GcState bounds")]
fn test_gc2bit_panics_on_lo_lt_4() {
    let _ = GcState::new(3, 10, 16);
}

#[test]
#[should_panic(expected = "prop_add supports 2..=4 operands")]
fn test_gc2bit_prop_add_panics_on_n_eq_5() {
    let mut st = GcState::new(9, 10, 16);
    let _ = st.prop_add(&[w_a(5), w_a(6), w_a(7), w_a(8), w_a(9)], 1, w_e(9));
}

// =========================================================================
// 4. AGENT3: hybrid_cnf append-exp regressions (MASK_ALL default, R=40..45,
//            nin=4..=7, stale old_vars collision, unterminated clause,
//            chaining 16->17->18, whitespace-safe c order)
// =========================================================================

#[test]
fn test_hybrid_cnf_adder_templates_nin_4_to_7_and_cache() {
    for nin in 4..=7 {
        let tpl = get_adder_column_clauses(nin);
        let tpl2 = build_adder_column_clauses(nin);
        assert_eq!(tpl.len(), tpl2.len());
        assert!(!tpl.is_empty());
    }
}

#[test]
fn test_hybrid_cnf_chaining_16_17_18_and_whitespace_c_order() {
    let p_in = tmp_path("chain16.cnf");
    let p_17 = tmp_path("chain17.cnf");
    let p_18 = tmp_path("chain18.cnf");
    // Use tricky tab/double-space whitespace in `c order\t16` (AGENT3 HIGH-2)!
    fs::write(&p_in, make_clean_rs16_cnf("  c\torder\t16  # rs", "")).unwrap();

    let free_masks = vec![[MASK_ALL; 32]; 45];
    let st17 = append_exp_cnf(p_in.to_str().unwrap(), p_17.to_str().unwrap(), 17, &free_masks)
        .expect("16->17 failed");
    assert_eq!(st17.state_steps, 16);
    assert_eq!(st17.w_start, 16);
    assert_eq!(st17.target_order, 17);

    let st18 = append_exp_cnf(p_17.to_str().unwrap(), p_18.to_str().unwrap(), 18, &free_masks)
        .expect("17->18 chaining failed");
    assert_eq!(st18.state_steps, 16, "chaining must preserve original state_steps=16!");
    assert_eq!(st18.w_start, 17);
    assert_eq!(st18.target_order, 18);

    let txt18 = fs::read_to_string(&p_18).unwrap();
    let order_lines: Vec<&str> = txt18.lines().filter(|l| l.starts_with("c order ")).collect();
    let ss_lines: Vec<&str> = txt18.lines().filter(|l| l.starts_with("c state_steps ")).collect();
    assert_eq!(order_lines, vec!["c order 18"]);
    assert_eq!(ss_lines, vec!["c state_steps 16"]);

    let _ = fs::remove_file(&p_in);
    let _ = fs::remove_file(&p_17);
    let _ = fs::remove_file(&p_18);
}

#[test]
fn test_hybrid_cnf_catches_old_vars_collision_and_zero_base_and_unterminated() {
    let free_masks = vec![[MASK_ALL; 32]; 45];

    // 1. Stale old_vars (header says 1536, clause body uses var 1541) -> MUST allocate above 1541 (0 collision!)
    let p_stale = tmp_path("stale_vars.cnf");
    let p_stale_out = tmp_path("stale_vars_out.cnf");
    fs::write(&p_stale, make_clean_rs16_cnf("c order 16", "1541 -1541 0\n")).unwrap();
    let st = append_exp_cnf(p_stale.to_str().unwrap(), p_stale_out.to_str().unwrap(), 17, &free_masks)
        .expect("stale old_vars should safely bump base var above max_body_var");
    assert_eq!(st.old_vars, 1541);
    assert_eq!(st.old_clauses, 2); // true scanned clause count (header lied and said 1!)
    let out_txt = fs::read_to_string(&p_stale_out).unwrap();
    assert!(out_txt.contains("c W_16_f 1542\n"), "W_16_f must start at 1542 to avoid colliding with 1541!");
    let _ = fs::remove_file(&p_stale);
    let _ = fs::remove_file(&p_stale_out);

    // 2. W_0_f base == 0 -> MUST be rejected (no literal 0 corruption!)
    let p_zero = tmp_path("zero_base.cnf");
    let p_zero_out = tmp_path("zero_base_out.cnf");
    let bad_zero = make_clean_rs16_cnf("c order 16", "").replace("c W_0_f 1\n", "c W_0_f 0\n");
    fs::write(&p_zero, bad_zero).unwrap();
    let err = append_exp_cnf(p_zero.to_str().unwrap(), p_zero_out.to_str().unwrap(), 17, &free_masks)
        .unwrap_err();
    assert!(err.contains("must be >= 1"), "unexpected err: {err}");
    let _ = fs::remove_file(&p_zero);

    // 3. W_0_f out-of-range overlapping end (c W_0_f 1536 in 1536-var CNF) -> MUST be rejected!
    let p_oob = tmp_path("oob_block.cnf");
    let p_oob_out = tmp_path("oob_block_out.cnf");
    let bad_oob = make_clean_rs16_cnf("c order 16", "").replace("c W_0_f 1\n", "c W_0_f 1536\n");
    fs::write(&p_oob, bad_oob).unwrap();
    let err = append_exp_cnf(p_oob.to_str().unwrap(), p_oob_out.to_str().unwrap(), 17, &free_masks)
        .unwrap_err();
    assert!(err.contains("exceeds input CNF var bound"), "unexpected err: {err}");
    let _ = fs::remove_file(&p_oob);

    // 4. Unterminated final clause -> MUST be rejected!
    let p_unterm = tmp_path("unterm.cnf");
    let p_unterm_out = tmp_path("unterm_out.cnf");
    fs::write(&p_unterm, make_clean_rs16_cnf("c order 16", "1 2\n")).unwrap();
    let err = append_exp_cnf(p_unterm.to_str().unwrap(), p_unterm_out.to_str().unwrap(), 17, &free_masks)
        .unwrap_err();
    assert!(err.contains("unterminated final clause"), "unexpected err: {err}");
    let _ = fs::remove_file(&p_unterm);
}

// =========================================================================
// 5. AGENT4: CLI tests — append-exp default MASK_ALL, verify-json, presets,
//            safe CLI error handling (NaN / <=0 / unknown mode / missing arg)
// =========================================================================

fn bin_path() -> &'static str {
    env!("CARGO_BIN_EXE_shamagic-rs")
}

#[test]
fn test_cli_append_exp_without_spec_leaves_dw_free_and_supports_r45() {
    let p_in = tmp_path("cli_in16.cnf");
    let p_out = tmp_path("cli_out45.cnf");
    fs::write(&p_in, make_clean_rs16_cnf("c order 16", "")).unwrap();

    // Run `--mode append-exp` WITHOUT `--spec` up to `--order 45`!
    let out = Command::new(bin_path())
        .args([
            "--mode", "append-exp",
            "--in-cnf", p_in.to_str().unwrap(),
            "--out-cnf", p_out.to_str().unwrap(),
            "--order", "45",
        ])
        .output()
        .expect("failed to launch shamagic-rs");
    assert!(
        out.status.success(),
        "append-exp failed: stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    let txt = fs::read_to_string(&p_out).unwrap();
    // DW_16_g starts at 1537 + 64 = 1601; MUST NOT emit `-1601 0` unit forcing dW[16]==0!
    assert!(txt.contains("c DW_16_g 1601\n"));
    assert!(
        !txt.contains("\n-1601 0\n"),
        "append-exp without --spec silently forced DW_16_g=0 (CRITICAL-1 regression)!"
    );
    assert!(txt.contains("c order 45\n"));
    assert!(txt.contains("c state_steps 16\n"));
    assert!(txt.contains("c W_44_f "));

    let _ = fs::remove_file(&p_in);
    let _ = fs::remove_file(&p_out);
}

#[test]
fn test_cli_verify_json_valid_and_rejects_bogus_6_of_8() {
    // 1. Valid published 20-step SFS collision JSON -> exit 0 + VALID
    let p_good = tmp_path("good_sfs20.json");
    let good_json = r#"{
  "engine": "shamagic-rs",
  "lo": 5,
  "hi": 19,
  "exp_hi": 19,
  "lanes": {
    "L": {
      "cv": ["21935633", "eb7bfac1", "88395f21", "17161ab3", "595d1f7d", "909ea0d3", "6e8d8032", "c9868e3c"],
      "W": ["5e0e2701", "000004b1", "1e06a808", "10660046", "00102179", "dc4f3300", "6a074623", "f66f3fe2",
            "509f96d1", "7078b87f", "c1567da0", "be6b87f4", "22968bd2", "099a9590", "a3fd046d", "7689a924"]
    },
    "R": {
      "cv": ["21935633", "eb7bfac1", "88395f21", "17161ab3", "595d1f7d", "909ea0d3", "6e8d8032", "c9868e3c"],
      "W": ["5e0e2701", "000004b1", "1e06a808", "10660046", "00102179", "e1cf3300", "e89b261f", "f66f3fe2",
            "961f96d1", "7078b87f", "c1567da0", "be6b87f4", "22968bd2", "041a9590", "a3fd046d", "7689a924"]
    }
  }
}"#;
    fs::write(&p_good, good_json).unwrap();
    let out = Command::new(bin_path())
        .args(["--mode", "verify-json", "--in-json", p_good.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(out.status.success(), "valid sfs20 JSON rejected: {}", String::from_utf8_lossy(&out.stdout));
    assert!(String::from_utf8_lossy(&out.stdout).contains("\"verdict\":\"VALID\""));
    let _ = fs::remove_file(&p_good);

    // 2. Bogus 6/8-word mismatch JSON -> exit 1 + INVALID
    let p_bad = tmp_path("bad_6of8.json");
    let bad_json = r#"{
  "lo": 4,
  "hi": 5,
  "lanes": {
    "L": {
      "cv": ["00000001", "00000000", "00000000", "40080400", "164a245a", "33f4dfd7", "5ad3db98", "5c921fb8"],
      "W": ["00000000", "00000000", "00000000", "00000000", "cde66970", "00000000", "00000000", "00000000",
            "00000000", "00000000", "00000000", "00000000", "00000000", "00000000", "00000000", "00000000"]
    },
    "R": {
      "cv": ["00000001", "00000000", "00000000", "40080400", "164a245a", "33f4dfd7", "5ad3db98", "5c921fb8"],
      "W": ["00000000", "00000000", "00000000", "00000000", "2435c3d9", "fa2b5ce3", "00000000", "00000000",
            "00000000", "00000000", "00000000", "00000000", "00000000", "00000000", "00000000", "00000000"]
    }
  }
}"#;
    fs::write(&p_bad, bad_json).unwrap();
    let out2 = Command::new(bin_path())
        .args(["--mode", "verify-json", "--in-json", p_bad.to_str().unwrap()])
        .output()
        .unwrap();
    assert_eq!(out2.status.code(), Some(1), "bogus 6/8 JSON must exit 1!");
    assert!(String::from_utf8_lossy(&out2.stdout).contains("\"verdict\":\"INVALID\""));
    let _ = fs::remove_file(&p_bad);
}

#[test]
fn test_cli_safe_arg_validation_and_presets_and_uf_k() {
    // Reject bad --time, unknown --mode, missing value, unknown --preset, bad --uf-k with exit 2 (zero panics!).
    let bad_cases: &[&[&str]] = &[
        &["--mode", "selftest", "--time", "NaN"],
        &["--mode", "selftest", "--time", "-5"],
        &["--mode", "selftest", "--time", "0"],
        &["--mode", "bogus_mode"],
        &["--mode", "selftest", "--spec"],
        &["--mode", "selftest", "--preset", "no_such_preset"],
        &["--mode", "selftest", "--uf-k", "5"],
        &["--mode", "selftest", "--threads", "0"],
    ];
    for args in bad_cases {
        let out = Command::new(bin_path()).args(*args).output().unwrap();
        assert_eq!(
            out.status.code(),
            Some(2),
            "expected exit 2 for {args:?}, got {:?} stderr={}",
            out.status.code(),
            String::from_utf8_lossy(&out.stderr)
        );
    }

    // Valid presets + --uf-k 1|2|3|4 accepted cleanly with --mode selftest!
    for preset in ["r42-05fe-dyn11", "r42-fuse30", "r42-p7-free8"] {
        for k in ["1", "2", "3", "4"] {
            let out = Command::new(bin_path())
                .args(["--mode", "selftest", "--preset", preset, "--uf-k", k])
                .output()
                .unwrap();
            assert!(
                out.status.success(),
                "selftest failed for preset={preset} uf-k={k}: {}",
                String::from_utf8_lossy(&out.stderr)
            );
        }
    }
}

fn gc_row_concrete(l: u32, r: u32) -> String {
    let mut s = String::with_capacity(32);
    for b in (0..32).rev() {
        let lb = (l >> b) & 1;
        let rb = (r >> b) & 1;
        s.push(match (lb, rb) {
            (0, 0) => '0',
            (0, 1) => 'n',
            (1, 0) => 'u',
            (1, 1) => '1',
            _ => unreachable!(),
        });
    }
    s
}

#[test]
fn test_cli_gc_sat_without_out_hit_does_not_print_unknown() {
    // End-to-end GC search on a published SFS-20 spec (concrete W[0..16] + entry A[1..4], E[1..4],
    // differential A/E signs with a few open '?' bits so DFS branches & calls CaDiCaL) WITHOUT --out-hit:
    // MUST print RESULT SAT and MUST NOT print RESULT UNKNOWN (AGENT4 C4 regression)!
    let cv: [u32; 8] = [
        0x21935633, 0xeb7bfac1, 0x88395f21, 0x17161ab3,
        0x595d1f7d, 0x909ea0d3, 0x6e8d8032, 0xc9868e3c,
    ];
    let m_l: [u32; 16] = [
        0x5e0e2701, 0x000004b1, 0x1e06a808, 0x10660046,
        0x00102179, 0xdc4f3300, 0x6a074623, 0xf66f3fe2,
        0x509f96d1, 0x7078b87f, 0xc1567da0, 0xbe6b87f4,
        0x22968bd2, 0x099a9590, 0xa3fd046d, 0x7689a924,
    ];
    let m_r: [u32; 16] = [
        0x5e0e2701, 0x000004b1, 0x1e06a808, 0x10660046,
        0x00102179, 0xe1cf3300, 0xe89b261f, 0xf66f3fe2,
        0x961f96d1, 0x7078b87f, 0xc1567da0, 0xbe6b87f4,
        0x22968bd2, 0x041a9590, 0xa3fd046d, 0x7689a924,
    ];
    let wl = expand_rounds(&m_l, 20);
    let wr = expand_rounds(&m_r, 20);
    let (al, el) = sha256_trace(&cv, &wl);
    let (ar, er) = sha256_trace(&cv, &wr);

    let mut spec_txt = String::from("LO 5\nHI 19\nEXP 16 19\n");
    for r in 0..20 {
        spec_txt.push_str(&format!("W {r} {}\n", gc_row_concrete(wl[r], wr[r])));
    }
    for r in 1..5 {
        spec_txt.push_str(&format!("A {r} {}\n", gc_row_concrete(al[r + 4], ar[r + 4])));
        spec_txt.push_str(&format!("E {r} {}\n", gc_row_concrete(el[r + 4], er[r + 4])));
    }
    for r in 5..=19 {
        let mut a_row = gc_row(al[r + 4], ar[r + 4]);
        if r == 7 {
            // Leave 2 bits open so GC DFS actively branches before hitting leaf oracle.
            a_row.replace_range(0..2, "??");
        }
        spec_txt.push_str(&format!("A {r} {a_row}\n"));
        spec_txt.push_str(&format!("E {r} {}\n", gc_row(el[r + 4], er[r + 4])));
    }
    let p_spec = tmp_path("sfs20_exact.spec");
    fs::write(&p_spec, &spec_txt).unwrap();

    let out = Command::new(bin_path())
        .args([
            "--mode", "gc",
            "--spec", p_spec.to_str().unwrap(),
            "--threads", "2",
            "--time", "10",
            "--seed", "42",
            "--max-word-hw-a", "32",
            "--max-hw-a", "999",
            "--max-word-hw-e", "32",
            "--uf-k", "2",
        ])
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "gc failed: stdout={stdout} stderr={stderr}");
    assert!(stdout.contains("RESULT SAT"), "expected RESULT SAT, got: {stdout}");
    assert!(
        !stdout.contains("RESULT UNKNOWN"),
        "C4 regression: RESULT UNKNOWN printed after RESULT SAT!\n{stdout}"
    );
    assert!(
        stdout.contains("WITNESS_JSON"),
        "expected stdout WITNESS_JSON fallback when --out-hit omitted!"
    );

    let _ = fs::remove_file(&p_spec);
}

#[test]
fn test_cli_lns_atomic_hit_json_roundtrip_verify_json_and_root_unsat() {
    // 1. Run --mode lns on pinned SFS-20 spec with --out-hit -> verify atomic JSON file passes --mode verify-json!
    let cv: [u32; 8] = [
        0x21935633, 0xeb7bfac1, 0x88395f21, 0x17161ab3,
        0x595d1f7d, 0x909ea0d3, 0x6e8d8032, 0xc9868e3c,
    ];
    let m_l: [u32; 16] = [
        0x5e0e2701, 0x000004b1, 0x1e06a808, 0x10660046,
        0x00102179, 0xdc4f3300, 0x6a074623, 0xf66f3fe2,
        0x509f96d1, 0x7078b87f, 0xc1567da0, 0xbe6b87f4,
        0x22968bd2, 0x099a9590, 0xa3fd046d, 0x7689a924,
    ];
    let m_r: [u32; 16] = [
        0x5e0e2701, 0x000004b1, 0x1e06a808, 0x10660046,
        0x00102179, 0xe1cf3300, 0xe89b261f, 0xf66f3fe2,
        0x961f96d1, 0x7078b87f, 0xc1567da0, 0xbe6b87f4,
        0x22968bd2, 0x041a9590, 0xa3fd046d, 0x7689a924,
    ];
    let wl = expand_rounds(&m_l, 20);
    let wr = expand_rounds(&m_r, 20);
    let (al, el) = sha256_trace(&cv, &wl);
    let (ar, er) = sha256_trace(&cv, &wr);

    let mut spec_txt = String::from("LO 5\nHI 19\nEXP 16 19\n");
    for r in 0..20 {
        spec_txt.push_str(&format!("W {r} {}\n", gc_row_concrete(wl[r], wr[r])));
    }
    for r in 1..5 {
        spec_txt.push_str(&format!("A {r} {}\n", gc_row_concrete(al[r + 4], ar[r + 4])));
        spec_txt.push_str(&format!("E {r} {}\n", gc_row_concrete(el[r + 4], er[r + 4])));
    }
    for r in 5..=19 {
        spec_txt.push_str(&format!("A {r} {}\n", gc_row(al[r + 4], ar[r + 4])));
        spec_txt.push_str(&format!("E {r} {}\n", gc_row(el[r + 4], er[r + 4])));
    }
    let p_spec = tmp_path("sfs20_lns.spec");
    let p_hit = tmp_path("sfs20_lns_hit.json");
    fs::write(&p_spec, &spec_txt).unwrap();

    let out = Command::new(bin_path())
        .args([
            "--mode", "lns",
            "--spec", p_spec.to_str().unwrap(),
            "--out-hit", p_hit.to_str().unwrap(),
            "--threads", "2",
            "--time", "10",
            "--seed", "69",
            "--max-word-hw-a", "32",
            "--max-hw-a", "999",
            "--max-word-hw-e", "32",
        ])
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success(), "lns failed: stdout={stdout} stderr={}", String::from_utf8_lossy(&out.stderr));
    assert!(stdout.contains("RESULT SAT"), "expected RESULT SAT from lns, got: {stdout}");
    assert!(!stdout.contains("RESULT UNKNOWN"), "C4 regression in lns: {stdout}");

    // Independently verify the atomically written hit JSON against both FIPS-180-4 AND the spec!
    let vout = Command::new(bin_path())
        .args([
            "--mode", "verify-json",
            "--in-json", p_hit.to_str().unwrap(),
            "--spec", p_spec.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        vout.status.success(),
        "verify-json failed on LNS hit: stdout={} stderr={}",
        String::from_utf8_lossy(&vout.stdout),
        String::from_utf8_lossy(&vout.stderr)
    );
    assert!(String::from_utf8_lossy(&vout.stdout).contains("\"verdict\":\"VALID\""));

    let _ = fs::remove_file(&p_spec);
    let _ = fs::remove_file(&p_hit);

    // 2. Root-UNSAT spec in --mode gc MUST exit cleanly with RESULT UNSAT (never panic!).
    let p_unsat = tmp_path("root_unsat.spec");
    fs::write(
        &p_unsat,
        "LO 9\nHI 16\nEXP 16 16\nA 9 uuuuuuuuuuuuuuuuuuuuuuuuuuuuuuuu\nACAP 9 0\n",
    )
    .unwrap();
    let uout = Command::new(bin_path())
        .args([
            "--mode", "gc",
            "--spec", p_unsat.to_str().unwrap(),
            "--threads", "1",
            "--time", "5",
        ])
        .output()
        .unwrap();
    let ustdout = String::from_utf8_lossy(&uout.stdout);
    assert!(uout.status.success(), "root-unsat gc panicked/failed: stderr={}", String::from_utf8_lossy(&uout.stderr));
    assert!(ustdout.contains("RESULT UNSAT"), "expected RESULT UNSAT, got: {ustdout}");
    let _ = fs::remove_file(&p_unsat);
}

#[test]
fn test_cli_append_exp40_alias_preserves_free_default() {
    let p_in = tmp_path("alias_in16.cnf");
    let p_out = tmp_path("alias_out40.cnf");
    fs::write(&p_in, make_clean_rs16_cnf("c order 16", "")).unwrap();
    let out = Command::new(bin_path())
        .args([
            "--mode", "append-exp40",
            "--in-cnf", p_in.to_str().unwrap(),
            "--out-cnf", p_out.to_str().unwrap(),
            "--order", "40",
        ])
        .output()
        .unwrap();
    assert!(out.status.success(), "append-exp40 alias failed: {}", String::from_utf8_lossy(&out.stderr));
    let txt = fs::read_to_string(&p_out).unwrap();
    assert!(!txt.contains("\n-1601 0\n"), "append-exp40 alias must default dW to free!");
    assert!(txt.contains("c order 40\n"));
    assert!(txt.contains("c state_steps 16\n"));
    let _ = fs::remove_file(&p_in);
    let _ = fs::remove_file(&p_out);
}

#[test]
fn test_encoder_open_tail_and_unequal_cv_and_entry_freezing() {
    // End-to-end PairCv + OpenTail + multi-solve entry-state pinning (tests H2 freezing + C4 modes!).
    let mut w_masks = vec![[MASK_EQ; 32]; 18];
    w_masks[10] = [MASK_ALL; 32];
    let mut spec = CompactSpec::new(10, 14, 17, w_masks, vec![], vec![]);
    spec.entry_mode = EntryMode::PairCv;
    spec.exit_mode = ExitMode::OpenTail;

    let cm = CompactModel::try_build(&spec).expect("PairCv+OpenTail build failed");
    let mut s = Solver::new(42);
    cm.load_into(&mut s);

    // Solve 1: pin entry A_L[9] != A_R[9] (unequal CV!) and verify extract_hit succeeds!
    for b in 0..32 {
        s.assume(if b == 0 { cm.a_l[9 + 4][b] } else { -cm.a_l[9 + 4][b] });
        s.assume(-cm.a_r[9 + 4][b]);
    }
    assert_eq!(s.solve_status(50_000, Some(Duration::from_secs(5))), SolveStatus::Sat);
    let hit1 = cm.extract_hit(&mut s).expect("PairCv+OpenTail hit1 verification failed");
    assert_ne!(hit1.cv_l, hit1.cv_r, "expected distinct cv_l != cv_r under PairCv");

    // Solve 2 on SAME incremental solver (tests entry vars stayed frozen across solves!):
    // flip bit 0 of entry A_L[9] to 0 and bit 1 to 1.
    for b in 0..32 {
        s.assume(if b == 1 { cm.a_l[9 + 4][b] } else { -cm.a_l[9 + 4][b] });
        s.assume(-cm.a_r[9 + 4][b]);
    }
    assert_eq!(s.solve_status(50_000, Some(Duration::from_secs(5))), SolveStatus::Sat);
    let hit2 = cm.extract_hit(&mut s).expect("PairCv+OpenTail hit2 verification failed");
    assert_ne!(hit2.cv_l, hit1.cv_l);
}

