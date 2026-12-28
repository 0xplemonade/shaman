//! Zero-overhead, ABI-safe C-FFI binding to CaDiCaL 3.x (ccadical.h).
//!
//! Safety guarantees over v0.1:
//!   - Exact `int64_t` signature for `ccadical_limit` (fixes cross-ABI UB & `-1` zero-extension).
//!   - Always writes `conflicts` limit before solve (`< 0` resets sticky limit to `-1` unlimited).
//!   - Buffers assumptions in Rust and flushes atomically inside `solve_status`, preventing
//!     leaked partial assumptions on early returns / contradictions.
//!   - Tracks `SolverState` (`Configuring`, `Ready`, `Sat`, `Unsat`, `Unknown`) and validates literals.
//!   - Zero-allocation static `b"conflicts\0"` key, `checked_add` deadline, RAII deadline reset,
//!     and shared `Arc<AtomicBool>` stop cancellation inside CaDiCaL's terminate callback.
//!   - Sanitizes seeds into CaDiCaL's valid `[0, 2_000_000_000]` range (fixes negative-seed clamp).

use std::collections::HashMap;
use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

#[repr(C)]
struct CCaDiCaL {
    _private: [u8; 0],
}

extern "C" {
    fn ccadical_signature() -> *const c_char;
    fn ccadical_init() -> *mut CCaDiCaL;
    fn ccadical_release(s: *mut CCaDiCaL);
    fn ccadical_add(s: *mut CCaDiCaL, lit: c_int);
    fn ccadical_assume(s: *mut CCaDiCaL, lit: c_int);
    fn ccadical_solve(s: *mut CCaDiCaL) -> c_int;
    fn ccadical_val(s: *mut CCaDiCaL, lit: c_int) -> c_int;
    fn ccadical_failed(s: *mut CCaDiCaL, lit: c_int) -> c_int;
    fn ccadical_limit(s: *mut CCaDiCaL, name: *const c_char, limit: i64);
    fn ccadical_set_option(s: *mut CCaDiCaL, name: *const c_char, val: c_int);
    fn ccadical_get_option(s: *mut CCaDiCaL, name: *const c_char) -> c_int;
    fn ccadical_set_terminate(
        s: *mut CCaDiCaL,
        state: *mut c_void,
        terminate: Option<extern "C" fn(*mut c_void) -> c_int>,
    );
    fn ccadical_freeze(s: *mut CCaDiCaL, lit: c_int);
    fn ccadical_declare_one_more_variable(s: *mut CCaDiCaL) -> c_int;
}

pub const UNKNOWN: i32 = 0;
pub const SAT: i32 = 10;
pub const UNSAT: i32 = 20;

const CONFLICTS_KEY: &[u8] = b"conflicts\0";
pub const CADICAL_MAX_SEED: i32 = 2_000_000_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SolveStatus {
    Sat,
    Unsat,
    Unknown,
}

impl SolveStatus {
    #[inline]
    pub const fn to_code(self) -> i32 {
        match self {
            SolveStatus::Sat => SAT,
            SolveStatus::Unsat => UNSAT,
            SolveStatus::Unknown => UNKNOWN,
        }
    }

    #[inline]
    pub const fn from_code(rc: i32) -> Self {
        match rc {
            SAT => SolveStatus::Sat,
            UNSAT => SolveStatus::Unsat,
            _ => SolveStatus::Unknown,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SolverState {
    Configuring,
    Ready,
    Sat,
    Unsat,
    Unknown,
}

/// Sanitize an arbitrary `i32` seed into CaDiCaL's valid `[0, 2_000_000_000]` range
/// without collapsing all negative seeds to `0`!
#[inline]
pub fn sanitize_seed(seed: i32) -> i32 {
    if (0..=CADICAL_MAX_SEED).contains(&seed) {
        seed
    } else {
        // SplitMix32-style mix on the raw u32 bits so negative and >2e9 seeds stay well-separated.
        let mut x = (seed as u32).wrapping_add(0x9e37_79b9);
        x = (x ^ (x >> 16)).wrapping_mul(0x85eb_ca6b);
        x = (x ^ (x >> 13)).wrapping_mul(0xc2b2_ae35);
        x ^= x >> 16;
        (x % (CADICAL_MAX_SEED as u32)) as i32
    }
}

/// Deterministically derive a CaDiCaL-valid seed in `[0, 2_000_000_000)` from `(base_seed, tid)`.
#[inline]
pub fn mix_seed(base_seed: u64, tid: usize) -> i32 {
    let mut z = base_seed
        .wrapping_add((tid as u64).wrapping_add(1).wrapping_mul(0x9e37_79b9_7f4a_7c15));
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^= z >> 31;
    (z % (CADICAL_MAX_SEED as u64)) as i32
}

struct TerminateState {
    deadline: Option<Instant>,
    stop: Option<Arc<AtomicBool>>,
}

extern "C" fn check_deadline(state: *mut c_void) -> c_int {
    let st = unsafe { &*(state as *const TerminateState) };
    if let Some(ref stop) = st.stop {
        if stop.load(Ordering::Relaxed) {
            return 1;
        }
    }
    match st.deadline {
        Some(t) if Instant::now() >= t => 1,
        _ => 0,
    }
}

struct DeadlineResetGuard<'a> {
    slot: &'a mut Option<Instant>,
}

impl<'a> Drop for DeadlineResetGuard<'a> {
    fn drop(&mut self) {
        *self.slot = None;
    }
}

pub struct Solver {
    ptr: *mut CCaDiCaL,
    term: Box<TerminateState>,
    state: SolverState,
    pending_assumptions: Vec<i32>,
    bin_sel_cache: HashMap<(i32, i32), i32>,
    applied_seed: i32,
}

// Sound under normal execution (no thread_local state in CaDiCaL; do not set CADICAL_API_TRACE
// when running multi-threaded solvers). Solver is intentionally !Sync.
unsafe impl Send for Solver {}

impl Solver {
    pub fn signature() -> &'static str {
        unsafe {
            let p = ccadical_signature();
            if p.is_null() {
                "cadical-unknown"
            } else {
                CStr::from_ptr(p).to_str().unwrap_or("cadical-nonutf8")
            }
        }
    }

    pub fn new(seed: i32) -> Self {
        Self::new_configured(seed, true, None)
    }

    pub fn with_stop(seed: i32, stop: Option<Arc<AtomicBool>>) -> Self {
        Self::new_configured(seed, true, stop)
    }

    pub fn new_configured(seed: i32, stabilize_only: bool, stop: Option<Arc<AtomicBool>>) -> Self {
        let ptr = unsafe { ccadical_init() };
        assert!(!ptr.is_null(), "ccadical_init returned null");
        let clean_seed = sanitize_seed(seed);
        let mut s = Self {
            ptr,
            term: Box::new(TerminateState {
                deadline: None,
                stop,
            }),
            state: SolverState::Configuring,
            pending_assumptions: Vec::with_capacity(512),
            bin_sel_cache: HashMap::new(),
            applied_seed: clean_seed,
        };
        s.set_option("quiet", 1).expect("failed to set quiet=1");
        s.set_option("seed", clean_seed)
            .expect("failed to set sanitized seed");
        if stabilize_only {
            s.set_option("stabilizeonly", 1)
                .expect("failed to set stabilizeonly=1");
        }
        let state_ptr = (&mut *s.term as *mut TerminateState) as *mut c_void;
        unsafe { ccadical_set_terminate(s.ptr, state_ptr, Some(check_deadline)) };
        s
    }

    #[inline]
    pub fn state(&self) -> SolverState {
        self.state
    }

    #[inline]
    pub fn applied_seed(&self) -> i32 {
        self.applied_seed
    }

    #[inline]
    pub fn set_stop(&mut self, stop: Option<Arc<AtomicBool>>) {
        self.term.stop = stop;
    }

    #[inline]
    pub fn pending_assumptions_len(&self) -> usize {
        self.pending_assumptions.len()
    }

    /// Discards all buffered assumptions that have not yet been flushed into `ccadical_solve`.
    #[inline]
    pub fn clear_assumptions(&mut self) {
        self.pending_assumptions.clear();
    }

    /// Sets a CaDiCaL option and verifies readback via `ccadical_get_option`.
    pub fn set_option(&mut self, name: &str, val: i32) -> Result<(), String> {
        let post_config_ok = matches!(name, "quiet" | "verbose" | "report");
        if self.state != SolverState::Configuring && !post_config_ok {
            return Err(format!(
                "cannot set option '{name}' after solver left Configuring state (state={:?})",
                self.state
            ));
        }
        let c = CString::new(name).map_err(|_| format!("option name contains NUL: {name:?}"))?;
        unsafe { ccadical_set_option(self.ptr, c.as_ptr(), val) };
        let got = unsafe { ccadical_get_option(self.ptr, c.as_ptr()) };
        if got != val {
            return Err(format!(
                "CaDiCaL rejected or clamped option {name}={val} (read back {got})"
            ));
        }
        Ok(())
    }

    pub fn get_option(&self, name: &str) -> Result<i32, String> {
        let c = CString::new(name).map_err(|_| format!("option name contains NUL: {name:?}"))?;
        Ok(unsafe { ccadical_get_option(self.ptr, c.as_ptr()) })
    }

    #[inline]
    pub fn new_var(&mut self) -> i32 {
        let v = unsafe { ccadical_declare_one_more_variable(self.ptr) };
        assert!(v > 0, "ccadical_declare_one_more_variable returned {v}");
        v
    }

    #[inline]
    pub fn add_clause(&mut self, lits: &[i32]) {
        for &l in lits {
            assert!(
                l != 0 && l != i32::MIN,
                "invalid literal {l} in add_clause (0 would split/empty clause)"
            );
        }
        unsafe {
            for &l in lits {
                ccadical_add(self.ptr, l);
            }
            ccadical_add(self.ptr, 0);
        }
        self.state = SolverState::Ready;
    }

    #[inline]
    pub fn freeze(&mut self, var: i32) {
        assert!(var != 0 && var != i32::MIN, "invalid literal {var} in freeze");
        unsafe { ccadical_freeze(self.ptr, var) };
    }

    /// Buffers an assumption literal in Rust; flushed into CaDiCaL atomically right before `solve`.
    #[inline]
    pub fn assume(&mut self, lit: i32) {
        assert!(lit != 0 && lit != i32::MIN, "invalid literal {lit} in assume");
        self.pending_assumptions.push(lit);
    }

    /// Assumes a temporary binary clause `(a | b)` using a cached selector variable `sel`
    /// with implication `(-sel | a | b)`. Returns `sel` (for `failed(sel)` core inspection).
    /// When `sel` is not assumed on a subsequent solve, it is unconstrained (pure literal).
    pub fn assume_binary_clause(&mut self, a: i32, b: i32) -> i32 {
        assert!(
            a != 0 && a != i32::MIN && b != 0 && b != i32::MIN,
            "invalid literals ({a}, {b}) in assume_binary_clause"
        );
        let key = if a <= b { (a, b) } else { (b, a) };
        let sel = if let Some(&existing) = self.bin_sel_cache.get(&key) {
            existing
        } else {
            let v = self.new_var();
            self.add_clause(&[-v, a, b]);
            self.freeze(v);
            self.bin_sel_cache.insert(key, v);
            v
        };
        self.assume(sel);
        sel
    }

    /// Sets CaDiCaL's conflict limit (exact 64-bit `int64_t` ABI). Values `< 0` clear the limit (`-1`).
    #[inline]
    pub fn limit_conflicts(&mut self, conf: i64) {
        let lim = if conf < 0 { -1i64 } else { conf };
        unsafe { ccadical_limit(self.ptr, CONFLICTS_KEY.as_ptr() as *const c_char, lim) };
    }

    /// Flushes buffered assumptions, sets conflict/time budget, and solves.
    /// Always clears sticky conflict limits when `conf < 0` and clears buffered assumptions on return.
    pub fn solve_status(&mut self, conf: i64, dur: Option<Duration>) -> SolveStatus {
        if let Some(ref stop) = self.term.stop {
            if stop.load(Ordering::Relaxed) {
                self.pending_assumptions.clear();
                self.state = SolverState::Unknown;
                return SolveStatus::Unknown;
            }
        }
        if let Some(d) = dur {
            if d.is_zero() {
                self.pending_assumptions.clear();
                self.state = SolverState::Unknown;
                return SolveStatus::Unknown;
            }
        }

        // Always update conflict limit (passing -1 when conf < 0 clears any prior sticky limit!).
        self.limit_conflicts(conf);

        // Flush buffered assumptions right before ccadical_solve so early returns never leak them.
        for lit in self.pending_assumptions.drain(..) {
            unsafe { ccadical_assume(self.ptr, lit) };
        }

        // Overflow-safe deadline with RAII reset guard.
        self.term.deadline = dur.and_then(|d| Instant::now().checked_add(d));
        let ptr = self.ptr;
        let rc = {
            let _guard = DeadlineResetGuard {
                slot: &mut self.term.deadline,
            };
            unsafe { ccadical_solve(ptr) }
        };

        let status = SolveStatus::from_code(rc);
        self.state = match status {
            SolveStatus::Sat => SolverState::Sat,
            SolveStatus::Unsat => SolverState::Unsat,
            SolveStatus::Unknown => SolverState::Unknown,
        };
        status
    }

    /// Compatibility wrapper returning `SAT` (10), `UNSAT` (20), or `UNKNOWN` (0).
    #[inline]
    pub fn solve_with_budget(&mut self, conf: i64, dur: Option<Duration>) -> i32 {
        self.solve_status(conf, dur).to_code()
    }

    /// Reads truth value of positive variable `var` after a `Sat` solve.
    /// Takes `&mut self` because CaDiCaL's `val()` lazily extends/mutates internal state.
    #[inline]
    pub fn val(&mut self, var: i32) -> bool {
        assert!(var > 0, "val() requires a positive variable ID, got {var}");
        assert_eq!(
            self.state,
            SolverState::Sat,
            "val() called when solver state is {:?} (expected Sat)",
            self.state
        );
        unsafe { ccadical_val(self.ptr, var) > 0 }
    }

    /// Checks whether assumption literal `lit` appears in the UNSAT core after an `Unsat` solve.
    #[inline]
    pub fn failed(&mut self, lit: i32) -> bool {
        assert!(
            lit != 0 && lit != i32::MIN,
            "failed() requires a valid non-zero literal, got {lit}"
        );
        assert_eq!(
            self.state,
            SolverState::Unsat,
            "failed() called when solver state is {:?} (expected Unsat)",
            self.state
        );
        unsafe { ccadical_failed(self.ptr, lit) != 0 }
    }
}

impl Drop for Solver {
    fn drop(&mut self) {
        unsafe { ccadical_release(self.ptr) };
    }
}
