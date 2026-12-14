//! Zero-overhead direct C-FFI binding to CaDiCaL (ccadical.h).
use std::ffi::{c_char, c_int, c_void, CString};
use std::time::{Duration, Instant};

#[repr(C)]
struct CCaDiCaL {
    _private: [u8; 0],
}

extern "C" {
    fn ccadical_init() -> *mut CCaDiCaL;
    fn ccadical_release(s: *mut CCaDiCaL);
    fn ccadical_add(s: *mut CCaDiCaL, lit: c_int);
    fn ccadical_assume(s: *mut CCaDiCaL, lit: c_int);
    fn ccadical_solve(s: *mut CCaDiCaL) -> c_int;
    fn ccadical_val(s: *mut CCaDiCaL, lit: c_int) -> c_int;
    fn ccadical_failed(s: *mut CCaDiCaL, lit: c_int) -> c_int;
    fn ccadical_limit(s: *mut CCaDiCaL, name: *const c_char, limit: c_int);
    fn ccadical_set_option(s: *mut CCaDiCaL, name: *const c_char, val: c_int);
    fn ccadical_set_terminate(
        s: *mut CCaDiCaL,
        state: *mut c_void,
        terminate: Option<extern "C" fn(*mut c_void) -> c_int>,
    );
    fn ccadical_freeze(s: *mut CCaDiCaL, lit: c_int);
}

pub const SAT: i32 = 10;
pub const UNSAT: i32 = 20;

extern "C" fn check_deadline(state: *mut c_void) -> c_int {
    let dl = unsafe { &*(state as *const Option<Instant>) };
    match dl {
        Some(t) if Instant::now() >= *t => 1,
        _ => 0,
    }
}

pub struct Solver {
    ptr: *mut CCaDiCaL,
    deadline: Box<Option<Instant>>,
}

unsafe impl Send for Solver {}

impl Solver {
    pub fn new(seed: i32) -> Self {
        let ptr = unsafe { ccadical_init() };
        assert!(!ptr.is_null());
        let mut s = Self {
            ptr,
            deadline: Box::new(None),
        };
        s.set_option("quiet", 1);
        s.set_option("seed", seed);
        s.set_option("stabilizeonly", 1);
        let state_ptr = (&mut *s.deadline as *mut Option<Instant>) as *mut c_void;
        unsafe { ccadical_set_terminate(s.ptr, state_ptr, Some(check_deadline)) };
        s
    }

    #[inline]
    pub fn set_option(&mut self, name: &str, val: i32) {
        let c = CString::new(name).unwrap();
        unsafe { ccadical_set_option(self.ptr, c.as_ptr(), val) };
    }

    #[inline]
    pub fn add_clause(&mut self, lits: &[i32]) {
        unsafe {
            for &l in lits {
                ccadical_add(self.ptr, l);
            }
            ccadical_add(self.ptr, 0);
        }
    }

    #[inline]
    pub fn freeze(&mut self, var: i32) {
        unsafe { ccadical_freeze(self.ptr, var) };
    }

    #[inline]
    pub fn assume(&mut self, lit: i32) {
        unsafe { ccadical_assume(self.ptr, lit) };
    }

    #[inline]
    pub fn limit_conflicts(&mut self, conf: i32) {
        let c = CString::new("conflicts").unwrap();
        unsafe { ccadical_limit(self.ptr, c.as_ptr(), conf) };
    }

    pub fn solve_with_budget(&mut self, conf: i32, dur: Option<Duration>) -> i32 {
        *self.deadline = dur.map(|d| Instant::now() + d);
        if conf >= 0 {
            self.limit_conflicts(conf);
        }
        let rc = unsafe { ccadical_solve(self.ptr) };
        *self.deadline = None;
        rc
    }

    #[inline]
    pub fn val(&self, var: i32) -> bool {
        unsafe { ccadical_val(self.ptr, var) > 0 }
    }

    #[inline]
    pub fn failed(&self, lit: i32) -> bool {
        unsafe { ccadical_failed(self.ptr, lit) != 0 }
    }
}

impl Drop for Solver {
    fn drop(&mut self) {
        unsafe { ccadical_release(self.ptr) };
    }
}
