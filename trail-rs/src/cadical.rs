//! Minimal binding to CaDiCaL's C interface (ccadical.h).

use std::ffi::{c_char, c_int, c_void, CString};
use std::time::Instant;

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
    fn ccadical_set_terminate(
        s: *mut CCaDiCaL,
        state: *mut c_void,
        terminate: Option<extern "C" fn(*mut c_void) -> c_int>,
    );
    fn ccadical_set_option(s: *mut CCaDiCaL, name: *const c_char, val: c_int);
    fn ccadical_get_option(s: *mut CCaDiCaL, name: *const c_char) -> c_int;
    fn ccadical_print_statistics(s: *mut CCaDiCaL);
    fn ccadical_freeze(s: *mut CCaDiCaL, lit: c_int);
    fn ccadical_phase(s: *mut CCaDiCaL, lit: c_int);
}

pub const SAT: i32 = 10;
pub const UNSAT: i32 = 20;

pub struct Solver {
    ptr: *mut CCaDiCaL,
    // Boxed so that its address stays fixed while CaDiCaL holds it.
    deadline: Box<Option<Instant>>,
}

extern "C" fn past_deadline(state: *mut c_void) -> c_int {
    let deadline = unsafe { &*(state as *const Option<Instant>) };
    match deadline {
        Some(t) => (Instant::now() >= *t) as c_int,
        None => 0,
    }
}

impl Solver {
    pub fn new() -> Solver {
        let ptr = unsafe { ccadical_init() };
        assert!(!ptr.is_null(), "ccadical_init failed");
        Solver { ptr, deadline: Box::new(None) }
    }

    pub fn signature() -> String {
        unsafe { std::ffi::CStr::from_ptr(ccadical_signature()) }.to_string_lossy().into_owned()
    }

    /// Adds DIMACS literals; every clause must end with 0.
    pub fn add_flat(&mut self, lits: &[i32]) {
        for &l in lits {
            unsafe { ccadical_add(self.ptr, l) }
        }
    }

    pub fn assume(&mut self, lit: i32) {
        unsafe { ccadical_assume(self.ptr, lit) }
    }

    /// 10 satisfiable, 20 unsatisfiable, 0 stopped.
    pub fn solve(&mut self) -> i32 {
        unsafe { ccadical_solve(self.ptr) }
    }

    pub fn val(&self, var: i32) -> bool {
        unsafe { ccadical_val(self.ptr, var) > 0 }
    }

    /// Sets a CaDiCaL option and reads it back, so a misspelt name is an error.
    pub fn set_option(&mut self, name: &str, val: i32) -> Result<(), String> {
        let c = CString::new(name).map_err(|e| e.to_string())?;
        unsafe { ccadical_set_option(self.ptr, c.as_ptr(), val) };
        let got = unsafe { ccadical_get_option(self.ptr, c.as_ptr()) };
        if got != val {
            return Err(format!("CaDiCaL did not accept option {}={} (reads back {})", name, val, got));
        }
        Ok(())
    }

    pub fn freeze(&mut self, lit: i32) {
        unsafe { ccadical_freeze(self.ptr, lit) }
    }

    pub fn phase(&mut self, lit: i32) {
        unsafe { ccadical_phase(self.ptr, lit) }
    }

    pub fn set_deadline(&mut self, deadline: Option<Instant>) {
        *self.deadline = deadline;
        let state = &*self.deadline as *const Option<Instant> as *mut c_void;
        unsafe { ccadical_set_terminate(self.ptr, state, Some(past_deadline)) }
    }

    pub fn print_statistics(&self) {
        unsafe { ccadical_print_statistics(self.ptr) }
    }
}

impl Drop for Solver {
    fn drop(&mut self) {
        unsafe { ccadical_release(self.ptr) }
    }
}
