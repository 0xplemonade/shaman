//! shamagic-rs v0.2 library exports:
//!   - Safe CaDiCaL 3.x C-FFI wrapper (`cadical`)
//!   - Pure-Rust FIPS-180-4 SHA-256 reference & 8/8-word verifier (`sha256`)
//!   - Compact dual-lane SHA-256 GC SAT encoder (`encoder`)
//!   - 16-state GC + parameterized k-bit Parity Union-Find propagator (`gc2bit`)
//!   - Auxiliary-free Quine-McCluskey hybrid CNF expander (`hybrid_cnf`)

pub mod cadical;
pub mod encoder;
pub mod gc2bit;
pub mod hybrid_cnf;
pub mod sha256;
