// Links CaDiCaL's static library. CADICAL_DIR names a CaDiCaL source tree built with
// `./configure && make`; the default is sat/third_party/cadical, where sat/fetch-deps.sh puts it.
use std::path::PathBuf;

fn main() {
    println!("cargo:rerun-if-env-changed=CADICAL_DIR");
    println!("cargo:rerun-if-changed=build.rs");
    let dir = match std::env::var("CADICAL_DIR") {
        Ok(d) => PathBuf::from(d),
        Err(_) => PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap()).join("../third_party/cadical"),
    };
    let lib = dir.join("build");
    if !lib.join("libcadical.a").exists() {
        panic!(
            "libcadical.a not found in {}; set CADICAL_DIR to a CaDiCaL tree built with ./configure && make",
            lib.display()
        );
    }
    println!("cargo:rustc-link-search=native={}", lib.display());
    println!("cargo:rustc-link-lib=static=cadical");
    println!("cargo:rustc-link-lib=dylib=stdc++");
}
