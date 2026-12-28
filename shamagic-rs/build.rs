use std::fs;
use std::path::{Path, PathBuf};

fn check_elf_arch_and_lto(archive_path: &Path, target_arch: Option<&str>) -> Result<bool, String> {
    let data = fs::read(archive_path)
        .map_err(|e| format!("failed to read {}: {e}", archive_path.display()))?;
    let mut checked_elf = false;
    let mut has_slim_lto = false;

    // Walk standard ar archive headers (`!<arch>\n` + 60-byte member headers) to inspect the
    // first real ELF object member for architecture parity and GCC slim-LTO (`__gnu_lto_slim`).
    if data.starts_with(b"!<arch>\n") {
        let mut pos = 8usize;
        let mut inspected = 0usize;
        while pos + 60 <= data.len() && inspected < 4 {
            let name = &data[pos..pos + 16];
            let sz_str = std::str::from_utf8(&data[pos + 48..pos + 58])
                .unwrap_or("")
                .trim();
            let Ok(sz) = sz_str.parse::<usize>() else {
                break;
            };
            let body_start = pos + 60;
            let body_end = body_start.saturating_add(sz).min(data.len());
            let body = &data[body_start..body_end];

            // Skip symbol table (`/`) and GNU long-name table (`//`) members.
            if !name.starts_with(b"/ ") && !name.starts_with(b"//") {
                inspected += 1;
                if !checked_elf && body.len() >= 20 && &body[..4] == b"\x7fELF" {
                    checked_elf = true;
                    if let Some(arch) = target_arch {
                        let ei_data = body[5];
                        let e_machine = if ei_data == 1 {
                            u16::from_le_bytes([body[18], body[19]])
                        } else if ei_data == 2 {
                            u16::from_be_bytes([body[18], body[19]])
                        } else {
                            0
                        };
                        let expected = match arch {
                            "x86_64" => Some(62u16),
                            "aarch64" => Some(183u16),
                            "x86" => Some(3u16),
                            "riscv64" => Some(243u16),
                            _ => None,
                        };
                        if let Some(exp) = expected {
                            if e_machine != 0 && e_machine != exp {
                                return Err(format!(
                                    "libcadical.a ELF e_machine={e_machine} does not match CARGO_CFG_TARGET_ARCH={arch} (expected {exp})"
                                ));
                            }
                        }
                    }
                }
                if body.windows(14).any(|w| w == b"__gnu_lto_slim") {
                    has_slim_lto = true;
                    break;
                }
            }
            pos = body_end + (sz & 1);
        }
    }
    Ok(has_slim_lto)
}

fn main() {
    println!("cargo:rerun-if-env-changed=CADICAL_DIR");
    println!("cargo:rerun-if-env-changed=CADICAL_LIB_DIR");
    println!("cargo:rerun-if-env-changed=CXXSTDLIB");
    println!("cargo:rerun-if-env-changed=CADICAL_STATIC_CXX");
    println!("cargo:rerun-if-env-changed=CADICAL_ALLOW_UNVERIFIED");
    println!("cargo:rerun-if-changed=build.rs");

    let dir = match std::env::var("CADICAL_DIR") {
        Ok(d) if !d.is_empty() => PathBuf::from(d),
        _ => PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap())
            .join("../third_party/cadical"),
    };
    let lib = match std::env::var("CADICAL_LIB_DIR") {
        Ok(d) if !d.is_empty() => PathBuf::from(d),
        _ => dir.join("build"),
    };

    let archive = lib.join("libcadical.a");
    let version_file = dir.join("VERSION");
    let header_file = dir.join("src").join("ccadical.h");
    let makefile_file = lib.join("makefile");
    let build_hpp_file = lib.join("build.hpp");

    println!("cargo:rerun-if-changed={}", archive.display());
    if version_file.exists() {
        println!("cargo:rerun-if-changed={}", version_file.display());
    }
    if header_file.exists() {
        println!("cargo:rerun-if-changed={}", header_file.display());
    }
    if makefile_file.exists() {
        println!("cargo:rerun-if-changed={}", makefile_file.display());
    }
    if build_hpp_file.exists() {
        println!("cargo:rerun-if-changed={}", build_hpp_file.display());
    }

    if !archive.exists() {
        panic!(
            "libcadical.a not found in {}; set CADICAL_DIR to a CaDiCaL 3.x tree built with ./configure && make",
            lib.display()
        );
    }

    let allow_unverified = std::env::var("CADICAL_ALLOW_UNVERIFIED")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false);

    if !allow_unverified {
        if version_file.exists() {
            let ver = fs::read_to_string(&version_file)
                .unwrap_or_default()
                .trim()
                .to_string();
            if !ver.starts_with("3.") {
                panic!(
                    "unsupported CaDiCaL VERSION '{}' in {} (expected 3.x with int64_t ccadical_limit; set CADICAL_ALLOW_UNVERIFIED=1 to override)",
                    ver,
                    version_file.display()
                );
            }
        }
        if header_file.exists() {
            let hdr = fs::read_to_string(&header_file).unwrap_or_default();
            let limit_ok = hdr
                .lines()
                .any(|l| l.contains("ccadical_limit") && l.contains("int64_t"));
            if !limit_ok {
                panic!(
                    "ccadical.h at {} does not declare ccadical_limit with int64_t; refusing unsafe FFI link (set CADICAL_ALLOW_UNVERIFIED=1 to override)",
                    header_file.display()
                );
            }
        }
    }

    let target_arch = std::env::var("CARGO_CFG_TARGET_ARCH").ok();
    let has_slim_lto = match check_elf_arch_and_lto(
        &archive,
        if allow_unverified {
            None
        } else {
            target_arch.as_deref()
        },
    ) {
        Ok(slim) => slim,
        Err(msg) => panic!("{msg} (set CADICAL_ALLOW_UNVERIFIED=1 to override)"),
    };

    // Warn cleanly if linking a -march=native libcadical.a (non-portable across older CPUs).
    let mut native_detected = false;
    for p in [&makefile_file, &build_hpp_file] {
        if p.exists() {
            if let Ok(txt) = fs::read_to_string(p) {
                if txt.contains("-march=native") {
                    native_detected = true;
                    break;
                }
            }
        }
    }
    if native_detected {
        println!(
            "cargo:warning=linking libcadical.a built with -march=native; resulting binary is host-specific and may SIGILL on older CPUs (rebuild CaDiCaL with portable -march for release distribution)"
        );
    }

    println!("cargo:rustc-link-search=native={}", lib.display());
    println!("cargo:rustc-link-lib=static:-bundle=cadical");

    let target_os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_else(|_| "linux".into());
    let target_env = std::env::var("CARGO_CFG_TARGET_ENV").unwrap_or_default();

    // If libcadical.a contains GCC slim-LTO bytecode (__gnu_lto_slim), rust-lld cannot read
    // GIMPLE IR; fall back to GNU ld (bfd) which invokes GCC's LTO plugin cleanly.
    if target_os == "linux" && target_env == "gnu" && has_slim_lto {
        println!(
            "cargo:warning=libcadical.a contains GCC slim-LTO objects (__gnu_lto_slim); passing -fuse-ld=bfd for GCC LTO plugin compatibility (build CaDiCaL without -flto for fast rust-lld linking)"
        );
        println!("cargo:rustc-link-arg=-fuse-ld=bfd");
    }

    // OS-aware C++ standard library linking.
    let static_cxx = std::env::var("CADICAL_STATIC_CXX")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false);
    let kind = if static_cxx { "static" } else { "dylib" };

    if let Ok(custom) = std::env::var("CXXSTDLIB") {
        let custom = custom.trim();
        if !custom.is_empty() && custom != "none" {
            println!("cargo:rustc-link-lib={kind}={custom}");
        }
        return;
    }

    match target_os.as_str() {
        "macos" | "ios" | "freebsd" | "openbsd" | "netbsd" | "android" => {
            println!("cargo:rustc-link-lib={kind}=c++");
        }
        "windows" if target_env == "msvc" => {
            // MSVC links its C++ runtime automatically.
        }
        _ => {
            println!("cargo:rustc-link-lib={kind}=stdc++");
        }
    }
}
