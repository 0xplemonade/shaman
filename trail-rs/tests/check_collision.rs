use std::{path::Path, process::Command};

const FIXTURES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures");
const TRAIL: &str = env!("CARGO_BIN_EXE_trail");

#[test]
fn published_20_step_sfs_collision_verifies() {
    let result = Path::new(FIXTURES).join("sfs20_pair_result.json");
    let output = Command::new(TRAIL)
        .arg("check-collision")
        .arg(&result)
        .args(["20", "19", "21"])
        .output()
        .unwrap();
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let report = String::from_utf8(output.stdout).unwrap();
    assert!(report.contains("20 steps: collision"), "{report}");
    assert!(report.contains("19 steps: collision"), "{report}");
    assert!(report.contains("21 steps: differ"), "{report}");
}

#[test]
fn first_step_count_decides_exit_status() {
    let result = Path::new(FIXTURES).join("sfs20_pair_result.json");
    let output = Command::new(TRAIL)
        .arg("check-collision")
        .arg(&result)
        .args(["21", "20"])
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(1));
    assert!(output.stderr.is_empty());
    let report = String::from_utf8(output.stdout).unwrap();
    assert!(report.contains("21 steps: differ"), "{report}");
    assert!(report.contains("20 steps: collision"), "{report}");
}
