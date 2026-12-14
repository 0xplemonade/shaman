//! Verify the two message blocks in an existing pairspec result with a separate SHA-256.

use serde_json::Value;
use std::fs;

const IV: [u32; 8] = [
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
];

fn compress(cv: [u32; 8], block: &[u32; 16], steps: usize) -> [u32; 8] {
    crate::simd::sha256_compress(cv, block, steps)
}

fn check_empty_digest() -> Result<(), String> {
    let mut padded = [0; 16];
    padded[0] = 0x80000000;
    let expected = [
        0xe3b0c442, 0x98fc1c14, 0x9afbf4c8, 0x996fb924, 0x27ae41e4, 0x649b934c, 0xa495991b, 0x7852b855,
    ];
    if compress(IV, &padded, 64) != expected {
        return Err("SHA-256 self-test failed for the empty string".into());
    }
    Ok(())
}

fn parse_words<const N: usize>(words: &[Value], field: &str) -> Result<[u32; N], String> {
    if words.len() != N {
        return Err(format!("{field}: expected {N} hexadecimal words"));
    }
    let mut result = [0; N];
    for (i, word) in words.iter().enumerate() {
        let parsed = word.as_str().and_then(|s| {
            let s = s.trim();
            let s = s.strip_prefix('+').unwrap_or(s);
            let hex = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")).unwrap_or(s);
            u32::from_str_radix(hex, 16).ok()
        });
        result[i] = parsed.ok_or_else(|| format!("{field}[{i}]: expected a hexadecimal 32-bit word"))?;
    }
    Ok(result)
}

fn message_block(lane: &Value, field: &str) -> Result<[u32; 16], String> {
    let words = lane["W"]
        .as_array()
        .and_then(|w| w.get(..16))
        .ok_or_else(|| format!("{field}: expected at least 16 message words"))?;
    parse_words(words, field)
}

fn format_words(words: &[u32]) -> String {
    words.iter().map(|w| format!("{w:08x}")).collect::<Vec<_>>().join(" ")
}

pub fn run(args: &[String]) -> Result<bool, String> {
    let [path, first, rest @ ..] = args else {
        return Err("usage: trail check-collision RESULT.json STEPS [MORE_STEPS ...]".into());
    };
    let steps = std::iter::once(first)
        .chain(rest)
        .map(|arg| {
            arg.parse::<usize>()
                .ok()
                .filter(|&n| n <= 64)
                .ok_or_else(|| format!("invalid step count {arg:?}: expected 0..64"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    check_empty_digest()?;
    let bytes = fs::read(path).map_err(|e| format!("{path}: {e}"))?;
    let report: Value = serde_json::from_slice(&bytes).map_err(|e| format!("{path}: {e}"))?;
    let lanes = &report["replay"]["lanes"];
    let left = &lanes["L"];
    let right = &lanes["R"];
    if left["cv"] != right["cv"] {
        return Err("the chaining values differ: not semi-free-start".into());
    }
    let cv = parse_words(
        left["cv"].as_array().ok_or("replay.lanes.L.cv: expected an array")?,
        "L.cv",
    )?;
    let m1 = message_block(left, "L.W")?;
    let m2 = message_block(right, "R.W")?;
    let different: Vec<_> = (0..16).filter(|&i| m1[i] != m2[i]).collect();
    println!("chaining value {}", format_words(&cv));
    println!("M  {}", format_words(&m1));
    println!("M' {}", format_words(&m2));
    println!("message words that differ: {different:?}");
    let mut verified = false;
    for (i, n) in steps.into_iter().enumerate() {
        let h1 = compress(cv, &m1, n);
        let h2 = compress(cv, &m2, n);
        let label = if h1 == h2 { "collision" } else { "differ   " };
        println!("{n:2} steps: {label}  {}", format_words(&h1));
        if i == 0 {
            verified = h1 == h2 && !different.is_empty();
        }
    }
    Ok(verified)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_abc() {
        let mut block = [0; 16];
        block[0] = 0x61626380;
        block[15] = 24;
        assert_eq!(
            format_words(&compress(IV, &block, 64)),
            "ba7816bf 8f01cfea 414140de 5dae2223 b00361a3 96177a9c b410ff61 f20015ad"
        );
    }
}
