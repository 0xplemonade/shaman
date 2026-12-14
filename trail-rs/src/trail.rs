//! Reading a characteristic out of an assignment of the model's variables.
//!
//! The models name the signed difference of bit j of register r at step i by two variables, rv_i_j and rd_i_j,
//! with r = x for A, y for E and w for the message word W. Li, Liu and Wang's reader
//! (find_dc/configuration/unit_function_256.py, get_dc) prints (v, d) = (0, 0) as '=', (1, 1) as 'u' and
//! anything else as 'n', bit 31 first. The models forbid (1, 0).

use std::collections::BTreeMap;

pub struct Weights {
    pub a: u64,
    pub e: u64,
    pub w: u64,
}

/// Rows "A  8: ..." for every step that has difference variables, and the number of differing bits per register.
pub fn decode(names: &[String], val: &[bool]) -> (String, Weights) {
    let regs = [("A", "x"), ("E", "y"), ("W", "w")];
    let mut text = String::new();
    let mut weights = [0u64; 3];
    for (r, (label, p)) in regs.iter().enumerate() {
        let mut rows: BTreeMap<u32, BTreeMap<u32, (bool, bool)>> = BTreeMap::new();
        let vp = format!("{}v_", p);
        let dp = format!("{}d_", p);
        for (k, name) in names.iter().enumerate() {
            let (is_v, rest) = if let Some(rest) = name.strip_prefix(&vp) {
                (true, rest)
            } else if let Some(rest) = name.strip_prefix(&dp) {
                (false, rest)
            } else {
                continue;
            };
            let mut it = rest.split('_');
            let (Some(i), Some(j), None) = (it.next(), it.next(), it.next()) else { continue };
            let (Ok(i), Ok(j)) = (i.parse::<u32>(), j.parse::<u32>()) else { continue };
            let bit = rows.entry(i).or_default().entry(j).or_insert((false, false));
            if is_v {
                bit.0 = val[k]
            } else {
                bit.1 = val[k]
            }
        }
        for (i, bits) in &rows {
            let width = bits.keys().max().map(|m| m + 1).unwrap_or(0);
            let row: String = (0..width)
                .rev()
                .map(|j| {
                    let (v, d) = bits.get(&j).copied().unwrap_or((false, false));
                    if d {
                        weights[r] += 1
                    }
                    match (v, d) {
                        (false, false) => '=',
                        (true, true) => 'u',
                        _ => 'n',
                    }
                })
                .collect();
            text.push_str(&format!("{} {:>2}: {}\n", label, i, row));
        }
    }
    (text, Weights { a: weights[0], e: weights[1], w: weights[2] })
}

/// The inverse of `decode`: the (rv_i_j, v) and (rd_i_j, d) assignments of rows "A  8: ===u...", "E 12: ..." and
/// "W 16: ...", bit 31 first; '-' reads as '='. Other lines ('#' headers, blank lines) are skipped. None if the
/// text has no rows.
pub fn parse_rows(text: &str) -> Result<Option<Vec<(String, bool)>>, String> {
    let mut out = Vec::new();
    for (n, line) in text.lines().enumerate() {
        let Some((head, row)) = line.split_once(':') else { continue };
        let mut it = head.split_whitespace();
        let (Some(label), Some(i), None) = (it.next(), it.next(), it.next()) else { continue };
        let p = match label {
            "A" => "x",
            "E" => "y",
            "W" => "w",
            _ => continue,
        };
        let i: i64 = i.parse().map_err(|_| format!("line {}: bad row number {}", n + 1, i))?;
        let row = row.trim();
        for (pos, c) in row.chars().enumerate() {
            let j = row.len() - 1 - pos;
            let (v, d) = match c {
                '=' | '-' => (false, false),
                'u' => (true, true),
                'n' => (false, true),
                _ => return Err(format!("line {}: {:?} is not one of = - u n", n + 1, c)),
            };
            out.push((format!("{}v_{}_{}", p, i, j), v));
            out.push((format!("{}d_{}_{}", p, i, j), d));
        }
    }
    Ok(if out.is_empty() { None } else { Some(out) })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_what_it_decodes() {
        let names: Vec<String> =
            ["xv_3_0", "xd_3_0", "xv_3_1", "xd_3_1", "yv_3_0", "yd_3_0"].iter().map(|s| s.to_string()).collect();
        let vals = [true, true, false, true, false, false];
        let (text, _) = decode(&names, &vals);
        let mut back = parse_rows(&format!("# header\n{}", text)).unwrap().unwrap();
        back.sort();
        let mut want: Vec<(String, bool)> = names.into_iter().zip(vals).collect();
        want.sort();
        assert_eq!(back, want);
        // Bit 31 first: in "-u" the 'u' is bit 0.
        let w: Vec<(String, bool)> =
            [("wv_0_1", false), ("wd_0_1", false), ("wv_0_0", true), ("wd_0_0", true)].iter().map(|(n, v)| (n.to_string(), *v)).collect();
        assert_eq!(parse_rows("W  0: -u\n").unwrap().unwrap(), w);
        assert!(parse_rows("# nothing\n").unwrap().is_none());
        assert!(parse_rows("A  1: =x\n").is_err());
    }

    #[test]
    fn decodes_signs_like_the_authors() {
        let names: Vec<String> =
            ["xv_3_0", "xd_3_0", "xv_3_1", "xd_3_1", "yv_3_0", "yd_3_0"].iter().map(|s| s.to_string()).collect();
        let (text, w) = decode(&names, &[true, true, false, true, false, false]);
        assert_eq!(text, "A  3: nu\nE  3: =\n");
        assert_eq!((w.a, w.e, w.w), (2, 0, 0));
    }
}
