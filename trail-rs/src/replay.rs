//! Check a recorded SAT assignment against the original pairspec and SHA-256.

mod spec;
mod trace;

use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

use spec::Spec;
use trace::Trace;

fn read_json<T: DeserializeOwned>(path: &Path) -> Result<T, String> {
    let file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    serde_json::from_reader(BufReader::new(file)).map_err(|e| format!("{}: {e}", path.display()))
}

#[derive(Deserialize)]
struct VariableMap {
    names: HashMap<String, i32>,
}

fn read_literals(path: &Path) -> Result<HashSet<i32>, String> {
    let error = |e| format!("{}: {e}", path.display());
    let file = File::open(path).map_err(error)?;
    let mut literals = HashSet::new();
    for (i, line) in BufReader::new(file).lines().enumerate() {
        let line = line.map_err(error)?;
        if let Some(fields) = line.strip_prefix("v ") {
            for field in fields.split_ascii_whitespace() {
                let literal = field
                    .parse::<i32>()
                    .map_err(|_| format!("{}:{}: invalid literal {field:?}", path.display(), i + 1))?;
                if literal != 0 {
                    literals.insert(literal);
                }
            }
        }
    }
    Ok(literals)
}

impl VariableMap {
    fn lane(&self, literals: &HashSet<i32>, tag: char, rounds: usize) -> Result<Trace, String> {
        let read = |reg: char, len: usize| -> Result<Vec<u32>, String> {
            let mut words = Vec::with_capacity(len);
            for i in 0..len {
                let name = format!("{reg}_{i}_{tag}");
                let &base = self.names.get(&name).ok_or_else(|| format!("map missing {name}"))?;
                if !(1..=i32::MAX - 31).contains(&base) {
                    return Err(format!("invalid variable base for {name}"));
                }
                let mut value = 0;
                for bit in 0..32 {
                    let var = base + bit;
                    if literals.contains(&var) {
                        value |= 1u32 << bit;
                    } else if !literals.contains(&-var) {
                        return Err(format!("model has no value for variable {var} ({name})"));
                    }
                }
                words.push(value);
            }
            Ok(words)
        };
        Ok(Trace {
            w: read('W', rounds)?,
            a: read('A', rounds + 4)?,
            e: read('E', rounds + 4)?,
        })
    }
}

fn hex(words: &[u32]) -> Vec<String> {
    words.iter().map(|w| format!("{w:08x}")).collect()
}

#[derive(Serialize)]
struct LaneReport {
    cv: Vec<String>,
    #[serde(rename = "W")]
    w: Vec<String>,
}

impl From<&Trace> for LaneReport {
    fn from(t: &Trace) -> Self {
        Self {
            cv: hex(&t.state(0)),
            w: hex(&t.w),
        }
    }
}

#[derive(Serialize)]
struct Report {
    verdict: bool,
    checks: BTreeMap<String, bool>,
    schedule_weights: BTreeMap<String, u32>,
    equal_states: Vec<usize>,
    active_words: Vec<usize>,
    lanes: BTreeMap<&'static str, LaneReport>,
    xor_differences: Vec<String>,
}

fn report(spec_path: &Path, map_path: &Path, log: &Path) -> Result<Report, String> {
    let spec: Spec = read_json(spec_path)?;
    let rounds = spec.rounds()?;
    let map: VariableMap = read_json(map_path)?;
    let literals = read_literals(log)?;
    let mut checks = BTreeMap::new();
    let mut verify_lane = |tag, label| -> Result<Trace, String> {
        let recorded = map.lane(&literals, tag, rounds)?;
        let trace = recorded.recompute();
        checks.insert(format!("model_matches_sha256_{label}"), trace == recorded);
        Ok(trace)
    };
    let left = verify_lane('f', 'L')?;
    let right = verify_lane('g', 'R')?;
    let directory = spec_path.parent().unwrap_or_else(|| Path::new("."));
    let schedule_weights = spec.inspect(directory, &left, &right, &mut checks)?;
    let equal_states = (0..=rounds).filter(|&k| left.state(k) == right.state(k)).collect();
    let active_words = (0..rounds).filter(|&i| left.w[i] != right.w[i]).collect();
    let differences: Vec<_> = left.w.iter().zip(&right.w).map(|(l, r)| l ^ r).collect();
    Ok(Report {
        verdict: checks.values().all(|&ok| ok),
        checks,
        schedule_weights,
        equal_states,
        active_words,
        lanes: BTreeMap::from([("L", LaneReport::from(&left)), ("R", LaneReport::from(&right))]),
        xor_differences: hex(&differences),
    })
}

pub fn run(args: &[String]) -> Result<bool, String> {
    let usage = "usage: trail pairspec replay SPEC.json INSTANCE.cnf MODEL.log";
    let [cmd, spec, cnf, log] = args else {
        return Err(usage.into());
    };
    if cmd != "replay" {
        return Err(usage.into());
    }
    let map = format!("{cnf}.json");
    let result = report(Path::new(spec), Path::new(&map), Path::new(log))?;
    println!("{}", serde_json::to_string_pretty(&result).map_err(|e| e.to_string())?);
    Ok(result.verdict)
}
