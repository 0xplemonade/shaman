//! trail: signed-difference characteristic search for SHA-256 on the models of Li, Liu and Wang
//! (github Peace9911/sha_2_attack) and AutoSHA2Collision (github Zhang-SDU/AutoSHA2Collision).
//! See README.md.

mod cadical;
mod check_collision;
mod cvc;
mod encode;
mod replay;
mod simd;
mod trail;

use std::fs;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::{Duration, Instant};

const USAGE: &str = "usage:
  trail solve MODEL.cvc [--out DIR] [--time SECONDS] [objective options] [solver options]
  trail cnf MODEL.cvc --out FILE.cnf [--map FILE.map] [objective options]
  trail check MODEL.cvc SOLUTION
  trail decode SOLUTION
  trail check-collision RESULT.json STEPS [MORE_STEPS ...]
  trail pairspec replay SPEC.json INSTANCE.cnf MODEL.log

objective options (count to minimise):
  --minimize-vars SPEC   the variables PREFIX_i_j with LO <= i <= HI; SPEC = PREFIX[:LO-HI][,...], e.g. yd:8-26
  --minimize NAME        the terms of a sum the model defines by NAME = BVPLUS(...)
  --cap N                largest count the counter expresses exactly (default 128)
  --start-bound B        first bound on the count (default: none)
  --step K               next bound is K below each solution (default 1)
  --stop-at N            stop at the first solution with count <= N

neighbourhood options (solve: search around a known characteristic):
  --keep SOLUTION        fix every signed-difference variable (xv, xd, yv, yd, wv, wd) the model shares with
                         SOLUTION to its value there; SOLUTION is NAME VALUE lines (solution-k.txt) or rows
                         \"A  8: ===u...\" (trail-k.txt, bit 31 first, '-' for '=')
  --free SPEC            except these, which stay open; SPEC as for --minimize-vars, e.g. xv:16-26,xd:16-26
  --differ               at least one freed variable must take the other value: a characteristic that differs

solver options:
  --seed N               CaDiCaL's seed
  --phase-zero P[,P]     start the variables P_* at 0, e.g. xd,yd,wd
  --option NAME=VALUE    any CaDiCaL option (repeatable)
  --stats                print CaDiCaL's statistics at the end";

#[derive(Default)]
struct Args {
    positional: Vec<String>,
    out: Option<PathBuf>,
    map: Option<PathBuf>,
    time: Option<f64>,
    minimize_vars: Option<String>,
    minimize: Option<String>,
    cap: u64,
    start_bound: Option<u64>,
    step: u64,
    stop_at: Option<u64>,
    seed: Option<i32>,
    phase_zero: Vec<String>,
    options: Vec<(String, i32)>,
    stats: bool,
    keep: Option<PathBuf>,
    free: Option<String>,
    differ: bool,
}

fn parse_args(raw: &[String]) -> Result<Args, String> {
    let mut a = Args { cap: 128, step: 1, ..Default::default() };
    let mut it = raw.iter();
    while let Some(arg) = it.next() {
        let mut value = |name: &str| it.next().cloned().ok_or(format!("{} needs a value", name));
        let num = |s: String, name: &str| s.parse::<u64>().map_err(|_| format!("{}: not a number: {}", name, s));
        match arg.as_str() {
            "--out" => a.out = Some(PathBuf::from(value("--out")?)),
            "--map" => a.map = Some(PathBuf::from(value("--map")?)),
            "--time" => a.time = Some(value("--time")?.parse().map_err(|_| "--time: not a number".to_string())?),
            "--minimize-vars" => a.minimize_vars = Some(value("--minimize-vars")?),
            "--minimize" => a.minimize = Some(value("--minimize")?),
            "--cap" => a.cap = num(value("--cap")?, "--cap")?,
            "--start-bound" => a.start_bound = Some(num(value("--start-bound")?, "--start-bound")?),
            "--step" => a.step = num(value("--step")?, "--step")?.max(1),
            "--stop-at" => a.stop_at = Some(num(value("--stop-at")?, "--stop-at")?),
            "--seed" => a.seed = Some(value("--seed")?.parse().map_err(|_| "--seed: not a number".to_string())?),
            "--phase-zero" => a.phase_zero.extend(value("--phase-zero")?.split(',').map(|s| s.to_string())),
            "--option" => {
                let v = value("--option")?;
                let (n, x) = v.split_once('=').ok_or("--option takes NAME=VALUE")?;
                a.options.push((n.to_string(), x.parse().map_err(|_| format!("--option {}: not a number", v))?));
            }
            "--stats" => a.stats = true,
            "--keep" => a.keep = Some(PathBuf::from(value("--keep")?)),
            "--free" => a.free = Some(value("--free")?),
            "--differ" => a.differ = true,
            s if s.starts_with("--") => return Err(format!("unknown option {}", s)),
            s => a.positional.push(s.to_string()),
        }
    }
    if a.minimize.is_some() && a.minimize_vars.is_some() {
        return Err("give --minimize or --minimize-vars, not both".into());
    }
    if a.keep.is_none() && (a.free.is_some() || a.differ) {
        return Err("--free and --differ need --keep".into());
    }
    Ok(a)
}

/// The signed differences of a characteristic: rv_i_j and rd_i_j for r = x (A), y (E) and w (W).
const SIGNED: [&str; 6] = ["xv_", "xd_", "yv_", "yd_", "wv_", "wd_"];

/// What --keep, --free and --differ add to the model.
struct Neighbourhood {
    clauses: Vec<i32>,
    fixed: usize,
    freed: usize,
    absent: usize,
}

/// Large neighbourhood search: a unit clause for every signed-difference variable that the model shares with the
/// kept solution, except the freed ones; with `differ`, one clause asking a freed variable to change. The models
/// forbid (v, d) = (1, 0), so any change of a freed variable changes the characteristic.
fn neighbourhood(
    model: &cvc::Model,
    kept: &[(String, bool)],
    free: Option<&str>,
    differ: bool,
) -> Result<Neighbourhood, String> {
    let free: std::collections::HashSet<u32> = match free {
        Some(spec) => select_vars(model, spec)?.into_iter().collect(),
        None => Default::default(),
    };
    let mut n = Neighbourhood { clauses: Vec::new(), fixed: 0, freed: 0, absent: 0 };
    let mut change = Vec::new();
    let mut seen = std::collections::HashSet::new();
    for (name, v) in kept {
        if !SIGNED.iter().any(|p| name.starts_with(p)) {
            continue;
        }
        let Some(&var) = model.index.get(name) else { continue };
        seen.insert(var);
        let lit = if *v { var as i32 } else { -(var as i32) };
        if free.contains(&var) {
            n.freed += 1;
            change.push(-lit);
        } else {
            n.fixed += 1;
            n.clauses.extend([lit, 0]);
        }
    }
    n.absent = model
        .names
        .iter()
        .enumerate()
        .filter(|(k, name)| SIGNED.iter().any(|p| name.starts_with(p)) && !seen.contains(&(*k as u32 + 1)))
        .count();
    if n.fixed + n.freed == 0 {
        return Err("the kept solution shares no signed-difference variable with the model".into());
    }
    if differ {
        if change.is_empty() {
            return Err("--differ needs at least one freed variable".into());
        }
        n.clauses.extend(change);
        n.clauses.push(0);
    }
    Ok(n)
}

/// Variables PREFIX_i_j with LO <= i <= HI, for every item of SPEC.
fn select_vars(model: &cvc::Model, spec: &str) -> Result<Vec<u32>, String> {
    let mut terms = Vec::new();
    for item in spec.split(',') {
        let (prefix, lo, hi) = match item.split_once(':') {
            Some((p, r)) => {
                let (l, h) = r.split_once('-').ok_or(format!("{}: the range must be LO-HI", item))?;
                let l: u32 = l.parse().map_err(|_| format!("{}: bad range", item))?;
                let h: u32 = h.parse().map_err(|_| format!("{}: bad range", item))?;
                (p, l, h)
            }
            None => (item, 0, u32::MAX),
        };
        let pre = format!("{}_", prefix);
        let before = terms.len();
        for (k, name) in model.names.iter().enumerate() {
            let Some(rest) = name.strip_prefix(&pre) else { continue };
            let mut it = rest.split('_');
            if let (Some(i), Some(j), None) = (it.next(), it.next(), it.next()) {
                if let (Ok(i), Ok(_)) = (i.parse::<u32>(), j.parse::<u32>()) {
                    if i >= lo && i <= hi {
                        terms.push((k + 1) as u32);
                    }
                }
            }
        }
        if terms.len() == before {
            return Err(format!("no variables match {}", item));
        }
    }
    terms.sort_unstable();
    terms.dedup();
    Ok(terms)
}

fn objective_terms(model: &cvc::Model, a: &Args) -> Result<Option<Vec<u32>>, String> {
    if let Some(spec) = &a.minimize_vars {
        return select_vars(model, spec).map(Some);
    }
    if let Some(name) = &a.minimize {
        return model.sums.get(name).cloned().map(Some).ok_or(format!("the model defines no sum named {}", name));
    }
    Ok(None)
}

fn model_path(a: &Args) -> Result<&Path, String> {
    a.positional.get(1).map(|s| Path::new(s.as_str())).ok_or("missing MODEL.cvc".to_string())
}

fn load(a: &Args) -> Result<(cvc::Model, Option<Vec<u32>>, encode::Encoding), String> {
    let path = model_path(a)?;
    let t = Instant::now();
    let model = cvc::parse_file(path)?;
    let (mut bools, mut cards) = (0, 0);
    for s in &model.asserts {
        match s {
            cvc::Assert::Bool { .. } => bools += 1,
            cvc::Assert::Card { .. } => cards += 1,
        }
    }
    eprintln!(
        "c read {}: {} variables, {} Boolean and {} sum statements in {:.2} s",
        path.display(),
        model.nvars(),
        bools,
        cards,
        t.elapsed().as_secs_f64()
    );
    let obj = objective_terms(&model, a)?;
    let t = Instant::now();
    let enc = encode::encode(&model, obj.as_deref(), a.cap);
    eprintln!(
        "c encoded {} variables and {} clauses in {:.2} s{}",
        enc.nvars,
        enc.nclauses,
        t.elapsed().as_secs_f64(),
        match &enc.objective {
            Some(o) => format!(
                "; objective: {} variables, {} fixed to 1, {} free, counter to {}",
                o.terms.len(),
                o.offset,
                o.free,
                o.offset + o.outputs.len() as u64
            ),
            None => String::new(),
        }
    );
    Ok((model, obj, enc))
}

fn write_solution(path: &Path, model: &cvc::Model, val: &[bool], header: &str) -> Result<(), String> {
    let f = fs::File::create(path).map_err(|e| format!("{}: {}", path.display(), e))?;
    let mut w = BufWriter::new(f);
    let mut go = || -> std::io::Result<()> {
        writeln!(w, "{}", header.trim_end())?;
        for (k, name) in model.names.iter().enumerate() {
            writeln!(w, "{} {}", name, val[k] as u8)?;
        }
        w.flush()
    };
    go().map_err(|e| format!("{}: {}", path.display(), e))
}

/// The assignment in the form of STP's COUNTEREXAMPLE output, which the authors' scripts and
/// `tools/pairspec.py` (its `autosha2` import) read.
fn write_stp_counterexample(path: &Path, model: &cvc::Model, val: &[bool]) -> Result<(), String> {
    let mut text = String::with_capacity(model.names.len() * 28);
    for (k, name) in model.names.iter().enumerate() {
        text.push_str(&format!("ASSERT( {} = 0b{} );\n", name, val[k] as u8));
    }
    text.push_str("Invalid.\n");
    fs::write(path, text).map_err(|e| format!("{}: {}", path.display(), e))
}

/// Name and value lines, '#' comments.
fn read_solution(path: &Path) -> Result<(Vec<String>, Vec<bool>), String> {
    let text = fs::read_to_string(path).map_err(|e| format!("{}: {}", path.display(), e))?;
    let (mut names, mut vals) = (Vec::new(), Vec::new());
    for (n, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let (name, v) = line.split_once(' ').ok_or(format!("{}:{}: expected NAME VALUE", path.display(), n + 1))?;
        names.push(name.to_string());
        vals.push(match v.trim() {
            "0" => false,
            "1" => true,
            _ => return Err(format!("{}:{}: value must be 0 or 1", path.display(), n + 1)),
        });
    }
    Ok((names, vals))
}

fn cmd_solve(a: &Args) -> Result<(), String> {
    let t0 = Instant::now();
    let (model, _, enc) = load(a)?;
    let out = a.out.clone().unwrap_or_else(|| PathBuf::from("trail-out"));
    fs::create_dir_all(&out).map_err(|e| format!("{}: {}", out.display(), e))?;
    let mut s = cadical::Solver::new();
    eprintln!("c solver {}", cadical::Solver::signature());
    if let Some(seed) = a.seed {
        s.set_option("seed", seed)?;
    }
    for (n, v) in &a.options {
        s.set_option(n, *v)?;
    }
    s.add_flat(&enc.clauses);
    if let Some(path) = &a.keep {
        let text = fs::read_to_string(path).map_err(|e| format!("{}: {}", path.display(), e))?;
        let kept: Vec<(String, bool)> = match trail::parse_rows(&text).map_err(|e| format!("{}: {}", path.display(), e))? {
            Some(rows) => rows,
            None => {
                let (names, vals) = read_solution(path)?;
                names.into_iter().zip(vals).collect()
            }
        };
        let n = neighbourhood(&model, &kept, a.free.as_deref(), a.differ)?;
        s.add_flat(&n.clauses);
        eprintln!(
            "c keep {}: {} signed-difference variables fixed, {} freed{}{}",
            path.display(),
            n.fixed,
            n.freed,
            if n.absent > 0 { format!(", {} not in the file and left open", n.absent) } else { String::new() },
            if a.differ { "; the characteristic must differ in a freed variable" } else { "" }
        );
    }
    if let Some(o) = &enc.objective {
        for &l in &o.outputs {
            s.freeze(l);
        }
    }
    for p in &a.phase_zero {
        let pre = format!("{}_", p);
        for (k, name) in model.names.iter().enumerate() {
            if name.starts_with(&pre) {
                s.phase(-((k + 1) as i32));
            }
        }
    }
    if let Some(t) = a.time {
        s.set_deadline(Some(t0 + Duration::from_secs_f64(t)));
    }
    let mut bound = a.start_bound;
    let mut best: Option<u64> = None;
    let mut step = a.step;
    let mut found = 0;
    loop {
        if let (Some(o), Some(b)) = (&enc.objective, bound) {
            match o.bound(b) {
                encode::Bound::Free => {}
                encode::Bound::Lit(l) => s.assume(l),
                encode::Bound::Impossible => {
                    eprintln!("c bound {} is below the terms fixed to 1", b);
                    break;
                }
                encode::Bound::OverCap => {
                    // The counter cannot express this bound; continue from the largest one it can.
                    let top = o.offset + o.outputs.len() as u64 - 1;
                    eprintln!("c bound {} is above what --cap {} expresses; continuing from {}", b, a.cap, top);
                    bound = Some(top);
                    continue;
                }
            }
        }
        let label = bound.map_or("no bound".to_string(), |b| format!("count <= {}", b));
        let t = Instant::now();
        let r = s.solve();
        let dt = t.elapsed().as_secs_f64();
        match r {
            cadical::SAT => {
                let val: Vec<bool> = (1..=model.nvars()).map(|v| s.val(v as i32)).collect();
                let bad = model.check(&val);
                if !bad.is_empty() {
                    return Err(format!(
                        "the solution breaks {} statements of the model, the first at line {}: a translation bug",
                        bad.len(),
                        bad[0]
                    ));
                }
                found += 1;
                let count = enc.objective.as_ref().map(|o| o.value(&val));
                let (rows, w) = trail::decode(&model.names, &val);
                let header = format!(
                    "# solution {} of {}\n# objective {}\n# differing bits: A={} E={} W={}\n# found after {:.1} s\n",
                    found,
                    model_path(a)?.display(),
                    count.map_or("none".to_string(), |c| c.to_string()),
                    w.a,
                    w.e,
                    w.w,
                    t0.elapsed().as_secs_f64()
                );
                write_solution(&out.join(format!("solution-{}.txt", found)), &model, &val, &header)?;
                write_stp_counterexample(&out.join(format!("stp-{}.out", found)), &model, &val)?;
                let tpath = out.join(format!("trail-{}.txt", found));
                fs::write(&tpath, format!("{}{}", header, rows)).map_err(|e| format!("{}: {}", tpath.display(), e))?;
                eprintln!(
                    "c {}: SAT in {:.1} s, objective {}, A={} E={} W={}, checked against the model; total {:.1} s",
                    label,
                    dt,
                    count.map_or("none".to_string(), |c| c.to_string()),
                    w.a,
                    w.e,
                    w.w,
                    t0.elapsed().as_secs_f64()
                );
                let Some(c) = count else { break };
                best = Some(c);
                if c == 0 || a.stop_at.is_some_and(|st| c <= st) {
                    break;
                }
                bound = Some(c.saturating_sub(step));
            }
            cadical::UNSAT => {
                eprintln!("c {}: UNSAT in {:.1} s", label, dt);
                match (best, bound) {
                    (Some(c), Some(b)) if step > 1 && b + 1 < c => {
                        step = 1;
                        bound = Some(c - 1);
                    }
                    (Some(c), _) => {
                        eprintln!("c minimum {} proved", c);
                        break;
                    }
                    (None, _) => {
                        eprintln!("c UNSATISFIABLE");
                        break;
                    }
                }
            }
            _ => {
                eprintln!("c {}: stopped by the time limit after {:.1} s", label, dt);
                break;
            }
        }
    }
    eprintln!(
        "c {} solutions in {}; best objective {}; total {:.1} s",
        found,
        out.display(),
        best.map_or("none".to_string(), |c| c.to_string()),
        t0.elapsed().as_secs_f64()
    );
    if a.stats {
        s.print_statistics();
    }
    Ok(())
}

fn cmd_cnf(a: &Args) -> Result<(), String> {
    let (model, _, enc) = load(a)?;
    let out = a.out.clone().ok_or("cnf needs --out FILE.cnf")?;
    let f = fs::File::create(&out).map_err(|e| format!("{}: {}", out.display(), e))?;
    let mut w = BufWriter::new(f);
    let mut go = || -> std::io::Result<()> {
        writeln!(w, "p cnf {} {}", enc.nvars, enc.nclauses)?;
        let mut line = String::new();
        for &l in &enc.clauses {
            if l == 0 {
                line.push_str("0\n");
                w.write_all(line.as_bytes())?;
                line.clear();
            } else {
                line.push_str(&l.to_string());
                line.push(' ');
            }
        }
        w.flush()
    };
    go().map_err(|e| format!("{}: {}", out.display(), e))?;
    if let Some(map) = &a.map {
        let mut text = String::new();
        for (k, name) in model.names.iter().enumerate() {
            text.push_str(&format!("{} {}\n", k + 1, name));
        }
        if let Some(o) = &enc.objective {
            for (k, l) in o.outputs.iter().enumerate() {
                text.push_str(&format!("{} objective>={}\n", l, o.offset + k as u64 + 1));
            }
        }
        fs::write(map, text).map_err(|e| format!("{}: {}", map.display(), e))?;
    }
    eprintln!("c wrote {}", out.display());
    Ok(())
}

fn cmd_check(a: &Args) -> Result<(), String> {
    let model = cvc::parse_file(model_path(a)?)?;
    let sol = a.positional.get(2).ok_or("missing SOLUTION")?;
    let (names, vals) = read_solution(Path::new(sol))?;
    let mut given = vec![None; model.names.len()];
    for (name, v) in names.iter().zip(vals) {
        let k = model.index.get(name).ok_or(format!("the model has no variable {}", name))?;
        given[(k - 1) as usize] = Some(v);
    }
    let val: Vec<bool> = given
        .iter()
        .enumerate()
        .map(|(k, v)| v.ok_or(format!("the solution has no value for {}", model.names[k])))
        .collect::<Result<_, _>>()?;
    let bad = model.check(&val);
    if bad.is_empty() {
        println!("all {} statements hold", model.asserts.len());
        Ok(())
    } else {
        Err(format!("{} statements fail, at lines {:?}", bad.len(), &bad[..bad.len().min(20)]))
    }
}

fn cmd_decode(a: &Args) -> Result<(), String> {
    let sol = a.positional.get(1).ok_or("missing SOLUTION")?;
    let (names, vals) = read_solution(Path::new(sol))?;
    let (rows, w) = trail::decode(&names, &vals);
    print!("# differing bits: A={} E={} W={}\n{}", w.a, w.e, w.w, rows);
    Ok(())
}

fn run(raw: &[String]) -> Result<(), String> {
    let a = parse_args(raw)?;
    match a.positional.first().map(|s| s.as_str()) {
        Some("solve") => cmd_solve(&a),
        Some("cnf") => cmd_cnf(&a),
        Some("check") => cmd_check(&a),
        Some("decode") => cmd_decode(&a),
        _ => Err(USAGE.to_string()),
    }
}

fn main() -> ExitCode {
    let raw: Vec<String> = std::env::args().skip(1).collect();
    let (result, error_status) = match raw.split_first() {
        Some((cmd, args)) if cmd == "check-collision" => (check_collision::run(args), ExitCode::FAILURE),
        Some((cmd, args)) if cmd == "pairspec" => {
            (replay::run(args).map_err(|e| format!("pairspec: {e}")), ExitCode::from(2))
        }
        _ => (run(&raw).map(|()| true), ExitCode::FAILURE),
    };
    match result {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::FAILURE,
        Err(e) => {
            eprintln!("{e}");
            error_status
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn neighbourhood_fixes_all_but_the_freed_variables() {
        let m = cvc::parse(
            b"xv_1_0, xd_1_0, xv_2_0, xd_2_0, x_1_0: BITVECTOR(1); ASSERT x_1_0 = 0bin0;\nQUERY FALSE;\nCOUNTEREXAMPLE;\n",
        )
        .unwrap();
        let kept: Vec<(String, bool)> =
            [("xv_1_0", true), ("xd_1_0", true), ("xv_2_0", false), ("xd_2_0", true), ("x_1_0", true), ("yd_9_9", true)]
                .iter()
                .map(|(n, v)| (n.to_string(), *v))
                .collect();
        let v = |name: &str| m.index[name] as i32;
        // Row 1 kept ('u'), row 2 freed (was 'n'); the value bit x_1_0 and the unknown yd_9_9 are ignored.
        let n = neighbourhood(&m, &kept, Some("xv:2-2,xd:2-2"), true).unwrap();
        assert_eq!((n.fixed, n.freed, n.absent), (2, 2, 0));
        assert_eq!(n.clauses, vec![v("xv_1_0"), 0, v("xd_1_0"), 0, v("xv_2_0"), -v("xd_2_0"), 0]);
        // Variables the kept solution does not name stay open and are counted.
        let n = neighbourhood(&m, &kept[..2], None, false).unwrap();
        assert_eq!((n.fixed, n.freed, n.absent), (2, 0, 2));
        // --differ with nothing freed, and a solution without signed differences, are errors.
        assert!(neighbourhood(&m, &kept[..2], None, true).is_err());
        assert!(neighbourhood(&m, &kept[4..5], None, false).is_err());
    }
}
