//! Turns a parsed model into CNF. Variables 1..=n are the model's one-bit variables in declaration order;
//! auxiliary variables follow. Cardinality constraints use totalisers (Bailleux and Boufkhad, CP 2003),
//! truncated to the largest bound they need.

use crate::cvc::{Assert, Expr, Model};

pub struct Encoding {
    pub nvars: u32,
    /// DIMACS literals, each clause terminated by 0.
    pub clauses: Vec<i32>,
    pub nclauses: usize,
    pub objective: Option<Objective>,
}

pub struct Objective {
    /// The objective counts how many of these variables are true.
    pub terms: Vec<u32>,
    /// Terms fixed to 1 by unit statements.
    pub offset: u64,
    /// Terms not fixed by unit statements.
    pub free: usize,
    /// `outputs[k]` is true exactly when more than `k` free terms are true.
    pub outputs: Vec<i32>,
}

pub enum Bound {
    /// The bound constrains nothing.
    Free,
    /// Assume this literal to impose the bound.
    Lit(i32),
    /// The fixed terms alone exceed the bound.
    Impossible,
    /// The counter was built too small to express the bound.
    OverCap,
}

impl Objective {
    pub fn value(&self, val: &[bool]) -> u64 {
        crate::simd::count_true_vars(&self.terms, val)
    }

    pub fn bound(&self, at_most: u64) -> Bound {
        if at_most < self.offset {
            return Bound::Impossible;
        }
        let b = (at_most - self.offset) as usize;
        if b >= self.free {
            Bound::Free
        } else if b < self.outputs.len() {
            Bound::Lit(-self.outputs[b])
        } else {
            Bound::OverCap
        }
    }
}

struct Builder<'m> {
    nvars: u32,
    clauses: Vec<i32>,
    nclauses: usize,
    true_lit: Option<i32>,
    /// Values fixed by unit statements, by variable - 1, for model variables only.
    fixed: &'m [Option<bool>],
}

impl<'m> Builder<'m> {
    fn new_var(&mut self) -> i32 {
        self.nvars += 1;
        self.nvars as i32
    }

    fn add(&mut self, lits: &[i32]) {
        self.clauses.extend_from_slice(lits);
        self.clauses.push(0);
        self.nclauses += 1;
    }

    fn true_lit(&mut self) -> i32 {
        if let Some(t) = self.true_lit {
            return t;
        }
        let t = self.new_var();
        self.add(&[t]);
        self.true_lit = Some(t);
        t
    }

    /// A literal equivalent to `e` (Tseitin variables for compound formulas).
    fn lit(&mut self, e: &Expr) -> i32 {
        match e {
            Expr::Var(v) => *v as i32,
            Expr::Not(x) => -self.lit(x),
            Expr::Const(b) => {
                let t = self.true_lit();
                if *b {
                    t
                } else {
                    -t
                }
            }
            Expr::And(items) => {
                let ls: Vec<i32> = items.iter().map(|x| self.lit(x)).collect();
                let a = self.new_var();
                for &l in &ls {
                    self.add(&[-a, l]);
                }
                let mut cl: Vec<i32> = ls.iter().map(|&l| -l).collect();
                cl.push(a);
                self.add(&cl);
                a
            }
            Expr::Or(items) => {
                let ls: Vec<i32> = items.iter().map(|x| self.lit(x)).collect();
                let o = self.new_var();
                for &l in &ls {
                    self.add(&[o, -l]);
                }
                let mut cl = ls.clone();
                cl.push(-o);
                self.add(&cl);
                o
            }
            Expr::Xor(items) => {
                let mut x = self.lit(&items[0]);
                for item in &items[1..] {
                    let l = self.lit(item);
                    let y = self.new_var();
                    self.add(&[-y, x, l]);
                    self.add(&[-y, -x, -l]);
                    self.add(&[y, -x, l]);
                    self.add(&[y, x, -l]);
                    x = y;
                }
                x
            }
        }
    }

    fn assert_true(&mut self, e: &Expr) {
        match e {
            Expr::And(items) => {
                for x in items {
                    self.assert_true(x)
                }
            }
            Expr::Or(items) => {
                let mut cl = Vec::with_capacity(items.len());
                for x in items {
                    match x {
                        Expr::Const(true) => return,
                        Expr::Const(false) => {}
                        _ => cl.push(self.lit(x)),
                    }
                }
                self.add(&cl);
            }
            Expr::Not(x) => self.assert_false(x),
            Expr::Const(true) => {}
            Expr::Const(false) => self.add(&[]),
            _ => {
                let l = self.lit(e);
                self.add(&[l]);
            }
        }
    }

    fn assert_false(&mut self, e: &Expr) {
        match e {
            Expr::Or(items) => {
                for x in items {
                    self.assert_false(x)
                }
            }
            Expr::And(items) => {
                let mut cl = Vec::with_capacity(items.len());
                for x in items {
                    match x {
                        Expr::Const(false) => return,
                        Expr::Const(true) => {}
                        _ => {
                            let l = self.lit(x);
                            cl.push(-l)
                        }
                    }
                }
                self.add(&cl);
            }
            Expr::Not(x) => self.assert_true(x),
            Expr::Const(false) => {}
            Expr::Const(true) => self.add(&[]),
            _ => {
                let l = self.lit(e);
                self.add(&[-l]);
            }
        }
    }

    /// Totaliser over `inputs`, truncated at `m` outputs: output k (0-based) is true exactly when at least k + 1
    /// inputs are true, for k < m.
    fn totalizer(&mut self, inputs: &[i32], m: usize) -> Vec<i32> {
        assert!(m >= 1 && !inputs.is_empty());
        if inputs.len() == 1 {
            return vec![inputs[0]];
        }
        let mid = inputs.len() / 2;
        let a = self.totalizer(&inputs[..mid], m);
        let b = self.totalizer(&inputs[mid..], m);
        let (p, q) = (a.len(), b.len());
        let r_len = (p + q).min(m);
        let r: Vec<i32> = (0..r_len).map(|_| self.new_var()).collect();
        for i in 0..=p {
            for j in 0..=q {
                let s = i + j;
                // At least i in a and j in b: at least s overall.
                if s >= 1 && s <= r_len {
                    let mut cl = Vec::with_capacity(3);
                    if i > 0 {
                        cl.push(-a[i - 1]);
                    }
                    if j > 0 {
                        cl.push(-b[j - 1]);
                    }
                    cl.push(r[s - 1]);
                    self.add(&cl);
                }
                // At most i in a and j in b: at most s overall, so not s + 1.
                if s + 1 <= r_len {
                    let mut cl = Vec::with_capacity(3);
                    if i < p {
                        cl.push(a[i]);
                    }
                    if j < q {
                        cl.push(b[j]);
                    }
                    cl.push(-r[s]);
                    self.add(&cl);
                }
            }
        }
        r
    }

    /// Between `lo` and `hi` (`u64::MAX` for none) of the variables `terms` are true.
    fn card(&mut self, terms: &[u32], lo: u64, hi: u64) {
        let mut lits = Vec::with_capacity(terms.len());
        let mut ones = 0u64;
        for &v in terms {
            match self.fixed.get((v - 1) as usize).copied().flatten() {
                Some(true) => ones += 1,
                Some(false) => {}
                None => lits.push(v as i32),
            }
        }
        let n = lits.len() as u64;
        if hi != u64::MAX && hi < ones || lo > ones + n || lo > hi {
            self.add(&[]);
            return;
        }
        let lo = lo.saturating_sub(ones);
        let hi = if hi == u64::MAX { n } else { (hi - ones).min(n) };
        if lo == 0 && hi == n {
            return;
        }
        if hi == 0 {
            for &l in &lits {
                self.add(&[-l]);
            }
            return;
        }
        if lo == n {
            for &l in &lits {
                self.add(&[l]);
            }
            return;
        }
        if lo == 1 && hi == n {
            self.add(&lits);
            return;
        }
        let need = if hi < n { lo.max(hi + 1) } else { lo };
        let out = self.totalizer(&lits, need as usize);
        if lo >= 1 {
            self.add(&[out[(lo - 1) as usize]]);
        }
        if hi < n {
            self.add(&[-out[hi as usize]]);
        }
    }
}

/// `objective`: variables whose count is to be minimised; `cap`: the largest count the counter must express.
pub fn encode(model: &Model, objective: Option<&[u32]>, cap: u64) -> Encoding {
    let mut fixed = vec![None; model.names.len()];
    for a in &model.asserts {
        if let Assert::Bool { expr, value, .. } = a {
            match expr {
                Expr::Var(v) => fixed[(*v - 1) as usize] = Some(*value),
                Expr::Not(x) => {
                    if let Expr::Var(v) = **x {
                        fixed[(v - 1) as usize] = Some(!*value)
                    }
                }
                _ => {}
            }
        }
    }
    let mut b = Builder { nvars: model.nvars(), clauses: Vec::new(), nclauses: 0, true_lit: None, fixed: &fixed };
    for a in &model.asserts {
        match a {
            Assert::Bool { expr, value, .. } => {
                if *value {
                    b.assert_true(expr)
                } else {
                    b.assert_false(expr)
                }
            }
            Assert::Card { terms, lo, hi, .. } => b.card(terms, *lo, *hi),
        }
    }
    let objective = objective.map(|terms| {
        let mut free = Vec::new();
        let mut offset = 0;
        for &v in terms {
            match fixed[(v - 1) as usize] {
                Some(true) => offset += 1,
                Some(false) => {}
                None => free.push(v as i32),
            }
        }
        let m = (free.len() as u64).min(cap.saturating_add(1)) as usize;
        let outputs = if m == 0 { Vec::new() } else { b.totalizer(&free, m) };
        Objective { terms: terms.to_vec(), offset, free: free.len(), outputs }
    });
    Encoding { nvars: b.nvars, clauses: b.clauses, nclauses: b.nclauses, objective }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cadical::{Solver, SAT};
    use crate::cvc;

    fn inputs(s: &mut Solver, n: u32, mask: u32) {
        for v in 1..=n {
            s.assume(if mask >> (v - 1) & 1 == 1 { v as i32 } else { -(v as i32) });
        }
    }

    #[test]
    fn cardinality_constraints_count_exactly() {
        for n in 1..=6u32 {
            for lo in 0..=n as u64 + 1 {
                for hi in (0..=n as u64 + 1).chain(std::iter::once(u64::MAX)) {
                    let fixed = vec![None; n as usize];
                    let mut b = Builder { nvars: n, clauses: vec![], nclauses: 0, true_lit: None, fixed: &fixed };
                    let terms: Vec<u32> = (1..=n).collect();
                    b.card(&terms, lo, hi);
                    let mut s = Solver::new();
                    s.add_flat(&b.clauses);
                    for mask in 0..(1u32 << n) {
                        inputs(&mut s, n, mask);
                        let c = mask.count_ones() as u64;
                        assert_eq!(s.solve() == SAT, c >= lo && c <= hi, "n={} lo={} hi={} mask={:b}", n, lo, hi, mask);
                    }
                }
            }
        }
    }

    #[test]
    fn truncated_totalizer_outputs_are_exact() {
        for n in 1..=7u32 {
            for m in 1..=n as usize {
                let fixed = vec![None; n as usize];
                let mut b = Builder { nvars: n, clauses: vec![], nclauses: 0, true_lit: None, fixed: &fixed };
                let lits: Vec<i32> = (1..=n as i32).collect();
                let out = b.totalizer(&lits, m);
                assert_eq!(out.len(), m);
                let mut s = Solver::new();
                s.add_flat(&b.clauses);
                for mask in 0..(1u32 << n) {
                    let c = mask.count_ones() as usize;
                    for (k, &o) in out.iter().enumerate() {
                        for polarity in [o, -o] {
                            inputs(&mut s, n, mask);
                            s.assume(polarity);
                            let want = (polarity > 0) == (c >= k + 1);
                            assert_eq!(s.solve() == SAT, want, "n={} m={} mask={:b} k={}", n, m, mask, k);
                        }
                    }
                }
            }
        }
    }

    // Every assignment of the model's variables is extendable to a model of the CNF exactly when it satisfies
    // the parsed statements.
    #[test]
    fn encoding_agrees_with_the_model() {
        let m = cvc::parse(cvc::tests::SMALL.as_bytes()).unwrap();
        let e = encode(&m, Some(&[1u32, 2, 3][..]), 3);
        let n = m.nvars();
        let mut s = Solver::new();
        s.add_flat(&e.clauses);
        for mask in 0..(1u32 << n) {
            let val: Vec<bool> = (0..n).map(|k| mask >> k & 1 == 1).collect();
            inputs(&mut s, n, mask);
            assert_eq!(s.solve() == SAT, m.check(&val).is_empty(), "mask={:b}", mask);
        }
        // The objective counter: at most k of a, b, c.
        let o = e.objective.unwrap();
        for k in 0..=3u64 {
            for mask in 0..(1u32 << n) {
                let val: Vec<bool> = (0..n).map(|i| mask >> i & 1 == 1).collect();
                inputs(&mut s, n, mask);
                let mut extra = true;
                match o.bound(k) {
                    Bound::Lit(l) => s.assume(l),
                    Bound::Free => {}
                    Bound::Impossible => extra = false,
                    Bound::OverCap => panic!("cap too small"),
                }
                let want = extra && m.check(&val).is_empty() && o.value(&val) <= k;
                assert_eq!(s.solve() == SAT, want, "k={} mask={:b}", k, mask);
            }
        }
    }
}
