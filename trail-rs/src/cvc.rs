//! Reader for the subset of STP's CVC language that the characteristic models use.
//!
//! The models of Li, Liu and Wang (github Peace9911/sha_2_attack) and of AutoSHA2Collision declare one-bit
//! vectors and assert Boolean formulas over them, almost all already in clause form:
//!
//! ```text
//! xd_8_0 : BITVECTOR(1);
//! ASSERT (a|(~b))&((~a)|c) = 0bin1;
//! ASSERT wd_7_3 = 0bin0;
//! ASSERT BVPLUS(10,0bin000000000@wd_8_0,0bin000000000@wd_8_1) = 0bin0000000001;
//! ASSERT BVGT(BVPLUS(10, ...), 0bin0000000000);
//! pro : BITVECTOR(10);   ASSERT pro = BVPLUS(10, ...);   ASSERT BVLE(pro, 0bin0001011010);
//! QUERY FALSE; COUNTEREXAMPLE;
//! ```
//!
//! Sums become cardinality constraints over their one-bit terms. A sum that could wrap around its width is
//! rejected, and so is anything outside this subset, so the reader never guesses at a meaning.

use crate::simd::{find_byte, parse_bin_const, scan_ident_len, count_true_vars, FastMap};

#[derive(Debug, Clone)]
pub enum Expr {
    Var(u32),
    Const(bool),
    Not(Box<Expr>),
    And(Vec<Expr>),
    Or(Vec<Expr>),
    Xor(Vec<Expr>),
}

impl Expr {
    /// `val[v - 1]` is the value of variable `v`.
    pub fn eval(&self, val: &[bool]) -> bool {
        match self {
            Expr::Var(v) => val[(*v - 1) as usize],
            Expr::Const(b) => *b,
            Expr::Not(e) => !e.eval(val),
            Expr::And(items) => items.iter().all(|e| e.eval(val)),
            Expr::Or(items) => items.iter().any(|e| e.eval(val)),
            Expr::Xor(items) => items.iter().fold(false, |acc, e| acc ^ e.eval(val)),
        }
    }
}

#[derive(Debug, Clone)]
pub enum Assert {
    /// `expr` must evaluate to `value`.
    Bool { expr: Expr, value: bool, line: usize },
    /// Between `lo` and `hi` of `terms` are true (`hi` may be `u64::MAX`).
    Card { terms: Vec<u32>, lo: u64, hi: u64, line: usize },
}

pub struct Model {
    /// `names[v - 1]` is the name of one-bit variable `v`.
    pub names: Vec<String>,
    pub index: FastMap<String, u32>,
    /// Sums defined by name (`pro = BVPLUS(...)`).
    pub sums: FastMap<String, Vec<u32>>,
    pub asserts: Vec<Assert>,
}

impl Model {
    pub fn nvars(&self) -> u32 {
        self.names.len() as u32
    }

    /// Source lines of the statements that `val` violates.
    pub fn check(&self, val: &[bool]) -> Vec<usize> {
        let mut bad = Vec::new();
        for a in &self.asserts {
            match a {
                Assert::Bool { expr, value, line } => {
                    if expr.eval(val) != *value {
                        bad.push(*line)
                    }
                }
                Assert::Card { terms, lo, hi, line } => {
                    let c = count_true_vars(terms, val);
                    if c < *lo || c > *hi {
                        bad.push(*line)
                    }
                }
            }
        }
        bad
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Cmp {
    Eq,
    Gt,
    Ge,
    Lt,
    Le,
}

fn flip(c: Cmp) -> Cmp {
    match c {
        Cmp::Eq => Cmp::Eq,
        Cmp::Gt => Cmp::Lt,
        Cmp::Ge => Cmp::Le,
        Cmp::Lt => Cmp::Gt,
        Cmp::Le => Cmp::Ge,
    }
}

#[derive(Debug, Clone)]
enum SumExpr {
    /// Terms and the width of the BVPLUS.
    Terms(Vec<u32>, u64),
    Named(String),
    Const(u64),
}

struct Parser<'a> {
    s: &'a [u8],
    i: usize,
    line: usize,
    names: Vec<String>,
    index: FastMap<String, u32>,
    sum_width: FastMap<String, u64>,
    defs: Vec<(String, Vec<u32>, u64, usize)>,
    cmps: Vec<(SumExpr, Cmp, SumExpr, usize)>,
    asserts: Vec<Assert>,
}

pub fn parse_file(path: &std::path::Path) -> Result<Model, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {}", path.display(), e))?;
    parse(&bytes).map_err(|e| format!("{}: {}", path.display(), e))
}

pub fn parse(s: &[u8]) -> Result<Model, String> {
    let mut p = Parser {
        s,
        i: 0,
        line: 1,
        names: Vec::new(),
        index: FastMap::default(),
        sum_width: FastMap::default(),
        defs: Vec::new(),
        cmps: Vec::new(),
        asserts: Vec::new(),
    };
    p.statements()?;
    p.finish()
}

fn push_flat(items: &mut Vec<Expr>, e: Expr, or: bool) {
    match e {
        Expr::Or(inner) if or => items.extend(inner),
        Expr::And(inner) if !or => items.extend(inner),
        e => items.push(e),
    }
}

impl<'a> Parser<'a> {
    fn err<T>(&self, msg: &str) -> Result<T, String> {
        let end = (self.i + 40).min(self.s.len());
        Err(format!("line {}: {} near '{}'", self.line, msg, String::from_utf8_lossy(&self.s[self.i..end])))
    }

    fn ws(&mut self) {
        while self.i < self.s.len() {
            match self.s[self.i] {
                b'\n' => {
                    self.line += 1;
                    self.i += 1
                }
                b' ' | b'\t' | b'\r' => self.i += 1,
                b'%' => {
                    self.i += 1;
                    self.i += find_byte(&self.s[self.i..], b'\n');
                }
                _ => break,
            }
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.ws();
        self.s.get(self.i).copied()
    }

    fn eat(&mut self, c: u8) -> bool {
        if self.peek() == Some(c) {
            self.i += 1;
            true
        } else {
            false
        }
    }

    fn expect(&mut self, c: u8) -> Result<(), String> {
        if self.eat(c) {
            Ok(())
        } else {
            self.err(&format!("expected '{}'", c as char))
        }
    }

    fn ident(&mut self) -> Option<&'a str> {
        self.ws();
        let st = self.i;
        let s = self.s;
        if st < s.len() && (s[st].is_ascii_alphabetic() || s[st] == b'_') {
            let j = st + 1 + scan_ident_len(&s[st + 1..]);
            self.i = j;
            // The bytes are ASCII letters, digits and '_'.
            Some(unsafe { std::str::from_utf8_unchecked(&s[st..j]) })
        } else {
            None
        }
    }

    fn peek_ident(&mut self) -> Option<&'a str> {
        self.ws();
        let save = self.i;
        let r = self.ident();
        self.i = save;
        r
    }

    fn keyword(&mut self, kw: &str) -> Result<(), String> {
        match self.ident() {
            Some(k) if k == kw => Ok(()),
            _ => self.err(&format!("expected {}", kw)),
        }
    }

    fn number(&mut self) -> Result<u64, String> {
        self.ws();
        let st = self.i;
        while self.i < self.s.len() && self.s[self.i].is_ascii_digit() {
            self.i += 1
        }
        if st == self.i {
            return self.err("expected a number");
        }
        std::str::from_utf8(&self.s[st..self.i]).unwrap().parse().map_err(|e| format!("line {}: {}", self.line, e))
    }

    /// `0bin[01]+`, as (value, width).
    fn constant(&mut self) -> Result<(u64, u64), String> {
        self.ws();
        if !self.s[self.i..].starts_with(b"0bin") {
            return self.err("expected a 0bin constant");
        }
        self.i += 4;
        let Some((v, w)) = parse_bin_const(&self.s[self.i..]) else {
            return self.err("constant width must be 1 to 63 bits");
        };
        self.i += w as usize;
        Ok((v, w))
    }

    fn var(&self, name: &str) -> Result<u32, String> {
        match self.index.get(name) {
            Some(&v) => Ok(v),
            None => self.err(&format!("{} is not a declared one-bit variable", name)),
        }
    }

    fn statements(&mut self) -> Result<(), String> {
        loop {
            self.ws();
            if self.i >= self.s.len() {
                return Ok(());
            }
            let line = self.line;
            let Some(word) = self.peek_ident() else {
                return self.err("expected a statement");
            };
            match word {
                "ASSERT" => {
                    self.ident();
                    self.assert_stmt(line)?;
                }
                "QUERY" | "COUNTEREXAMPLE" | "CHECKSAT" => {
                    while self.i < self.s.len() && self.s[self.i] != b';' {
                        if self.s[self.i] == b'\n' {
                            self.line += 1
                        }
                        self.i += 1
                    }
                    self.expect(b';')?;
                }
                "PUSH" | "POP" | "LET" => return self.err("unsupported statement"),
                _ => self.declaration()?,
            }
        }
    }

    fn declaration(&mut self) -> Result<(), String> {
        let mut ids = Vec::new();
        loop {
            match self.ident() {
                Some(id) => ids.push(id),
                None => return self.err("expected an identifier"),
            }
            if !self.eat(b',') {
                break;
            }
        }
        self.expect(b':')?;
        self.keyword("BITVECTOR")?;
        self.expect(b'(')?;
        let w = self.number()?;
        self.expect(b')')?;
        self.expect(b';')?;
        for id in ids {
            if w == 1 {
                if self.sum_width.contains_key(id) {
                    return self.err(&format!("{} declared with two widths", id));
                }
                if !self.index.contains_key(id) {
                    self.names.push(id.to_string());
                    let v = self.names.len() as u32;
                    self.index.insert(id.to_string(), v);
                }
            } else {
                if self.index.contains_key(id) {
                    return self.err(&format!("{} declared with two widths", id));
                }
                if w > 63 {
                    return self.err("widths above 63 bits are not supported");
                }
                self.sum_width.insert(id.to_string(), w);
            }
        }
        Ok(())
    }

    fn assert_stmt(&mut self, line: usize) -> Result<(), String> {
        if let Some(w) = self.peek_ident() {
            let cmp = match w {
                "BVGT" => Some(Cmp::Gt),
                "BVGE" => Some(Cmp::Ge),
                "BVLT" => Some(Cmp::Lt),
                "BVLE" => Some(Cmp::Le),
                _ => None,
            };
            if let Some(cmp) = cmp {
                self.ident();
                self.expect(b'(')?;
                let a = self.sum_expr()?;
                self.expect(b',')?;
                let b = self.sum_expr()?;
                self.expect(b')')?;
                self.expect(b';')?;
                self.cmps.push((a, cmp, b, line));
                return Ok(());
            }
            if w == "BVPLUS" || self.sum_width.contains_key(w) {
                let a = self.sum_expr()?;
                self.expect(b'=')?;
                let b = self.sum_expr()?;
                self.expect(b';')?;
                match (a, b) {
                    (SumExpr::Named(n), SumExpr::Terms(t, w)) => self.defs.push((n, t, w, line)),
                    (a, b) => self.cmps.push((a, Cmp::Eq, b, line)),
                }
                return Ok(());
            }
        }
        let lhs = self.expr()?;
        self.expect(b'=')?;
        let rhs = self.expr()?;
        self.expect(b';')?;
        match rhs {
            Expr::Const(b) => self.asserts.push(Assert::Bool { expr: lhs, value: b, line }),
            rhs => self.asserts.push(Assert::Bool { expr: Expr::Xor(vec![lhs, rhs]), value: false, line }),
        }
        Ok(())
    }

    fn sum_expr(&mut self) -> Result<SumExpr, String> {
        if self.peek() == Some(b'0') {
            let (v, _) = self.constant()?;
            return Ok(SumExpr::Const(v));
        }
        let Some(w) = self.ident() else {
            return self.err("expected BVPLUS, a sum name or a constant");
        };
        if w == "BVPLUS" {
            self.expect(b'(')?;
            let width = self.number()?;
            let mut terms = Vec::new();
            while self.eat(b',') {
                if self.peek() == Some(b'0') {
                    let (v, _) = self.constant()?;
                    if self.eat(b'@') {
                        if v != 0 {
                            return self.err("zero extension with a nonzero prefix");
                        }
                        let Some(id) = self.ident() else {
                            return self.err("expected a variable after @");
                        };
                        terms.push(self.var(id)?);
                    } else if v != 0 {
                        return self.err("nonzero constant term in BVPLUS is not supported");
                    }
                } else {
                    let Some(id) = self.ident() else {
                        return self.err("expected a BVPLUS term");
                    };
                    terms.push(self.var(id)?);
                }
            }
            self.expect(b')')?;
            // Whether it can wrap is decided in finish(), once the terms fixed to 0 are known.
            Ok(SumExpr::Terms(terms, width))
        } else if self.sum_width.contains_key(w) {
            Ok(SumExpr::Named(w.to_string()))
        } else {
            self.err(&format!("{} is not a declared sum", w))
        }
    }

    // Disjunction of conjunctions; '&' and '|' must not mix without parentheses.
    fn expr(&mut self) -> Result<Expr, String> {
        let (first, first_and) = self.and_expr()?;
        if self.peek() != Some(b'|') {
            return Ok(first);
        }
        let mut items = Vec::new();
        let mut mixed = first_and;
        push_flat(&mut items, first, true);
        while self.eat(b'|') {
            let (e, is_and) = self.and_expr()?;
            mixed |= is_and;
            push_flat(&mut items, e, true);
        }
        if mixed {
            return self.err("'&' and '|' mixed without parentheses");
        }
        Ok(Expr::Or(items))
    }

    fn and_expr(&mut self) -> Result<(Expr, bool), String> {
        let first = self.unary()?;
        if self.peek() != Some(b'&') {
            return Ok((first, false));
        }
        let mut items = Vec::new();
        push_flat(&mut items, first, false);
        while self.eat(b'&') {
            let e = self.unary()?;
            push_flat(&mut items, e, false);
        }
        Ok((Expr::And(items), true))
    }

    fn unary(&mut self) -> Result<Expr, String> {
        match self.peek() {
            Some(b'~') => {
                self.i += 1;
                Ok(Expr::Not(Box::new(self.unary()?)))
            }
            Some(b'(') => {
                self.i += 1;
                let e = self.expr()?;
                self.expect(b')')?;
                Ok(e)
            }
            Some(b'0') => {
                let (v, w) = self.constant()?;
                if w != 1 {
                    return self.err("constant wider than one bit in a Boolean formula");
                }
                Ok(Expr::Const(v == 1))
            }
            _ => {
                let Some(id) = self.ident() else {
                    return self.err("expected a formula");
                };
                if id == "BVXOR" {
                    self.expect(b'(')?;
                    let a = self.expr()?;
                    self.expect(b',')?;
                    let b = self.expr()?;
                    self.expect(b')')?;
                    Ok(Expr::Xor(vec![a, b]))
                } else {
                    Ok(Expr::Var(self.var(id)?))
                }
            }
        }
    }

    fn finish(mut self) -> Result<Model, String> {
        // Variables that unit statements fix to 0: their terms cannot add to a sum.
        let mut zero = vec![false; self.names.len()];
        for a in &self.asserts {
            if let Assert::Bool { expr, value, .. } = a {
                match expr {
                    Expr::Var(v) if !*value => zero[(*v - 1) as usize] = true,
                    Expr::Not(x) if *value => {
                        if let Expr::Var(v) = **x {
                            zero[(v - 1) as usize] = true
                        }
                    }
                    _ => {}
                }
            }
        }
        let mut sums: FastMap<String, (Vec<u32>, u64)> = FastMap::default();
        for (n, t, w, line) in std::mem::take(&mut self.defs) {
            if sums.insert(n.clone(), (t, w)).is_some() {
                return Err(format!("line {}: sum {} defined twice", line, n));
            }
        }
        for (a, cmp, b, line) in std::mem::take(&mut self.cmps) {
            let resolve = |e: SumExpr| -> Result<Result<(Vec<u32>, u64), u64>, String> {
                match e {
                    SumExpr::Terms(t, w) => Ok(Ok((t, w))),
                    SumExpr::Named(n) => {
                        sums.get(&n).cloned().map(Ok).ok_or(format!("line {}: sum {} is never defined", line, n))
                    }
                    SumExpr::Const(k) => Ok(Err(k)),
                }
            };
            let ((terms, width), cmp, k) = match (resolve(a)?, resolve(b)?) {
                (Ok(t), Err(k)) => (t, cmp, k),
                (Err(k), Ok(t)) => (t, flip(cmp), k),
                _ => return Err(format!("line {}: only a sum compared with a constant is supported", line)),
            };
            // STP's BVPLUS is modulo 2^width; the cardinality reading is exact only if it cannot wrap.
            let live = terms.iter().filter(|&&v| !zero[(v - 1) as usize]).count() as u64;
            if width < 64 && live >= (1u64 << width) {
                return Err(format!(
                    "line {}: a {}-bit BVPLUS of {} terms not fixed to 0 could wrap around",
                    line, width, live
                ));
            }
            let (lo, hi) = match cmp {
                Cmp::Eq => (k, k),
                Cmp::Gt => (k + 1, u64::MAX),
                Cmp::Ge => (k, u64::MAX),
                Cmp::Lt => {
                    if k == 0 {
                        (1, 0)
                    } else {
                        (0, k - 1)
                    }
                }
                Cmp::Le => (0, k),
            };
            self.asserts.push(Assert::Card { terms, lo, hi, line });
        }
        let sums = sums.into_iter().map(|(n, (t, _))| (n, t)).collect();
        Ok(Model { names: self.names, index: self.index, sums, asserts: self.asserts })
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub const SMALL: &str = "a, b : BITVECTOR(1); c: BITVECTOR(1); d: BITVECTOR(1);\n\
        pro: BITVECTOR(10);\n\
        ASSERT (a|(~b))&((~a)|c) = 0bin1;\n\
        ASSERT d = 0bin0;\n\
        ASSERT BVGT(BVPLUS(10,0bin000000000@a,0bin000000000@b,0bin000000000@c), 0bin0000000000);\n\
        ASSERT pro = BVPLUS(10,0bin000000000@a,0bin000000000@c);\n\
        ASSERT BVLE(pro, 0bin0000000001);\n\
        ASSERT BVXOR(a, b) = 0bin0; % a equals b\n\
        QUERY FALSE;\nCOUNTEREXAMPLE;\n";

    #[test]
    fn parses_the_subset() {
        let m = parse(SMALL.as_bytes()).unwrap();
        assert_eq!(m.names, vec!["a", "b", "c", "d"]);
        assert_eq!(m.sums["pro"], vec![1, 3]);
        assert_eq!(m.asserts.len(), 5);
        // a = b = 1 forces c = 1 by the clauses, and then a + c = 2 breaks pro <= 1.
        assert_eq!(m.check(&[true, true, true, false]).len(), 1);
        // a = b = 0: the clauses hold, but nothing of a, b, c is set, which breaks the BVGT.
        assert_eq!(m.check(&[false, false, false, false]).len(), 1);
        // a = b = 0, c = 1 satisfies everything.
        assert!(m.check(&[false, false, true, false]).is_empty());
    }

    #[test]
    fn rejects_what_it_does_not_understand() {
        assert!(parse(b"a: BITVECTOR(1); ASSERT a|a&a = 0bin1;").is_err());
        assert!(parse(b"a: BITVECTOR(1); ASSERT b = 0bin1;").is_err());
        // Two live one-bit terms in a 1-bit sum can wrap (1 + 1 = 0 mod 2): rejected.
        assert!(parse(b"a: BITVECTOR(1); b: BITVECTOR(1); ASSERT BVPLUS(1,0bin0@a,0bin0@b) = 0bin1;").is_err());
    }

    #[test]
    fn terms_fixed_to_zero_cannot_wrap() {
        // More terms than the width allows, with enough of them fixed to 0.
        let m = parse(b"a: BITVECTOR(1); b: BITVECTOR(1); c: BITVECTOR(1); ASSERT c = 0bin0;\n\
            ASSERT BVPLUS(1,0bin0@a,0bin0@c) = 0bin1; ASSERT BVPLUS(1,0bin0@b,0bin0@c) = 0bin0;").unwrap();
        assert!(m.check(&[true, false, false]).is_empty());
        assert_eq!(m.check(&[true, true, false]).len(), 1);
    }
}
