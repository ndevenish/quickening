//! Selection expressions over a table's columns (docs/spotfinding.md §4): numbers,
//! column names, `+ - * /`, comparisons (`< <= > >= == !=`), `&& || !`, parentheses
//! and the functions `abs`, `sqrt`, `isnan`. Values are `f64`; comparisons and logic
//! give 1 or 0, and a value is true when it is non-zero and not NaN.

use std::fmt;

#[derive(Debug, Clone, PartialEq)]
enum Tok {
    Num(f64),
    Ident(String),
    Op(&'static str),
    LParen,
    RParen,
}

/// A parse error with the byte offset it refers to.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExprError(pub String);

impl fmt::Display for ExprError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for ExprError {}

/// Symbolic operators, longest first where one is a prefix of another.
const OPS: [&str; 13] = [
    "&&", "||", "<=", ">=", "==", "!=", "<", ">", "!", "+", "-", "*", "/",
];

fn tokenize(src: &str) -> Result<Vec<(usize, Tok)>, ExprError> {
    let b = src.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i < b.len() {
        let c = b[i];
        if c.is_ascii_whitespace() {
            i += 1;
        } else if c.is_ascii_digit() || (c == b'.' && b.get(i + 1).is_some_and(u8::is_ascii_digit))
        {
            let start = i;
            while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'.') {
                // An exponent sign: 1e-3.
                if (b[i] == b'e' || b[i] == b'E') && matches!(b.get(i + 1), Some(b'-' | b'+')) {
                    i += 1;
                }
                i += 1;
            }
            let text = &src[start..i];
            let v = text
                .parse()
                .map_err(|_| ExprError(format!("bad number {text:?} at {start}")))?;
            out.push((start, Tok::Num(v)));
        } else if c.is_ascii_alphabetic() || c == b'_' {
            let start = i;
            while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_') {
                i += 1;
            }
            let word = &src[start..i];
            out.push((
                start,
                match word {
                    "and" => Tok::Op("&&"),
                    "or" => Tok::Op("||"),
                    "not" => Tok::Op("!"),
                    _ => Tok::Ident(word.to_string()),
                },
            ));
        } else if c == b'(' {
            out.push((i, Tok::LParen));
            i += 1;
        } else if c == b')' {
            out.push((i, Tok::RParen));
            i += 1;
        } else {
            let op = OPS
                .iter()
                .find(|op| src[i..].starts_with(*op))
                .ok_or_else(|| ExprError(format!("unexpected {:?} at {i}", c as char)))?;
            out.push((i, Tok::Op(op)));
            i += op.len();
        }
    }
    Ok(out)
}

#[derive(Debug, Clone, PartialEq)]
enum Node {
    Num(f64),
    Col(usize),
    Neg(Box<Node>),
    Not(Box<Node>),
    Bin(&'static str, Box<Node>, Box<Node>),
    Call(Func, Box<Node>),
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Func {
    Abs,
    Sqrt,
    IsNan,
}

/// A parsed expression bound to a table's columns.
#[derive(Debug, Clone, PartialEq)]
pub struct Expr {
    root: Node,
    source: String,
}

struct Parser<'a> {
    toks: Vec<(usize, Tok)>,
    pos: usize,
    columns: &'a [&'a str],
    end: usize,
}

fn precedence(op: &str) -> Option<u8> {
    Some(match op {
        "||" => 1,
        "&&" => 2,
        "==" | "!=" => 3,
        "<" | "<=" | ">" | ">=" => 4,
        "+" | "-" => 5,
        "*" | "/" => 6,
        _ => return None,
    })
}

impl Parser<'_> {
    fn peek(&self) -> Option<&Tok> {
        self.toks.get(self.pos).map(|t| &t.1)
    }

    fn at(&self) -> usize {
        self.toks.get(self.pos).map_or(self.end, |t| t.0)
    }

    fn expr(&mut self, min_prec: u8) -> Result<Node, ExprError> {
        let mut lhs = self.unary()?;
        while let Some(Tok::Op(op)) = self.peek() {
            let op = *op;
            let Some(p) = precedence(op) else { break };
            if p < min_prec {
                break;
            }
            self.pos += 1;
            let rhs = self.expr(p + 1)?;
            lhs = Node::Bin(op, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn unary(&mut self) -> Result<Node, ExprError> {
        let at = self.at();
        match self.toks.get(self.pos).map(|t| t.1.clone()) {
            Some(Tok::Op("-")) => {
                self.pos += 1;
                Ok(Node::Neg(Box::new(self.unary()?)))
            }
            Some(Tok::Op("!")) => {
                self.pos += 1;
                Ok(Node::Not(Box::new(self.unary()?)))
            }
            Some(Tok::Num(v)) => {
                self.pos += 1;
                Ok(Node::Num(v))
            }
            Some(Tok::LParen) => {
                self.pos += 1;
                let e = self.expr(0)?;
                self.expect_rparen()?;
                Ok(e)
            }
            Some(Tok::Ident(name)) => {
                self.pos += 1;
                if self.peek() == Some(&Tok::LParen) {
                    let f = match name.as_str() {
                        "abs" => Func::Abs,
                        "sqrt" => Func::Sqrt,
                        "isnan" => Func::IsNan,
                        _ => {
                            return Err(ExprError(format!(
                                "unknown function {name:?} at {at} (abs, sqrt, isnan)"
                            )));
                        }
                    };
                    self.pos += 1;
                    let arg = self.expr(0)?;
                    self.expect_rparen()?;
                    return Ok(Node::Call(f, Box::new(arg)));
                }
                match name.as_str() {
                    "nan" => return Ok(Node::Num(f64::NAN)),
                    "inf" => return Ok(Node::Num(f64::INFINITY)),
                    _ => {}
                }
                match self.columns.iter().position(|c| *c == name) {
                    Some(i) => Ok(Node::Col(i)),
                    None => Err(ExprError(format!(
                        "unknown column {name:?} at {at}; columns are: {}",
                        self.columns.join(", ")
                    ))),
                }
            }
            Some(t) => Err(ExprError(format!("unexpected {t:?} at {at}"))),
            None => Err(ExprError("unexpected end of expression".into())),
        }
    }

    fn expect_rparen(&mut self) -> Result<(), ExprError> {
        if self.peek() == Some(&Tok::RParen) {
            self.pos += 1;
            Ok(())
        } else {
            Err(ExprError(format!("expected ')' at {}", self.at())))
        }
    }
}

fn truth(v: f64) -> bool {
    v != 0.0 && !v.is_nan()
}

fn b(v: bool) -> f64 {
    if v { 1.0 } else { 0.0 }
}

impl Expr {
    /// Parse `src`, resolving names against `columns`.
    pub fn parse(src: &str, columns: &[&str]) -> Result<Expr, ExprError> {
        let mut p = Parser {
            toks: tokenize(src)?,
            pos: 0,
            columns,
            end: src.len(),
        };
        let root = p.expr(0)?;
        if p.pos != p.toks.len() {
            return Err(ExprError(format!("unexpected text at {}", p.at())));
        }
        Ok(Expr {
            root,
            source: src.to_string(),
        })
    }

    pub fn source(&self) -> &str {
        &self.source
    }

    /// Evaluate with `col(i)` giving column `i`'s value for the row.
    pub fn eval(&self, col: &impl Fn(usize) -> f64) -> f64 {
        fn go(n: &Node, col: &impl Fn(usize) -> f64) -> f64 {
            match n {
                Node::Num(v) => *v,
                Node::Col(i) => col(*i),
                Node::Neg(a) => -go(a, col),
                Node::Not(a) => b(!truth(go(a, col))),
                Node::Call(f, a) => {
                    let v = go(a, col);
                    match f {
                        Func::Abs => v.abs(),
                        Func::Sqrt => v.sqrt(),
                        Func::IsNan => b(v.is_nan()),
                    }
                }
                Node::Bin(op, l, r) => {
                    if *op == "&&" {
                        return b(truth(go(l, col)) && truth(go(r, col)));
                    }
                    if *op == "||" {
                        return b(truth(go(l, col)) || truth(go(r, col)));
                    }
                    let (x, y) = (go(l, col), go(r, col));
                    match *op {
                        "+" => x + y,
                        "-" => x - y,
                        "*" => x * y,
                        "/" => x / y,
                        "<" => b(x < y),
                        "<=" => b(x <= y),
                        ">" => b(x > y),
                        ">=" => b(x >= y),
                        "==" => b(x == y),
                        "!=" => b(x != y),
                        _ => unreachable!("operator {op}"),
                    }
                }
            }
        }
        go(&self.root, col)
    }

    /// Whether a row passes.
    pub fn matches(&self, col: &impl Fn(usize) -> f64) -> bool {
        truth(self.eval(col))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const COLS: [&str; 3] = ["n_spots", "fwhm_med", "d_min"];

    fn eval(src: &str, row: [f64; 3]) -> f64 {
        Expr::parse(src, &COLS).unwrap().eval(&|i| row[i])
    }

    #[test]
    fn arithmetic_and_precedence() {
        assert_eq!(eval("1 + 2 * 3", [0.0; 3]), 7.0);
        assert_eq!(eval("(1 + 2) * 3", [0.0; 3]), 9.0);
        assert_eq!(eval("-2 * -3 - 1", [0.0; 3]), 5.0);
        assert_eq!(eval("10 / 4 / 5", [0.0; 3]), 0.5);
        assert_eq!(eval("1e-3 * 2e3", [0.0; 3]), 2.0);
        assert_eq!(eval("sqrt(abs(-16)) + .5", [0.0; 3]), 4.5);
    }

    #[test]
    fn selection() {
        let row = [42.0, 3.9, f64::NAN];
        assert_eq!(eval("n_spots >= 30 && fwhm_med < 4.8", row), 1.0);
        assert_eq!(eval("n_spots >= 30 and !(fwhm_med < 4.8)", row), 0.0);
        assert_eq!(eval("n_spots < 30 || isnan(d_min)", row), 1.0);
        assert_eq!(eval("d_min < 3", row), 0.0, "NaN compares false");
        assert_eq!(eval("not d_min", row), 1.0, "NaN is false");
        assert_eq!(eval("n_spots == 42 != 0", row), 1.0);
    }

    #[test]
    fn errors() {
        let e = Expr::parse("n_spot > 3", &COLS).unwrap_err();
        assert!(e.0.contains("unknown column \"n_spot\""), "{e}");
        assert!(e.0.contains("n_spots, fwhm_med, d_min"), "{e}");
        assert!(
            Expr::parse("(1 + 2", &COLS)
                .unwrap_err()
                .0
                .contains("expected ')'")
        );
        assert!(Expr::parse("1 +", &COLS).is_err());
        assert!(Expr::parse("1 2", &COLS).is_err());
        assert!(Expr::parse("1 $ 2", &COLS).is_err());
        assert!(
            Expr::parse("foo(1)", &COLS)
                .unwrap_err()
                .0
                .contains("unknown function")
        );
    }
}
