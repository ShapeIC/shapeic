//! Polynomial expressions for MNA matrix entries.
//!
//! MNA stamps only ever add, subtract, negate, and multiply element values, and
//! take reciprocals of single element values (`1/R`). Every matrix entry is
//! therefore a sparse Laurent polynomial: a sum of terms
//! `coefficient * x1^k1 * x2^k2 * ...` with real coefficients and integer
//! (possibly negative) exponents. [`Expr`] stores exactly that canonical form,
//! which makes equality, grouping by powers of `s`, and fast compiled
//! evaluation straightforward without a computer-algebra system.
//!
//! Closed-form symbolic solutions of a whole MNA system are available through
//! the optional `symbolic` feature (see `mna::mna_solve`).
use std::collections::btree_map::Entry;
use std::collections::{BTreeMap, BTreeSet};
use std::error::Error;
use std::fmt;
use std::ops::{Add, AddAssign, Index, IndexMut, Mul, Neg, Sub, SubAssign};
use std::str::FromStr;

/// A product of symbols raised to non-zero integer powers, sorted by name.
#[derive(Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct Monomial(Vec<(String, i32)>);

impl Monomial {
    fn symbol(name: &str) -> Self {
        Self(vec![(name.to_owned(), 1)])
    }

    fn mul(&self, other: &Self) -> Self {
        let mut factors = BTreeMap::new();
        for (name, power) in self.0.iter().chain(&other.0) {
            *factors.entry(name.clone()).or_insert(0) += power;
        }
        Self(factors.into_iter().filter(|(_, power)| *power != 0).collect())
    }

    fn pow(&self, exponent: i32) -> Self {
        if exponent == 0 {
            return Self::default();
        }
        Self(
            self.0
                .iter()
                .map(|(name, power)| (name.clone(), power * exponent))
                .collect(),
        )
    }

    fn power_of(&self, symbol: &str) -> i32 {
        self.0
            .iter()
            .find_map(|(name, power)| (name == symbol).then_some(*power))
            .unwrap_or(0)
    }

    fn without(&self, symbol: &str) -> Self {
        Self(self.0.iter().filter(|(name, _)| name != symbol).cloned().collect())
    }
}

/// A sparse Laurent polynomial with real coefficients.
///
/// Terms whose coefficient becomes exactly zero are removed, so the zero
/// expression has no terms and structurally equal expressions compare equal.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Expr {
    terms: BTreeMap<Monomial, f64>,
}

impl Expr {
    /// The zero expression.
    pub fn zero() -> Self {
        Self::default()
    }

    /// A constant expression.
    pub fn num(value: f64) -> Self {
        let mut expression = Self::zero();
        expression.add_term(Monomial::default(), value);
        expression
    }

    /// A single symbol, such as `r_gds_xdp` or the Laplace variable `s`.
    pub fn symbol(name: &str) -> Self {
        let mut expression = Self::zero();
        expression.add_term(Monomial::symbol(name), 1.0);
        expression
    }

    /// Parses an element value such as `1000`, `1.5e-12`, `g_gm_xdp`, or
    /// `2*a/b`.
    ///
    /// Supported are numbers, identifiers, `+`, `-`, `*`, `/` by a single
    /// term, integer powers `^k`, and parentheses. Division by a sum and
    /// function calls are rejected because they leave the polynomial form.
    pub fn parse(source: &str) -> Result<Self, ExprParseError> {
        Parser::new(source).parse()
    }

    /// Returns `true` if the expression has no terms.
    pub fn is_zero(&self) -> bool {
        self.terms.is_empty()
    }

    /// Returns the value of a constant expression, or `None` if it contains
    /// symbols.
    pub fn as_constant(&self) -> Option<f64> {
        match self.terms.len() {
            0 => Some(0.0),
            1 => self
                .terms
                .iter()
                .next()
                .and_then(|(monomial, coefficient)| monomial.0.is_empty().then_some(*coefficient)),
            _ => None,
        }
    }

    /// Returns the reciprocal of a single-term expression.
    ///
    /// Returns `None` for zero and for sums, whose reciprocal is not a
    /// polynomial.
    pub fn recip(&self) -> Option<Self> {
        let mut terms = self.terms.iter();
        let (monomial, coefficient) = terms.next()?;
        if terms.next().is_some() {
            return None;
        }
        let mut expression = Self::zero();
        expression.add_term(monomial.pow(-1), 1.0 / coefficient);
        Some(expression)
    }

    /// Raises the expression to an integer power.
    ///
    /// Negative powers are only defined for single-term expressions.
    pub fn powi(&self, exponent: i32) -> Option<Self> {
        let base = if exponent < 0 { self.recip()? } else { self.clone() };
        let mut result = Self::num(1.0);
        for _ in 0..exponent.unsigned_abs() {
            result = &result * &base;
        }
        Some(result)
    }

    /// Returns all symbol names in the expression.
    pub fn symbols(&self) -> BTreeSet<String> {
        self.terms
            .keys()
            .flat_map(|monomial| monomial.0.iter().map(|(name, _)| name.clone()))
            .collect()
    }

    /// Returns `true` if `symbol` appears in any term.
    pub fn contains_symbol(&self, symbol: &str) -> bool {
        self.terms.keys().any(|monomial| monomial.power_of(symbol) != 0)
    }

    /// Groups the expression by powers of `symbol`.
    ///
    /// The result maps each power `k` to the coefficient expression `c_k`
    /// (free of `symbol`) such that `self = sum_k c_k * symbol^k`.
    pub fn coefficients_of(&self, symbol: &str) -> BTreeMap<i32, Self> {
        let mut groups = BTreeMap::<i32, Self>::new();
        for (monomial, coefficient) in &self.terms {
            groups
                .entry(monomial.power_of(symbol))
                .or_default()
                .add_term(monomial.without(symbol), *coefficient);
        }
        groups.retain(|_, expression| !expression.is_zero());
        groups
    }

    /// Evaluates the expression with values supplied by `value_of`.
    ///
    /// Returns `None` if `value_of` has no value for a symbol.
    pub fn evaluate(&self, mut value_of: impl FnMut(&str) -> Option<f64>) -> Option<f64> {
        let mut sum = 0.0;
        for (monomial, coefficient) in &self.terms {
            let mut product = *coefficient;
            for (name, power) in &monomial.0 {
                product *= value_of(name)?.powi(*power);
            }
            sum += product;
        }
        Some(sum)
    }

    /// Compiles the expression for repeated evaluation with values ordered as
    /// in `parameter_order`.
    ///
    /// Returns the name of the first symbol missing from `parameter_order`.
    pub fn compile(&self, parameter_order: &[&str]) -> Result<CompiledExpr, String> {
        let index_of = parameter_order
            .iter()
            .enumerate()
            .map(|(index, name)| (*name, index))
            .collect::<BTreeMap<_, _>>();
        let terms = self
            .terms
            .iter()
            .map(|(monomial, coefficient)| {
                let factors = monomial
                    .0
                    .iter()
                    .map(|(name, power)| {
                        index_of
                            .get(name.as_str())
                            .map(|index| (*index, *power))
                            .ok_or_else(|| name.clone())
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                Ok((*coefficient, factors))
            })
            .collect::<Result<Vec<_>, String>>()?;
        Ok(CompiledExpr { terms })
    }

    fn add_term(&mut self, monomial: Monomial, coefficient: f64) {
        if coefficient == 0.0 {
            return;
        }
        match self.terms.entry(monomial) {
            Entry::Vacant(entry) => {
                entry.insert(coefficient);
            }
            Entry::Occupied(mut entry) => {
                *entry.get_mut() += coefficient;
                if *entry.get() == 0.0 {
                    entry.remove();
                }
            }
        }
    }

    fn add_scaled(&mut self, other: &Self, scale: f64) {
        for (monomial, coefficient) in &other.terms {
            self.add_term(monomial.clone(), coefficient * scale);
        }
    }
}

/// An [`Expr`] compiled against a fixed parameter order.
#[derive(Clone, Debug, PartialEq)]
pub struct CompiledExpr {
    terms: Vec<(f64, Vec<(usize, i32)>)>,
}

impl CompiledExpr {
    /// Evaluates the expression. `values` must follow the compile order.
    pub fn evaluate(&self, values: &[f64]) -> f64 {
        self.terms
            .iter()
            .map(|(coefficient, factors)| {
                factors
                    .iter()
                    .fold(*coefficient, |product, (index, power)| {
                        product * values[*index].powi(*power)
                    })
            })
            .sum()
    }
}

impl FromStr for Expr {
    type Err = ExprParseError;

    fn from_str(source: &str) -> Result<Self, Self::Err> {
        Self::parse(source)
    }
}

impl From<f64> for Expr {
    fn from(value: f64) -> Self {
        Self::num(value)
    }
}

impl Neg for &Expr {
    type Output = Expr;

    fn neg(self) -> Expr {
        let mut result = Expr::zero();
        result.add_scaled(self, -1.0);
        result
    }
}

impl Neg for Expr {
    type Output = Expr;

    fn neg(self) -> Expr {
        -&self
    }
}

impl AddAssign<&Expr> for Expr {
    fn add_assign(&mut self, other: &Expr) {
        self.add_scaled(other, 1.0);
    }
}

impl AddAssign<Expr> for Expr {
    fn add_assign(&mut self, other: Expr) {
        *self += &other;
    }
}

impl SubAssign<&Expr> for Expr {
    fn sub_assign(&mut self, other: &Expr) {
        self.add_scaled(other, -1.0);
    }
}

impl SubAssign<Expr> for Expr {
    fn sub_assign(&mut self, other: Expr) {
        *self -= &other;
    }
}

impl Mul<&Expr> for &Expr {
    type Output = Expr;

    fn mul(self, other: &Expr) -> Expr {
        let mut result = Expr::zero();
        for (left_monomial, left) in &self.terms {
            for (right_monomial, right) in &other.terms {
                result.add_term(left_monomial.mul(right_monomial), left * right);
            }
        }
        result
    }
}

macro_rules! forward_binary {
    ($trait:ident, $method:ident, $assign:tt) => {
        impl $trait<&Expr> for &Expr {
            type Output = Expr;

            fn $method(self, other: &Expr) -> Expr {
                let mut result = self.clone();
                result $assign other;
                result
            }
        }
    };
}

forward_binary!(Add, add, +=);
forward_binary!(Sub, sub, -=);

macro_rules! forward_owned {
    ($trait:ident, $method:ident) => {
        impl $trait<Expr> for Expr {
            type Output = Expr;

            fn $method(self, other: Expr) -> Expr {
                (&self).$method(&other)
            }
        }

        impl $trait<&Expr> for Expr {
            type Output = Expr;

            fn $method(self, other: &Expr) -> Expr {
                (&self).$method(other)
            }
        }

        impl $trait<Expr> for &Expr {
            type Output = Expr;

            fn $method(self, other: Expr) -> Expr {
                self.$method(&other)
            }
        }
    };
}

forward_owned!(Add, add);
forward_owned!(Sub, sub);
forward_owned!(Mul, mul);

impl fmt::Display for Expr {
    /// Writes the expression in a form that Symbolica and [`Expr::parse`]
    /// both accept, e.g. `2*r^(-1) - s*c`.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.terms.is_empty() {
            return formatter.write_str("0");
        }
        for (index, (monomial, coefficient)) in self.terms.iter().enumerate() {
            let magnitude = coefficient.abs();
            if index == 0 {
                if *coefficient < 0.0 {
                    formatter.write_str("-")?;
                }
            } else if *coefficient < 0.0 {
                formatter.write_str(" - ")?;
            } else {
                formatter.write_str(" + ")?;
            }
            let mut first_factor = true;
            if magnitude != 1.0 || monomial.0.is_empty() {
                write_number(formatter, magnitude)?;
                first_factor = false;
            }
            for (name, power) in &monomial.0 {
                if !first_factor {
                    formatter.write_str("*")?;
                }
                first_factor = false;
                match *power {
                    1 => write!(formatter, "{name}")?,
                    power if power < 0 => write!(formatter, "{name}^({power})")?,
                    power => write!(formatter, "{name}^{power}")?,
                }
            }
        }
        Ok(())
    }
}

fn write_number(formatter: &mut fmt::Formatter<'_>, value: f64) -> fmt::Result {
    if value.fract() == 0.0 && value.abs() < 1.0e15 {
        write!(formatter, "{value:.0}")
    } else {
        write!(formatter, "{value:e}")
    }
}

/// Error returned when an element value cannot be parsed into an [`Expr`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExprParseError {
    /// The rejected source text.
    pub input: String,
    /// Description of the problem.
    pub message: String,
}

impl fmt::Display for ExprParseError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "could not parse '{}': {}", self.input, self.message)
    }
}

impl Error for ExprParseError {}

struct Parser<'a> {
    source: &'a str,
    bytes: &'a [u8],
    position: usize,
}

impl<'a> Parser<'a> {
    fn new(source: &'a str) -> Self {
        Self {
            source,
            bytes: source.as_bytes(),
            position: 0,
        }
    }

    fn parse(mut self) -> Result<Expr, ExprParseError> {
        let expression = self.sum()?;
        self.skip_whitespace();
        if self.position != self.bytes.len() {
            return Err(self.error("unexpected trailing input"));
        }
        Ok(expression)
    }

    fn error(&self, message: &str) -> ExprParseError {
        ExprParseError {
            input: self.source.to_owned(),
            message: format!("{message} at position {}", self.position),
        }
    }

    fn skip_whitespace(&mut self) {
        while self
            .bytes
            .get(self.position)
            .is_some_and(u8::is_ascii_whitespace)
        {
            self.position += 1;
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.skip_whitespace();
        self.bytes.get(self.position).copied()
    }

    fn eat(&mut self, byte: u8) -> bool {
        if self.peek() == Some(byte) {
            self.position += 1;
            true
        } else {
            false
        }
    }

    fn sum(&mut self) -> Result<Expr, ExprParseError> {
        let mut result = self.product()?;
        loop {
            if self.eat(b'+') {
                result += self.product()?;
            } else if self.eat(b'-') {
                result -= self.product()?;
            } else {
                return Ok(result);
            }
        }
    }

    fn product(&mut self) -> Result<Expr, ExprParseError> {
        let mut result = self.unary()?;
        loop {
            if self.eat(b'*') {
                result = &result * &self.unary()?;
            } else if self.eat(b'/') {
                let divisor = self.unary()?;
                let reciprocal = divisor.recip().ok_or_else(|| {
                    self.error("division by zero or by a sum is not supported")
                })?;
                result = &result * &reciprocal;
            } else {
                return Ok(result);
            }
        }
    }

    fn unary(&mut self) -> Result<Expr, ExprParseError> {
        if self.eat(b'-') {
            Ok(-self.unary()?)
        } else if self.eat(b'+') {
            self.unary()
        } else {
            self.power()
        }
    }

    fn power(&mut self) -> Result<Expr, ExprParseError> {
        let base = self.atom()?;
        if !self.eat(b'^') {
            return Ok(base);
        }
        let exponent = self.integer_exponent()?;
        base.powi(exponent)
            .ok_or_else(|| self.error("negative power of a sum or of zero is not supported"))
    }

    fn integer_exponent(&mut self) -> Result<i32, ExprParseError> {
        let parenthesized = self.eat(b'(');
        let negative = if self.eat(b'-') {
            true
        } else {
            self.eat(b'+');
            false
        };
        self.skip_whitespace();
        let start = self.position;
        while self.bytes.get(self.position).is_some_and(u8::is_ascii_digit) {
            self.position += 1;
        }
        let magnitude = self.source[start..self.position]
            .parse::<i32>()
            .map_err(|_| self.error("expected an integer exponent"))?;
        if parenthesized && !self.eat(b')') {
            return Err(self.error("expected ')'"));
        }
        Ok(if negative { -magnitude } else { magnitude })
    }

    fn atom(&mut self) -> Result<Expr, ExprParseError> {
        match self.peek() {
            Some(b'(') => {
                self.position += 1;
                let inner = self.sum()?;
                if !self.eat(b')') {
                    return Err(self.error("expected ')'"));
                }
                Ok(inner)
            }
            Some(byte) if byte.is_ascii_digit() || byte == b'.' => self.number(),
            Some(byte) if byte.is_ascii_alphabetic() || byte == b'_' => self.identifier(),
            Some(_) => Err(self.error("unexpected character")),
            None => Err(self.error("unexpected end of input")),
        }
    }

    fn number(&mut self) -> Result<Expr, ExprParseError> {
        let start = self.position;
        let digits = |parser: &mut Self| {
            while parser.bytes.get(parser.position).is_some_and(u8::is_ascii_digit) {
                parser.position += 1;
            }
        };
        digits(self);
        if self.bytes.get(self.position) == Some(&b'.') {
            self.position += 1;
            digits(self);
        }
        if matches!(self.bytes.get(self.position), Some(b'e' | b'E')) {
            let mantissa_end = self.position;
            self.position += 1;
            if matches!(self.bytes.get(self.position), Some(b'+' | b'-')) {
                self.position += 1;
            }
            let exponent_start = self.position;
            digits(self);
            if self.position == exponent_start {
                // Not an exponent (e.g. `2e` followed by an identifier).
                self.position = mantissa_end;
            }
        }
        let text = &self.source[start..self.position];
        let value = text
            .parse::<f64>()
            .ok()
            .filter(|value| value.is_finite())
            .ok_or_else(|| self.error("invalid number"))?;
        if self
            .bytes
            .get(self.position)
            .is_some_and(|byte| byte.is_ascii_alphabetic() || *byte == b'_')
        {
            return Err(self.error("unit suffixes are not supported; write an explicit exponent"));
        }
        Ok(Expr::num(value))
    }

    fn identifier(&mut self) -> Result<Expr, ExprParseError> {
        let start = self.position;
        while self
            .bytes
            .get(self.position)
            .is_some_and(|byte| byte.is_ascii_alphanumeric() || *byte == b'_')
        {
            self.position += 1;
        }
        let name = &self.source[start..self.position];
        if self.peek() == Some(b'(') {
            return Err(self.error("function calls are not supported"));
        }
        Ok(Expr::symbol(name))
    }
}

/// A dense row-major matrix of [`Expr`] entries.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ExprMatrix {
    rows: usize,
    columns: usize,
    entries: Vec<Expr>,
}

impl ExprMatrix {
    /// Creates a zero matrix.
    pub fn new(rows: usize, columns: usize) -> Self {
        Self {
            rows,
            columns,
            entries: vec![Expr::zero(); rows * columns],
        }
    }

    /// Number of rows.
    pub fn nrows(&self) -> usize {
        self.rows
    }

    /// Number of columns.
    pub fn ncols(&self) -> usize {
        self.columns
    }

    /// Iterates over the rows as slices.
    pub fn row_iter(&self) -> impl Iterator<Item = &[Expr]> {
        self.entries.chunks(self.columns.max(1)).take(self.rows)
    }

    fn offset(&self, (row, column): (usize, usize)) -> usize {
        assert!(
            row < self.rows && column < self.columns,
            "index ({row}, {column}) out of bounds for a {}x{} matrix",
            self.rows,
            self.columns
        );
        row * self.columns + column
    }
}

impl Index<(usize, usize)> for ExprMatrix {
    type Output = Expr;

    fn index(&self, index: (usize, usize)) -> &Expr {
        &self.entries[self.offset(index)]
    }
}

impl IndexMut<(usize, usize)> for ExprMatrix {
    fn index_mut(&mut self, index: (usize, usize)) -> &mut Expr {
        let offset = self.offset(index);
        &mut self.entries[offset]
    }
}

impl fmt::Display for ExprMatrix {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        for row in self.row_iter() {
            formatter.write_str("[")?;
            for (index, entry) in row.iter().enumerate() {
                if index > 0 {
                    formatter.write_str(", ")?;
                }
                write!(formatter, "{entry}")?;
            }
            formatter.write_str("]\n")?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::Expr;

    fn parse(source: &str) -> Expr {
        Expr::parse(source).unwrap_or_else(|error| panic!("{error}"))
    }

    #[test]
    fn parses_numbers_symbols_and_arithmetic() {
        assert_eq!(parse("1000").as_constant(), Some(1000.0));
        assert_eq!(parse("1.5e-12").as_constant(), Some(1.5e-12));
        assert_eq!(parse(".5").as_constant(), Some(0.5));
        assert_eq!(parse("2*a/b - a/b"), parse("a*b^(-1)"));
        assert_eq!(parse("-(a + b) + a"), -parse("b"));
        assert_eq!(parse("(a + b)^2"), parse("a^2 + 2*a*b + b^2"));
        assert_eq!(parse("a^-2"), parse("1/a^2"));
    }

    #[test]
    fn rejects_non_polynomial_and_malformed_input() {
        for source in ["1/(1+s)", "f(s)", "2.006n", "a +", "(a", "1/0", "(a+b)^-1", ""] {
            assert!(Expr::parse(source).is_err(), "{source} should be rejected");
        }
    }

    #[test]
    fn cancels_terms_to_zero() {
        let mut expression = parse("1/r");
        expression -= parse("1/r");
        assert!(expression.is_zero());
        assert_eq!(expression.to_string(), "0");
    }

    #[test]
    fn groups_by_powers_of_a_symbol() {
        let groups = parse("g + s*c + s*c2 - 3").coefficients_of("s");
        assert_eq!(groups.len(), 2);
        assert_eq!(groups[&0], parse("g - 3"));
        assert_eq!(groups[&1], parse("c + c2"));
        assert!(parse("1/s").coefficients_of("s").contains_key(&-1));
    }

    #[test]
    fn display_round_trips_through_the_parser() {
        for source in ["0", "-1", "2*r^(-1) - s*c", "1.5e-12*s + 3*a^2*b", "-a + 0.25"] {
            let expression = parse(source);
            assert_eq!(parse(&expression.to_string()), expression, "{source}");
        }
    }

    #[test]
    fn compiled_evaluation_matches_direct_evaluation() {
        let expression = parse("2*a/b + a^2 - 4");
        let compiled = expression.compile(&["b", "a"]).unwrap();
        let direct = expression
            .evaluate(|name| match name {
                "a" => Some(3.0),
                "b" => Some(2.0),
                _ => None,
            })
            .unwrap();
        assert_eq!(compiled.evaluate(&[2.0, 3.0]), direct);
        assert_eq!(direct, 8.0);
        assert_eq!(expression.compile(&["a"]), Err("b".to_owned()));
    }
}
