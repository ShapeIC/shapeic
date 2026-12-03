//! Compiled evaluation of single MNA expressions.
use std::collections::BTreeSet;
use std::error::Error;
use std::fmt;

use crate::expr::{CompiledExpr, Expr};

/// A compiled real-valued expression with a fixed parameter order.
#[derive(Clone, Debug)]
pub struct PreparedRealEvaluator {
    parameter_names: Vec<String>,
    expression: CompiledExpr,
}

/// Errors returned while preparing or evaluating a [`PreparedRealEvaluator`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PreparedEvaluationError {
    /// The requested parameters do not match the expression's symbols.
    ParameterMismatch {
        /// Symbols found in the expression, sorted by name.
        expected: Vec<String>,
        /// Parameter order given by the caller.
        actual: Vec<String>,
    },
    /// The number of values does not match the number of parameters.
    InvalidParameterCount {
        /// Number of prepared parameters.
        expected: usize,
        /// Number of values received.
        actual: usize,
    },
}

impl PreparedRealEvaluator {
    /// Compiles `expression` using the exact input order in `parameter_order`.
    ///
    /// The requested names must match all free symbols in the expression exactly.
    pub fn new(
        expression: &Expr,
        parameter_order: &[&str],
    ) -> Result<Self, PreparedEvaluationError> {
        let expected_set = expression.symbols();
        let actual = parameter_order
            .iter()
            .map(|parameter| (*parameter).to_owned())
            .collect::<Vec<_>>();
        let actual_set = actual.iter().cloned().collect::<BTreeSet<_>>();
        if actual.len() != actual_set.len() || actual_set != expected_set {
            return Err(PreparedEvaluationError::ParameterMismatch {
                expected: expected_set.into_iter().collect(),
                actual,
            });
        }

        Ok(Self {
            parameter_names: actual,
            expression: expression
                .compile(parameter_order)
                .expect("validated parameters must cover every symbol"),
        })
    }

    /// Returns the parameter names in evaluation order.
    pub fn parameter_names(&self) -> &[String] {
        &self.parameter_names
    }

    /// Evaluates the prepared expression for `values` in parameter order.
    pub fn evaluate(&mut self, values: &[f64]) -> Result<f64, PreparedEvaluationError> {
        if values.len() != self.parameter_names.len() {
            return Err(PreparedEvaluationError::InvalidParameterCount {
                expected: self.parameter_names.len(),
                actual: values.len(),
            });
        }
        Ok(self.expression.evaluate(values))
    }
}

impl fmt::Display for PreparedEvaluationError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ParameterMismatch { expected, actual } => write!(
                formatter,
                "expression parameters {expected:?} do not match requested order {actual:?}"
            ),
            Self::InvalidParameterCount { expected, actual } => {
                write!(
                    formatter,
                    "expected {expected} parameter values, received {actual}"
                )
            }
        }
    }
}

impl Error for PreparedEvaluationError {}

#[cfg(test)]
mod tests {
    use super::{PreparedEvaluationError, PreparedRealEvaluator};
    use crate::expr::Expr;

    fn parse(source: &str) -> Expr {
        Expr::parse(source).unwrap()
    }

    #[test]
    fn evaluates_parameters_in_the_requested_order() {
        let expression = parse("a*b+c");
        let mut evaluator =
            PreparedRealEvaluator::new(&expression, &["c", "a", "b"]).expect("should prepare");

        assert_eq!(evaluator.parameter_names(), ["c", "a", "b"]);
        assert_eq!(evaluator.evaluate(&[1.0, 2.0, 3.0]).unwrap(), 7.0);
    }

    #[test]
    fn reuses_the_evaluator_with_new_values() {
        let expression = parse("a*b+c");
        let mut evaluator =
            PreparedRealEvaluator::new(&expression, &["c", "a", "b"]).expect("should prepare");

        assert_eq!(evaluator.evaluate(&[1.0, 2.0, 3.0]).unwrap(), 7.0);
        assert_eq!(evaluator.evaluate(&[4.0, 5.0, 6.0]).unwrap(), 34.0);
    }

    #[test]
    fn rejects_missing_extra_and_duplicate_parameters() {
        let expression = parse("a*b+c");

        for parameters in [
            &["a", "b"][..],
            &["a", "b", "c", "d"][..],
            &["a", "b", "b"][..],
        ] {
            assert!(matches!(
                PreparedRealEvaluator::new(&expression, parameters),
                Err(PreparedEvaluationError::ParameterMismatch { .. })
            ));
        }
    }

    #[test]
    fn rejects_an_incorrect_value_count() {
        let expression = parse("a*b+c");
        let mut evaluator =
            PreparedRealEvaluator::new(&expression, &["a", "b", "c"]).expect("should prepare");

        assert_eq!(
            evaluator.evaluate(&[1.0, 2.0]),
            Err(PreparedEvaluationError::InvalidParameterCount {
                expected: 3,
                actual: 2,
            })
        );
    }
}
