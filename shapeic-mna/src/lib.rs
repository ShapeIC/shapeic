#![warn(missing_docs)]
//! Modified nodal analysis utilities for ShapeIC.
//!
//! This crate provides parameterized and numerical MNA construction, SPICE
//! preprocessing, circuit evaluation, and utilities for inspecting generated
//! MNA systems.
//!
//! Matrix entries are polynomial [`expr::Expr`] values; numerical analysis
//! does not need a computer-algebra system. The optional `symbolic` feature
//! adds closed-form solutions through Symbolica ([`mna::mna_solve`]).

/// Compiled evaluation of single MNA expressions.
pub mod evaluation;
/// Polynomial expressions and matrices for MNA entries.
pub mod expr;
/// High-level modified nodal analysis construction and physical-model stamping.
pub mod mna;
/// Numerical evaluation and AC solution of prepared MNA systems.
pub mod numeric;
/// SPICE netlist preprocessing and node mapping.
pub mod spice2cir;
/// Parameterized modified nodal analysis construction from SPICE-like netlists.
pub mod symmna;
