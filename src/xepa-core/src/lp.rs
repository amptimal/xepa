//! LP/MIP problem representation for the Xepa solver.
//!
//! [`LpProblem`] is the canonical in-memory representation of a linear (or
//! mixed-integer linear) optimization problem in the standard form:
//!
//! ```text
//!   min/max  c^T x + offset
//!   s.t.     row_lower <= A * x <= row_upper
//!            col_lower <=   x   <= col_upper
//!            x_j in Z   for j in integer_set
//! ```
//!
//! Conversion from the MPS parse result is provided via `from_parsed_mps`.

use crate::mps::{ParsedMps, RowType};
use crate::sparse::CscMatrix;
use std::fmt;

// ---------------------------------------------------------------------------
// Enums
// ---------------------------------------------------------------------------

/// Optimization direction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ObjSense {
    /// Minimize the objective function.
    Minimize,
    /// Maximize the objective function.
    Maximize,
}

impl fmt::Display for ObjSense {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ObjSense::Minimize => write!(f, "minimize"),
            ObjSense::Maximize => write!(f, "maximize"),
        }
    }
}

/// Integrality type for a variable.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Integrality {
    /// Continuous variable (default).
    Continuous,
    /// General integer variable.
    Integer,
    /// Binary variable (0 or 1).
    Binary,
}

impl fmt::Display for Integrality {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Integrality::Continuous => write!(f, "continuous"),
            Integrality::Integer => write!(f, "integer"),
            Integrality::Binary => write!(f, "binary"),
        }
    }
}

// ---------------------------------------------------------------------------
// LpProblem
// ---------------------------------------------------------------------------

/// A linear (or mixed-integer linear) optimization problem.
///
/// This is the primary problem representation consumed by all Xepa solver
/// backends (IPM, simplex, MIP branch-and-bound, GPU solvers).
#[derive(Debug, Clone)]
pub struct LpProblem {
    /// Human-readable problem name (typically from MPS file header).
    pub name: String,

    /// Number of constraints (rows of `A`).
    pub num_rows: usize,
    /// Number of variables (columns of `A`).
    pub num_cols: usize,

    /// Constraint matrix `A` in Compressed Sparse Column format.
    pub a_matrix: CscMatrix,

    /// Objective coefficients `c` (length `num_cols`).
    pub cost: Vec<f64>,

    /// Variable lower bounds (length `num_cols`). Use `f64::NEG_INFINITY` for
    /// no lower bound.
    pub col_lower: Vec<f64>,
    /// Variable upper bounds (length `num_cols`). Use `f64::INFINITY` for no
    /// upper bound.
    pub col_upper: Vec<f64>,

    /// Constraint lower bounds (length `num_rows`). Use `f64::NEG_INFINITY`
    /// for no lower bound (i.e., `<=` constraint only).
    pub row_lower: Vec<f64>,
    /// Constraint upper bounds (length `num_rows`). Use `f64::INFINITY` for no
    /// upper bound (i.e., `>=` constraint only).
    pub row_upper: Vec<f64>,

    /// Constant offset added to the objective value.
    pub offset: f64,

    /// Optimization direction (minimize or maximize).
    pub sense: ObjSense,

    /// Variable (column) names. May be empty if names were not provided.
    pub col_names: Vec<String>,
    /// Constraint (row) names. May be empty if names were not provided.
    pub row_names: Vec<String>,

    /// Integrality type for each variable (length `num_cols`).
    pub integrality: Vec<Integrality>,
}

impl LpProblem {
    /// Whether this problem has any integer or binary variables.
    #[inline]
    pub fn is_mip(&self) -> bool {
        self.integrality
            .iter()
            .any(|&t| t != Integrality::Continuous)
    }

    /// Whether this is a pure linear program (no integer variables).
    #[inline]
    pub fn is_lp(&self) -> bool {
        !self.is_mip()
    }

    /// Number of integer (including binary) variables.
    pub fn num_integers(&self) -> usize {
        self.integrality
            .iter()
            .filter(|&&t| t != Integrality::Continuous)
            .count()
    }

    /// Number of binary variables.
    pub fn num_binaries(&self) -> usize {
        self.integrality
            .iter()
            .filter(|&&t| t == Integrality::Binary)
            .count()
    }

    /// Matrix density: `nnz / (num_rows * num_cols)`.
    ///
    /// Returns 0.0 if either dimension is zero.
    pub fn density(&self) -> f64 {
        let total = self.num_rows as f64 * self.num_cols as f64;
        if total == 0.0 {
            return 0.0;
        }
        self.a_matrix.nnz() as f64 / total
    }

    /// Human-readable summary of the problem.
    pub fn summary(&self) -> String {
        let problem_type = if self.is_lp() {
            "LP".to_string()
        } else {
            format!(
                "MIP ({} integers, {} binaries)",
                self.num_integers(),
                self.num_binaries()
            )
        };

        let density_pct = self.density() * 100.0;

        format!(
            "Problem: {}\n\
             Type: {}\n\
             Sense: {}\n\
             Rows: {}\n\
             Cols: {}\n\
             Nonzeros: {}\n\
             Density: {:.4}%\n\
             Offset: {}",
            self.name,
            problem_type,
            self.sense,
            self.num_rows,
            self.num_cols,
            self.a_matrix.nnz(),
            density_pct,
            self.offset,
        )
    }

    /// Number of free variables (lower bound = -inf, upper bound = +inf).
    pub fn num_free_vars(&self) -> usize {
        self.col_lower
            .iter()
            .zip(self.col_upper.iter())
            .filter(|&(&lo, &hi)| lo == f64::NEG_INFINITY && hi == f64::INFINITY)
            .count()
    }

    /// Number of fixed variables (lower bound == upper bound).
    pub fn num_fixed_vars(&self) -> usize {
        self.col_lower
            .iter()
            .zip(self.col_upper.iter())
            .filter(|&(&lo, &hi)| (lo - hi).abs() < 1e-12)
            .count()
    }

    /// Number of equality constraints (row_lower == row_upper).
    pub fn num_equality_rows(&self) -> usize {
        self.row_lower
            .iter()
            .zip(self.row_upper.iter())
            .filter(|&(&lo, &hi)| (lo - hi).abs() < 1e-12)
            .count()
    }

    /// Number of range constraints (finite lower and upper, but not equal).
    pub fn num_range_rows(&self) -> usize {
        self.row_lower
            .iter()
            .zip(self.row_upper.iter())
            .filter(|&(&lo, &hi)| lo.is_finite() && hi.is_finite() && (lo - hi).abs() >= 1e-12)
            .count()
    }

    /// Intersect the caller's box with each binary domain before relaxation.
    /// Comparisons preserve NaNs for validation, even for malformed input.
    pub fn intersect_binary_bounds(&mut self) {
        for ((kind, lo), hi) in self
            .integrality
            .iter()
            .zip(&mut self.col_lower)
            .zip(&mut self.col_upper)
        {
            if *kind == Integrality::Binary {
                if *lo < 0. {
                    *lo = 0.;
                }
                if *hi > 1. {
                    *hi = 1.;
                }
            }
        }
    }

    /// Validate internal consistency of the problem data.
    ///
    /// Returns `Ok(())` if valid, or an error description.
    pub fn validate(&self) -> Result<(), String> {
        if self.a_matrix.nrows != self.num_rows {
            return Err(format!(
                "A matrix nrows ({}) != num_rows ({})",
                self.a_matrix.nrows, self.num_rows
            ));
        }
        if self.a_matrix.ncols != self.num_cols {
            return Err(format!(
                "A matrix ncols ({}) != num_cols ({})",
                self.a_matrix.ncols, self.num_cols
            ));
        }
        if self.cost.len() != self.num_cols {
            return Err(format!(
                "cost length ({}) != num_cols ({})",
                self.cost.len(),
                self.num_cols
            ));
        }
        if self.col_lower.len() != self.num_cols {
            return Err(format!(
                "col_lower length ({}) != num_cols ({})",
                self.col_lower.len(),
                self.num_cols
            ));
        }
        if self.col_upper.len() != self.num_cols {
            return Err(format!(
                "col_upper length ({}) != num_cols ({})",
                self.col_upper.len(),
                self.num_cols
            ));
        }
        if self.row_lower.len() != self.num_rows {
            return Err(format!(
                "row_lower length ({}) != num_rows ({})",
                self.row_lower.len(),
                self.num_rows
            ));
        }
        if self.row_upper.len() != self.num_rows {
            return Err(format!(
                "row_upper length ({}) != num_rows ({})",
                self.row_upper.len(),
                self.num_rows
            ));
        }
        if self.integrality.len() != self.num_cols {
            return Err(format!(
                "integrality length ({}) != num_cols ({})",
                self.integrality.len(),
                self.num_cols
            ));
        }
        if !self.col_names.is_empty() && self.col_names.len() != self.num_cols {
            return Err(format!(
                "col_names length ({}) != num_cols ({})",
                self.col_names.len(),
                self.num_cols
            ));
        }
        if !self.row_names.is_empty() && self.row_names.len() != self.num_rows {
            return Err(format!(
                "row_names length ({}) != num_rows ({})",
                self.row_names.len(),
                self.num_rows
            ));
        }
        let a = &self.a_matrix;
        if a.col_ptrs.len() != self.num_cols.saturating_add(1)
            || a.col_ptrs.first() != Some(&0)
            || a.col_ptrs.last() != Some(&a.values.len())
            || !a.col_ptrs.is_sorted()
            || a.row_indices.len() != a.values.len()
            || a.row_indices.iter().any(|&i| i >= self.num_rows)
            || self.num_rows.max(self.num_cols) > u32::MAX as usize
            || a.has_duplicate_indices()
        {
            return Err("invalid CSC structure".into());
        }
        if !self.offset.is_finite() || a.values.iter().chain(&self.cost).any(|v| !v.is_finite()) {
            return Err("nonfinite objective or matrix coefficient".into());
        }
        for (&lo, &hi) in self
            .col_lower
            .iter()
            .chain(&self.row_lower)
            .zip(self.col_upper.iter().chain(&self.row_upper))
        {
            if lo.is_nan() || hi.is_nan() || lo == f64::INFINITY || hi == f64::NEG_INFINITY {
                return Err("invalid infinite or NaN endpoint".into());
            }
        }
        // A modeling tolerance cannot turn an inverted interval into a box.
        // All downstream projections require ordered endpoints.
        for j in 0..self.num_cols {
            if self.integrality[j] == Integrality::Binary
                && (self.col_lower[j] > 1. || self.col_upper[j] < 0.)
            {
                return Err(format!("variable {j}: bounds exclude the binary domain"));
            }
            if self.col_lower[j] > self.col_upper[j] {
                return Err(format!(
                    "variable {}: lower bound ({}) > upper bound ({})",
                    j, self.col_lower[j], self.col_upper[j]
                ));
            }
        }
        for i in 0..self.num_rows {
            if self.row_lower[i] > self.row_upper[i] {
                return Err(format!(
                    "constraint {}: lower bound ({}) > upper bound ({})",
                    i, self.row_lower[i], self.row_upper[i]
                ));
            }
        }
        Ok(())
    }
}

impl fmt::Display for LpProblem {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.summary())
    }
}

// ---------------------------------------------------------------------------
// Conversion from MPS parse result
// ---------------------------------------------------------------------------

impl LpProblem {
    /// Convert a parsed MPS file into an [`LpProblem`].
    ///
    /// The [`ParsedMps`] struct holds the raw sections from the MPS file. This
    /// method resolves row types into double-sided bounds (using RHS and RANGES
    /// values) and builds the CSC constraint matrix from the COO coordinate data.
    ///
    /// # Row type to bound conversion
    ///
    /// | MPS Type | Row Bounds (no RANGE)           | Row Bounds (with RANGE r)                 |
    /// |----------|---------------------------------|-------------------------------------------|
    /// | `L` (<=) | `(-inf, rhs]`                   | `[rhs - |r|, rhs]`                        |
    /// | `G` (>=) | `[rhs, +inf)`                   | `[rhs, rhs + |r|]`                        |
    /// | `E` (=)  | `[rhs, rhs]`                    | `[min(rhs, rhs+r), max(rhs, rhs+r)]` |
    /// | `N` (free)| `(-inf, +inf)`                 | `(-inf, +inf)`                            |
    ///
    /// Respect OBJSENSE when present, otherwise minimize.
    pub fn from_parsed_mps(mps: &ParsedMps) -> Self {
        Self::build_mps(std::borrow::Cow::Borrowed(mps))
    }

    /// Transfer names, costs and bounds without duplicating large MPS models.
    pub fn from_owned_mps(mps: ParsedMps) -> Self {
        Self::build_mps(std::borrow::Cow::Owned(mps))
    }

    fn build_mps(mut mps: std::borrow::Cow<'_, ParsedMps>) -> Self {
        let num_rows = mps.num_rows;
        let num_cols = mps.num_cols;

        // --- Build row bounds from row types, RHS, and RANGES ---
        let mut row_lower = vec![f64::NEG_INFINITY; num_rows];
        let mut row_upper = vec![f64::INFINITY; num_rows];

        for i in 0..num_rows {
            let rhs = if i < mps.rhs.len() { mps.rhs[i] } else { 0.0 };
            let range = if i < mps.ranges.len() {
                mps.ranges[i]
            } else {
                0.0
            };

            match mps.row_types[i] {
                RowType::Objective => {
                    // Free row (additional N rows stored as constraints)
                    row_lower[i] = f64::NEG_INFINITY;
                    row_upper[i] = f64::INFINITY;
                }
                RowType::Le => {
                    // a_i^T x <= rhs
                    row_upper[i] = rhs;
                    row_lower[i] = if range != 0.0 {
                        rhs - range.abs()
                    } else {
                        f64::NEG_INFINITY
                    };
                }
                RowType::Ge => {
                    // a_i^T x >= rhs
                    row_lower[i] = rhs;
                    row_upper[i] = if range != 0.0 {
                        rhs + range.abs()
                    } else {
                        f64::INFINITY
                    };
                }
                RowType::Eq => {
                    // A signed E range extends one side of the equality.
                    row_lower[i] = rhs + range.min(0.);
                    row_upper[i] = rhs + range.max(0.);
                }
            }
        }

        // --- Build constraint matrix from COO data ---
        let a_matrix = match &mut mps {
            std::borrow::Cow::Owned(p) => CscMatrix::from_owned_coo(
                std::mem::take(&mut p.row_indices),
                std::mem::take(&mut p.col_indices),
                std::mem::take(&mut p.values),
                num_rows,
                num_cols,
            ),
            std::borrow::Cow::Borrowed(p) => CscMatrix::from_coo(
                &p.row_indices,
                &p.col_indices,
                &p.values,
                num_rows,
                num_cols,
            ),
        };

        // --- Map col_integer (bool) to Integrality enum ---
        // Detect binary variables: integer with bounds [0, 1].
        let integrality: Vec<Integrality> = mps
            .col_integer
            .iter()
            .enumerate()
            .map(|(j, &is_int)| {
                if !is_int {
                    Integrality::Continuous
                } else if mps.col_lower[j] == 0.0 && mps.col_upper[j] == 1.0 {
                    Integrality::Binary
                } else {
                    Integrality::Integer
                }
            })
            .collect();

        // --- Objective sense defaults to minimize ---
        // MPS format does not encode direction. Callers should override if
        // an OBJSENSE MAX directive was present.
        let sense = if mps.maximize {
            ObjSense::Maximize
        } else {
            ObjSense::Minimize
        };

        let offset = mps.obj_offset;
        let (name, cost, col_lower, col_upper, col_names, row_names) = match mps {
            std::borrow::Cow::Borrowed(p) => (
                p.name.clone(),
                p.obj_coeffs.clone(),
                p.col_lower.clone(),
                p.col_upper.clone(),
                p.col_names.clone(),
                p.row_names.clone(),
            ),
            std::borrow::Cow::Owned(p) => (
                p.name,
                p.obj_coeffs,
                p.col_lower,
                p.col_upper,
                p.col_names,
                p.row_names,
            ),
        };
        Self {
            name,
            num_rows,
            num_cols,
            a_matrix,
            cost,
            col_lower,
            col_upper,
            row_lower,
            row_upper,
            offset,
            sense,
            col_names,
            row_names,
            integrality,
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a small LP for testing:
    ///
    ///   min  x0 + 2*x1
    ///   s.t. x0 + x1 <= 10
    ///        x0       >= 1
    ///               x1 >= 2
    ///        x0, x1 >= 0
    fn sample_lp() -> LpProblem {
        let rows = vec![0, 0, 1, 2];
        let cols = vec![0, 1, 0, 1];
        let vals = vec![1.0, 1.0, 1.0, 1.0];
        let a_matrix = CscMatrix::from_coo(&rows, &cols, &vals, 3, 2);

        LpProblem {
            name: "test_lp".to_string(),
            num_rows: 3,
            num_cols: 2,
            a_matrix,
            cost: vec![1.0, 2.0],
            col_lower: vec![0.0, 0.0],
            col_upper: vec![f64::INFINITY, f64::INFINITY],
            row_lower: vec![f64::NEG_INFINITY, 1.0, 2.0],
            row_upper: vec![10.0, f64::INFINITY, f64::INFINITY],
            offset: 0.0,
            sense: ObjSense::Minimize,
            col_names: vec!["x0".to_string(), "x1".to_string()],
            row_names: vec!["c0".to_string(), "c1".to_string(), "c2".to_string()],
            integrality: vec![Integrality::Continuous, Integrality::Continuous],
        }
    }

    /// Build a small MIP for testing.
    fn sample_mip() -> LpProblem {
        let mut lp = sample_lp();
        lp.name = "test_mip".to_string();
        lp.integrality = vec![Integrality::Integer, Integrality::Binary];
        lp.col_upper[1] = 1.0; // binary
        lp
    }

    #[test]
    fn lp_classification() {
        let lp = sample_lp();
        assert!(lp.is_lp());
        assert!(!lp.is_mip());
        assert_eq!(lp.num_integers(), 0);
        assert_eq!(lp.num_binaries(), 0);
    }

    #[test]
    fn mip_classification() {
        let mip = sample_mip();
        assert!(!mip.is_lp());
        assert!(mip.is_mip());
        assert_eq!(mip.num_integers(), 2); // Integer + Binary are both counted
        assert_eq!(mip.num_binaries(), 1);
    }

    #[test]
    fn density_calculation() {
        let lp = sample_lp();
        // 4 nonzeros in a 3x2 matrix = 4/6 = 0.6667
        let d = lp.density();
        assert!((d - 4.0 / 6.0).abs() < 1e-12);
    }

    #[test]
    fn density_empty() {
        let lp = LpProblem {
            name: "empty".to_string(),
            num_rows: 0,
            num_cols: 0,
            a_matrix: CscMatrix::empty(0, 0),
            cost: vec![],
            col_lower: vec![],
            col_upper: vec![],
            row_lower: vec![],
            row_upper: vec![],
            offset: 0.0,
            sense: ObjSense::Minimize,
            col_names: vec![],
            row_names: vec![],
            integrality: vec![],
        };
        assert_eq!(lp.density(), 0.0);
    }

    #[test]
    fn summary_output() {
        let lp = sample_lp();
        let s = lp.summary();
        assert!(s.contains("test_lp"));
        assert!(s.contains("LP"));
        assert!(s.contains("minimize"));
        assert!(s.contains("Rows: 3"));
        assert!(s.contains("Cols: 2"));
        assert!(s.contains("Nonzeros: 4"));

        let mip = sample_mip();
        let s = mip.summary();
        assert!(s.contains("MIP"));
        assert!(s.contains("2 integers"));
        assert!(s.contains("1 binaries"));
    }

    #[test]
    fn validate_good_problem() {
        let lp = sample_lp();
        assert!(lp.validate().is_ok());
    }

    #[test]
    fn validate_bad_cost_length() {
        let mut lp = sample_lp();
        lp.cost.push(999.0); // wrong length
        assert!(lp.validate().is_err());
    }

    #[test]
    fn validate_bad_bounds() {
        let mut lp = sample_lp();
        lp.col_lower[0] = 100.0;
        lp.col_upper[0] = 1.0; // lower > upper
        assert!(lp.validate().is_err());
    }

    #[test]
    fn var_counts() {
        let lp = sample_lp();
        assert_eq!(lp.num_free_vars(), 0);
        assert_eq!(lp.num_fixed_vars(), 0);

        // Add a free variable test
        let mut lp2 = sample_lp();
        lp2.col_lower[0] = f64::NEG_INFINITY;
        lp2.col_upper[0] = f64::INFINITY;
        assert_eq!(lp2.num_free_vars(), 1);

        // Add a fixed variable test
        let mut lp3 = sample_lp();
        lp3.col_lower[1] = 5.0;
        lp3.col_upper[1] = 5.0;
        assert_eq!(lp3.num_fixed_vars(), 1);
    }

    #[test]
    fn row_classification() {
        let lp = sample_lp();
        // row 0: -inf <= ... <= 10 (upper only)
        // row 1: 1 <= ... <= inf (lower only)
        // row 2: 2 <= ... <= inf (lower only)
        assert_eq!(lp.num_equality_rows(), 0);
        assert_eq!(lp.num_range_rows(), 0);

        // Make row 0 an equality
        let mut lp2 = sample_lp();
        lp2.row_lower[0] = 10.0;
        assert_eq!(lp2.num_equality_rows(), 1);

        // Make row 1 a range
        let mut lp3 = sample_lp();
        lp3.row_upper[1] = 5.0; // 1 <= ... <= 5
        assert_eq!(lp3.num_range_rows(), 1);
    }

    #[test]
    fn display_trait() {
        let lp = sample_lp();
        let s = format!("{lp}");
        assert!(s.contains("test_lp"));
        assert!(s.contains("LP"));
    }

    #[test]
    fn obj_sense_display() {
        assert_eq!(format!("{}", ObjSense::Minimize), "minimize");
        assert_eq!(format!("{}", ObjSense::Maximize), "maximize");
    }

    #[test]
    fn integrality_display() {
        assert_eq!(format!("{}", Integrality::Continuous), "continuous");
        assert_eq!(format!("{}", Integrality::Integer), "integer");
        assert_eq!(format!("{}", Integrality::Binary), "binary");
    }

    // --- from_parsed_mps integration tests ---

    #[test]
    fn from_parsed_mps_lp() {
        use crate::mps::parse_mps_str;

        let mps_str = "\
NAME          from_mps_test
ROWS
 N  obj
 L  c1
 G  c2
 E  c3
COLUMNS
    x1  obj  1.0  c1  2.0
    x1  c2   3.0  c3  1.0
    x2  obj  4.0  c1  1.0
    x2  c2   1.0  c3  2.0
RHS
    rhs  c1  10.0  c2  6.0
    rhs  c3  5.0
BOUNDS
 UP  bnd  x1  5.0
ENDATA
";
        let parsed = parse_mps_str(mps_str).unwrap();
        let lp = LpProblem::from_parsed_mps(&parsed);
        let owned = LpProblem::from_owned_mps(parsed.clone());
        assert_eq!(owned.col_names, lp.col_names);
        assert_eq!(owned.row_names, lp.row_names);
        assert_eq!(owned.col_lower, lp.col_lower);
        assert_eq!(owned.col_upper, lp.col_upper);
        assert_eq!(owned.cost, lp.cost);
        assert_eq!(owned.a_matrix.values, lp.a_matrix.values);

        assert_eq!(lp.name, "from_mps_test");
        assert_eq!(lp.num_rows, 3);
        assert_eq!(lp.num_cols, 2);
        assert!(lp.is_lp());
        assert!(lp.validate().is_ok());

        // Row bounds: c1 is L (<=10), c2 is G (>=6), c3 is E (=5)
        assert_eq!(lp.row_lower[0], f64::NEG_INFINITY); // c1 lower
        assert_eq!(lp.row_upper[0], 10.0); // c1 upper
        assert_eq!(lp.row_lower[1], 6.0); // c2 lower
        assert_eq!(lp.row_upper[1], f64::INFINITY); // c2 upper
        assert_eq!(lp.row_lower[2], 5.0); // c3 lower
        assert_eq!(lp.row_upper[2], 5.0); // c3 upper (equality)

        // Col bounds: x1 [0, 5], x2 [0, inf)
        assert_eq!(lp.col_lower[0], 0.0);
        assert_eq!(lp.col_upper[0], 5.0);
        assert_eq!(lp.col_lower[1], 0.0);
        assert_eq!(lp.col_upper[1], f64::INFINITY);

        // Objective
        assert_eq!(lp.cost, vec![1.0, 4.0]);
        assert_eq!(lp.sense, ObjSense::Minimize);

        // Matrix
        assert_eq!(lp.a_matrix.nnz(), 6);

        // Verify matvec: A * [1, 1] should give [2+1, 3+1, 1+2] = [3, 4, 3]
        let mut y = vec![0.0; 3];
        lp.a_matrix.matvec(&[1.0, 1.0], &mut y);
        assert_eq!(y, vec![3.0, 4.0, 3.0]);
    }

    #[test]
    fn from_parsed_mps_mip() {
        use crate::mps::parse_mps_str;

        let mps_str = "\
NAME          mip_test
ROWS
 N  cost
 L  supply
COLUMNS
    INT1      'MARKER'                 'INTORG'
    y1  cost     1.0  supply   1.0
    INT1END   'MARKER'                 'INTEND'
    x1  cost     2.5  supply   3.0
RHS
    rhs  supply  10.0
BOUNDS
 BV  bnd  y1
 LO  bnd  x1  0.0
 UP  bnd  x1  100.0
ENDATA
";
        let parsed = parse_mps_str(mps_str).unwrap();
        let lp = LpProblem::from_parsed_mps(&parsed);

        assert!(lp.is_mip());
        assert_eq!(lp.num_integers(), 1); // y1 is binary
        assert_eq!(lp.num_binaries(), 1); // y1 has bounds [0,1]
        assert_eq!(lp.integrality[0], Integrality::Binary);
        assert_eq!(lp.integrality[1], Integrality::Continuous);
        assert!(lp.validate().is_ok());
    }

    #[test]
    fn from_parsed_mps_with_ranges() {
        use crate::mps::parse_mps_str;

        let mps_str = "\
NAME          range_test
ROWS
 N  obj
 L  r1
 G  r2
COLUMNS
    x1  obj  1.0  r1  2.0
    x1  r2   1.0
RHS
    rhs  r1  10.0  r2  5.0
RANGES
    rng  r1  3.0   r2  4.0
BOUNDS
 FR  bnd  x1
ENDATA
";
        let parsed = parse_mps_str(mps_str).unwrap();
        let lp = LpProblem::from_parsed_mps(&parsed);

        // r1 is L with rhs=10, range=3 => [10-3, 10] = [7, 10]
        assert_eq!(lp.row_lower[0], 7.0);
        assert_eq!(lp.row_upper[0], 10.0);

        // r2 is G with rhs=5, range=4 => [5, 5+4] = [5, 9]
        assert_eq!(lp.row_lower[1], 5.0);
        assert_eq!(lp.row_upper[1], 9.0);

        assert_eq!(lp.num_range_rows(), 2);
        assert!(lp.validate().is_ok());
    }
}
