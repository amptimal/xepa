//! Internal problem representation for the simplex solver.
//!
//! Stores the constraint matrix A in both CSC (for FTRAN) and CSR (for BTRAN/pricing)
//! formats. The augmented system [A | I] is handled implicitly — slack columns are
//! identity columns and never stored.

use xepa_core::lp::LpProblem;

/// Internal working data for the simplex solver.
///
/// Variables 0..num_cols are original (structural) variables.
/// Variables num_cols..num_cols+num_rows are slack (logical) variables.
///
/// The constraint system is: Ax + s = 0, where s has bounds
/// [-row_upper, -row_lower] (derived from row_lower <= Ax <= row_upper).
#[derive(Clone)]
pub struct SimplexData {
    /// Number of original variables.
    pub num_cols: usize,
    /// Number of constraints (= number of slacks).
    pub num_rows: usize,
    /// Total variables = num_cols + num_rows.
    pub num_total: usize,

    pub(crate) matrix: std::sync::Arc<SimplexMatrix>,
    /// Objective coefficients for all variables (length num_total).
    /// Slacks have zero cost.
    pub cost: Vec<f64>,

    /// Lower bounds for all variables (length num_total).
    pub lower: Vec<f64>,
    /// Upper bounds for all variables (length num_total).
    pub upper: Vec<f64>,
}

impl SimplexData {
    /// Build from an LpProblem.
    pub fn from_lp(problem: &LpProblem) -> Self {
        let num_cols = problem.num_cols;
        let num_rows = problem.num_rows;
        let num_total = num_cols + num_rows;

        let matrix = SimplexMatrix::from_csc(&problem.a_matrix).expect("invalid simplex matrix");

        // Build combined cost vector (slacks have zero cost)
        let mut cost = vec![0.0; num_total];
        cost[..num_cols].copy_from_slice(&problem.cost);

        // Build bounds: original vars keep their bounds,
        // slack s_i has bounds [-row_upper[i], -row_lower[i]]
        let mut lower = vec![0.0; num_total];
        let mut upper = vec![0.0; num_total];
        lower[..num_cols].copy_from_slice(&problem.col_lower);
        upper[..num_cols].copy_from_slice(&problem.col_upper);

        for i in 0..num_rows {
            lower[num_cols + i] = -problem.row_upper[i];
            upper[num_cols + i] = -problem.row_lower[i];
        }

        Self {
            num_cols,
            num_rows,
            num_total,
            matrix: std::sync::Arc::new(matrix),
            cost,
            lower,
            upper,
        }
    }

    /// Build from raw CSC components (for direct API use).
    pub fn from_raw(
        num_rows: usize,
        num_cols: usize,
        a_col_ptrs: &[usize],
        a_row_indices: &[usize],
        a_values: &[f64],
        cost: &[f64],
        col_lower: &[f64],
        col_upper: &[f64],
        row_lower: &[f64],
        row_upper: &[f64],
    ) -> Self {
        let num_total = num_cols + num_rows;

        let matrix = SimplexMatrix::from_csc(&xepa_core::CscMatrix {
            nrows: num_rows,
            ncols: num_cols,
            col_ptrs: a_col_ptrs.to_vec(),
            row_indices: a_row_indices.to_vec(),
            values: a_values.to_vec(),
        })
        .expect("invalid raw simplex matrix");

        let mut full_cost = vec![0.0; num_total];
        full_cost[..num_cols].copy_from_slice(cost);

        let mut lower = vec![0.0; num_total];
        let mut upper = vec![0.0; num_total];
        lower[..num_cols].copy_from_slice(col_lower);
        upper[..num_cols].copy_from_slice(col_upper);

        for i in 0..num_rows {
            lower[num_cols + i] = -row_upper[i];
            upper[num_cols + i] = -row_lower[i];
        }

        Self {
            num_cols,
            num_rows,
            num_total,
            matrix: std::sync::Arc::new(matrix),
            cost: full_cost,
            lower,
            upper,
        }
    }

    /// Scatter column j of the augmented matrix [A | I] into a dense vector.
    #[inline]
    pub fn column_into(&self, j: usize, out: &mut [f64]) {
        debug_assert_eq!(out.len(), self.num_rows);
        out.fill(0.0);

        if j < self.num_cols {
            for (coordinate, coefficient) in self.column(j) {
                out[coordinate] = coefficient;
            }
        } else {
            out[j - self.num_cols] = 1.0;
        }
    }

    /// Scatter column j of the augmented matrix into a sparse vector.
    /// Returns the number of nonzeros written.
    #[inline]
    pub fn column_sparse(&self, j: usize, indices: &mut Vec<usize>, values: &mut Vec<f64>) {
        indices.clear();
        values.clear();

        if j < self.num_cols {
            for (coordinate, coefficient) in self.column(j) {
                indices.push(coordinate);
                values.push(coefficient);
            }
        } else {
            indices.push(j - self.num_cols);
            values.push(1.0);
        }
    }

    /// Compute dot product of row `i` of the augmented matrix [A | I] with a dense vector `x`.
    /// This uses the CSR representation of A for original variables, plus the identity for slacks.
    #[inline]
    pub fn row_dot(&self, i: usize, x: &[f64]) -> f64 {
        let mut sum = 0.0;
        // A portion (original variables)

        for (coordinate, coefficient) in self.row(i) {
            sum += coefficient * x[coordinate];
        }
        // Identity portion (slack variable num_cols + i)
        sum += x[self.num_cols + i];
        sum
    }

    /// Compute dot product of column `j` of the augmented matrix [A | I]
    /// with a dense row vector `v` (length num_rows).
    #[inline]
    pub fn column_dot(&self, j: usize, v: &[f64]) -> f64 {
        debug_assert_eq!(v.len(), self.num_rows);
        if j < self.num_cols {
            let mut sum = 0.0;
            for (coordinate, coefficient) in self.column(j) {
                sum += coefficient * v[coordinate];
            }
            sum
        } else {
            v[j - self.num_cols]
        }
    }

    /// Compute two dot products with the same column in one pass:
    /// `(a_j^T v1, a_j^T v2)`.
    #[inline]
    pub fn column_dot_pair(&self, j: usize, v1: &[f64], v2: &[f64]) -> (f64, f64) {
        debug_assert_eq!(v1.len(), self.num_rows);
        debug_assert_eq!(v2.len(), self.num_rows);
        if j < self.num_cols {
            let mut s1 = 0.0;
            let mut s2 = 0.0;
            for (coordinate, coefficient) in self.column(j) {
                let row = coordinate;
                let val = coefficient;
                s1 += val * v1[row];
                s2 += val * v2[row];
            }
            (s1, s2)
        } else {
            let row = j - self.num_cols;
            (v1[row], v2[row])
        }
    }

    /// Compute reduced cost `d_j = c_j - y^T a_j` without forming dense columns.
    #[inline]
    pub fn reduced_cost_from_dual(&self, j: usize, y: &[f64]) -> f64 {
        self.cost[j] - self.column_dot(j, y)
    }

    /// Row-wise PRICE: compute alpha[j] = pivot_row^T * a_j for all columns.
    ///
    /// Uses CSR representation for cache-friendly access. When pivot_row is sparse
    /// (common with hyper-sparse BTRAN), this is O(nnz_pivot_row × avg_row_nnz)
    /// instead of O(n_total × avg_col_nnz) for per-column computation.
    ///
    /// `alpha` must have length >= num_total. Output is valid for all j in 0..num_total.
    pub fn row_price(&self, pivot_row: &[f64], alpha: &mut [f64]) {
        let m = self.num_rows;
        let n = self.num_cols;
        let n_total = self.num_total;
        debug_assert!(alpha.len() >= n_total);

        // Clear output
        alpha[..n_total].fill(0.0);

        // Process structural columns via CSR (row-wise scatter)
        for i in 0..m {
            let pi = pivot_row[i];
            if pi == 0.0 {
                continue;
            }

            for (coordinate, coefficient) in self.row(i) {
                let j = coordinate;
                alpha[j] += pi * coefficient;
            }
            // Slack column: alpha[n + i] = pi (identity column)
            alpha[n + i] = pi;
        }
    }
}

/// Both sparse orientations are shared by trials and the parent.
pub type SimplexMatrix = xepa_core::matrix::DynamicSparseMatrix;

#[cfg(test)]
#[test]
fn dual_view_preserves_transpose() {
    let d = SimplexData::from_raw(
        3,
        2,
        &[0, 2, 4],
        &[0, 1, 1, 2],
        &[2., 3., 4., 5.],
        &[0.; 2],
        &[0.; 2],
        &[1.; 2],
        &[0.; 3],
        &[1.; 3],
    );
    assert_eq!(d.row(0).collect::<Vec<_>>(), [(0, 2.)]);
    assert_eq!(d.row(1).collect::<Vec<_>>(), [(0, 3.), (1, 4.)]);
    assert_eq!(d.row(2).collect::<Vec<_>>(), [(1, 5.)]);
}

impl std::ops::Deref for SimplexData {
    type Target = SimplexMatrix;
    fn deref(&self) -> &Self::Target {
        &self.matrix
    }
}
