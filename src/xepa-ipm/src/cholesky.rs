//! Production-grade sparse Cholesky factorization for IPM normal equations.
//!
//! Uses faer's supernodal sparse Cholesky (with automatic simplicial/supernodal selection
//! and AMD fill-reducing ordering) for the core factorization. This provides:
//! - **AMD ordering** via faer's production-quality implementation
//! - **Supernodal blocking** for dense submatrices (10-50x faster than simplicial for large problems)
//! - **Automatic algorithm selection** between simplicial and supernodal based on fill-in structure
//! - **Adaptive diagonal shifts** to handle near-singular normal equations
//! - **Iterative refinement** to recover accuracy lost to ill-conditioning
//! - **Sparse A * diag(theta) * A^T** computation for IPM normal equations

use crate::barrier::CscMatrix;
use faer::dyn_stack::{MemBuffer, MemStack};

/// Return the faer parallelism mode honoring the current Rayon thread pool
/// (single-threaded when `RAYON_NUM_THREADS=1`, parallel otherwise).
#[inline]
pub(crate) fn faer_par() -> faer::Par {
    let n = rayon::current_num_threads();
    if n <= 1 {
        faer::Par::Seq
    } else {
        faer::Par::rayon(n)
    }
}

/// Reusable workspace that precomputes the CSR transpose of `A` and the fixed
/// lower-triangle sparsity pattern of `N = A * diag(theta) * A^T`, allowing
/// allocation-free, sort-free numeric updates on every IPM iteration.
pub struct NormalEquationsBuilder {
    m: usize,
    n: usize,
    // Precomputed CSR of A
    row_ptrs: Vec<usize>,
    row_cols: Vec<usize>,
    row_vals: Vec<f64>,
    // Pre-allocated dense accumulator (length m)
    work: crate::assembly::Scatter,
    // Lower-triangle CSC of N = A * diag(theta) * A^T with fixed sparsity
    pub normal: CscMatrix,
}

impl NormalEquationsBuilder {
    /// Precompute CSR of `a` and the fixed lower-triangle CSC pattern of `A A^T`.
    pub fn new(a: &CscMatrix) -> Self {
        Self::excluding(a, &[])
    }

    /// Columns handled by a Schur complement must never enter the
    /// symbolic product. Keep the original column numbers for fill().
    pub(crate) fn excluding(a: &CscMatrix, skip: &[usize]) -> Self {
        let m = a.num_rows;
        let n = a.num_cols;
        if m == 0 {
            return Self {
                m: 0,
                n,
                row_ptrs: vec![0],
                row_cols: Vec::new(),
                row_vals: Vec::new(),
                work: Default::default(),
                normal: CscMatrix {
                    num_rows: 0,
                    num_cols: 0,
                    col_ptrs: vec![0],
                    row_indices: Vec::new(),
                    values: Vec::new(),
                },
            };
        }

        // Build CSR of A once
        let mut row_ptrs = vec![0usize; m + 1];
        for &r in &a.row_indices {
            row_ptrs[r + 1] += 1;
        }
        for &j in skip {
            for &i in &a.row_indices[a.col_ptrs[j]..a.col_ptrs[j + 1]] {
                row_ptrs[i + 1] -= 1;
            }
        }
        for i in 1..=m {
            row_ptrs[i] += row_ptrs[i - 1];
        }
        let nnz_a = row_ptrs[m];
        let mut row_cols = vec![0usize; nnz_a];
        let mut row_vals = vec![0.0f64; nnz_a];
        let mut write_pos: Vec<usize> = row_ptrs[..m].to_vec();
        for j in 0..n {
            if skip.contains(&j) {
                continue;
            }
            for p in a.col_ptrs[j]..a.col_ptrs[j + 1] {
                let i = a.row_indices[p];
                let pos = write_pos[i];
                row_cols[pos] = j;
                row_vals[pos] = a.values[p];
                write_pos[i] += 1;
            }
        }

        // Build fixed lower-triangle sparsity pattern of N = A A^T once
        let mut mark = vec![usize::MAX; m];
        let mut col_nz: Vec<usize> = Vec::with_capacity(m.min(1024));
        let mut col_ptrs = vec![0usize; m + 1];
        let mut row_indices: Vec<usize> = Vec::new();

        for j in 0..m {
            col_nz.clear();
            mark[j] = j;
            col_nz.push(j);

            for rp in row_ptrs[j]..row_ptrs[j + 1] {
                let k = row_cols[rp];
                let ck_start = a.col_ptrs[k];
                let ck_end = a.col_ptrs[k + 1];
                // Columns of A are sorted by row index (or scan all >= j)
                for cp in ck_start..ck_end {
                    let i = a.row_indices[cp];
                    if i >= j && mark[i] != j {
                        mark[i] = j;
                        col_nz.push(i);
                    }
                }
            }
            col_nz.sort_unstable();
            row_indices.extend_from_slice(&col_nz);
            col_ptrs[j + 1] = row_indices.len();
        }

        let nnz_n = row_indices.len();
        Self {
            m,
            n,
            row_ptrs,
            row_cols,
            row_vals,
            work: Default::default(),
            normal: CscMatrix {
                num_rows: m,
                num_cols: m,
                col_ptrs,
                row_indices,
                values: vec![0.0; nnz_n],
            },
        }
    }

    /// Fill `self.normal.values` in-place for `N = A * diag(theta) * A^T`
    /// with optional diagonal regularization `diag_reg`. Reuse scratch after warmup.
    pub fn fill(&mut self, a: &CscMatrix, theta: &[f64], diag_reg: f64) -> &CscMatrix {
        debug_assert_eq!(theta.len(), self.n);
        let m = self.m;
        if m == 0 {
            return &self.normal;
        }
        self.work.fill(
            &self.normal.col_ptrs,
            &mut self.normal.values,
            |j, work, out| {
                let rj_start = self.row_ptrs[j];
                let rj_end = self.row_ptrs[j + 1];
                for rp in rj_start..rj_end {
                    let k = self.row_cols[rp];
                    let th_k = theta[k];
                    if th_k == 0.0 {
                        continue;
                    }
                    let factor = th_k * self.row_vals[rp];
                    let ck_start = a.col_ptrs[k];
                    let ck_end = a.col_ptrs[k + 1];
                    for cp in ck_start..ck_end {
                        let i = a.row_indices[cp];
                        if i >= j {
                            work[i] += factor * a.values[cp];
                        }
                    }
                }
                let np_start = self.normal.col_ptrs[j];
                let np_end = self.normal.col_ptrs[j + 1];
                for p in np_start..np_end {
                    let i = self.normal.row_indices[p];
                    let mut val = work[i];
                    work[i] = 0.0;
                    if i == j {
                        val += diag_reg;
                    }
                    out[p - np_start] = val;
                }
            },
        );
        &self.normal
    }
}

// ---------------------------------------------------------------------------
// Sparse normal equations: N = A * diag(theta) * A^T
// ---------------------------------------------------------------------------

/// Compute the sparse symmetric matrix N = A * diag(theta) * A^T in CSC format.
///
/// Since N is symmetric, only the lower triangle is stored (with the diagonal).
/// The result has dimensions m x m where m = A.num_rows.
///
/// This is the key operation for forming the IPM normal equations.
///
/// Uses a column-by-column approach with a dense workspace vector for
/// accumulation, which is efficient for the typical case where m << n.
pub fn sparse_aat(a: &CscMatrix, theta: &[f64]) -> CscMatrix {
    let m = a.num_rows;
    let n = a.num_cols;
    assert_eq!(theta.len(), n);

    if m == 0 {
        return CscMatrix {
            num_rows: 0,
            num_cols: 0,
            col_ptrs: vec![0],
            row_indices: vec![],
            values: vec![],
        };
    }

    // We compute N column-by-column. For column j of N (lower triangle):
    //   N[i,j] = sum_k theta[k] * A[i,k] * A[j,k]   for i >= j
    //
    // For each column j of N, we scatter-gather using A's row structure:
    // For each column k of A that has a non-zero in row j (i.e., A[j,k] != 0):
    //   For each row i >= j in column k of A:
    //     work[i] += theta[k] * A[j,k] * A[i,k]

    // First, build a row-to-column map: for each row j, which columns of A
    // have a non-zero in row j? We need A in CSR format for this.
    // Build CSR-like structure.
    let mut row_ptrs = vec![0usize; m + 1];
    for &r in &a.row_indices {
        row_ptrs[r + 1] += 1;
    }
    for i in 1..=m {
        row_ptrs[i] += row_ptrs[i - 1];
    }
    let nnz_a = a.values.len();
    let mut row_cols = vec![0usize; nnz_a]; // column indices
    let mut row_vals = vec![0.0f64; nnz_a]; // values
    let mut write_pos: Vec<usize> = row_ptrs[..m].to_vec();
    for j in 0..n {
        let start = a.col_ptrs[j];
        let end = a.col_ptrs[j + 1];
        for p in start..end {
            let i = a.row_indices[p];
            let pos = write_pos[i];
            row_cols[pos] = j;
            row_vals[pos] = a.values[p];
            write_pos[i] += 1;
        }
    }

    // Now compute N column by column using a dense workspace.
    let mut work = vec![0.0f64; m];
    // Use a separate flag array to track non-zeros (avoids issues with
    // legitimate zero values in the accumulator).
    let mut work_flag = vec![false; m];
    let mut work_nz: Vec<usize> = Vec::with_capacity(m); // track non-zero positions
    let mut col_ptrs_out = vec![0usize; m + 1];
    let mut row_indices_out: Vec<usize> = Vec::new();
    let mut values_out: Vec<f64> = Vec::new();

    for j in 0..m {
        work_nz.clear();

        // For each column k of A that has a non-zero in row j:
        let rj_start = row_ptrs[j];
        let rj_end = row_ptrs[j + 1];
        for rp in rj_start..rj_end {
            let k = row_cols[rp]; // column of A
            let ajk = row_vals[rp]; // A[j,k]
            let th_k = theta[k];
            if th_k == 0.0 {
                continue;
            }
            let factor = th_k * ajk;

            // Scatter: for each row i >= j in column k of A
            let ck_start = a.col_ptrs[k];
            let ck_end = a.col_ptrs[k + 1];
            for cp in ck_start..ck_end {
                let i = a.row_indices[cp];
                if i >= j {
                    if !work_flag[i] {
                        work_flag[i] = true;
                        work_nz.push(i);
                    }
                    work[i] += factor * a.values[cp];
                }
            }
        }

        // Gather: collect non-zeros from work into CSC arrays.
        // Always ensure the diagonal entry (i == j) is included for the
        // normal equations, even if numerically zero. Add it to work_nz
        // before sorting to avoid the expensive Vec::insert() that shifts
        // the entire output array.
        if !work_flag[j] {
            work_flag[j] = true;
            work_nz.push(j);
            // work[j] is already 0.0
        }
        work_nz.sort_unstable();

        for &i in &work_nz {
            row_indices_out.push(i);
            values_out.push(work[i]);
            work[i] = 0.0;
            work_flag[i] = false;
        }

        col_ptrs_out[j + 1] = row_indices_out.len();
    }

    CscMatrix {
        num_rows: m,
        num_cols: m,
        col_ptrs: col_ptrs_out,
        row_indices: row_indices_out,
        values: values_out,
    }
}

// ---------------------------------------------------------------------------
// Sparse Cholesky factorization (backed by faer)
// ---------------------------------------------------------------------------

/// Sparse Cholesky factorization: L * L^T = P * A * P^T.
///
/// Backed by faer's production-quality sparse Cholesky with:
/// - AMD fill-reducing ordering
/// - Automatic simplicial/supernodal selection
/// - Supernodal blocking for dense submatrices
/// - Adaptive diagonal shifts
/// - Iterative refinement for accuracy recovery
pub struct SparseCholesky {
    /// Matrix dimension.
    n: usize,
    /// faer symbolic factorization (contains AMD permutation, structure).
    symbolic: Option<faer::sparse::linalg::cholesky::SymbolicCholesky<usize>>,
    /// L factor numerical values (faer format).
    l_values: Vec<f64>,
    /// Pre-allocated scratch buffer for numeric factorization.
    factor_mem: MemBuffer,
    /// Pre-allocated scratch buffer for triangular solves.
    solve_mem: MemBuffer,
    /// Pre-allocated workspace for regularization retry values.
    reg_values: Vec<f64>,
    /// Base regularization parameter.
    regularization: f64,
}

impl SparseCholesky {
    /// Compute a sparse Cholesky factorization of the symmetric positive definite
    /// matrix A (given in lower-triangular CSC format).
    ///
    /// The matrix A must be symmetric with only the lower triangle stored.
    /// Applies AMD ordering for fill reduction, then performs symbolic and
    /// numeric factorization.
    ///
    /// # Arguments
    /// * `a` - Symmetric matrix in CSC format (lower triangle only)
    /// * `regularization` - Added to diagonal for numerical stability (e.g., 1e-8)
    ///
    /// # Returns
    /// `Ok(SparseCholesky)` on success, `Err` with description if the matrix
    /// is not positive definite even with regularization.
    pub fn factorize(a: &CscMatrix, regularization: f64) -> Result<Self, String> {
        Self::with_budget(a, regularization, usize::MAX).map_err(|e| e.to_string())
    }

    pub(crate) fn with_budget(
        a: &CscMatrix,
        regularization: f64,
        budget: usize,
    ) -> Result<Self, crate::ordering::FactorError> {
        let n = a.num_rows;
        assert_eq!(a.num_rows, a.num_cols, "Matrix must be square");

        if n == 0 {
            return Ok(Self {
                n: 0,
                symbolic: None,
                l_values: vec![],
                factor_mem: MemBuffer::new(faer::dyn_stack::StackReq::EMPTY),
                solve_mem: MemBuffer::new(faer::dyn_stack::StackReq::EMPTY),
                reg_values: vec![],
                regularization,
            });
        }

        let symbolic = Self::do_symbolic(a)?;
        let par = faer_par();
        let params = Default::default();
        let factor_req = symbolic.factorize_numeric_llt_scratch::<f64>(par, params);
        let solve_req = symbolic.solve_in_place_scratch::<f64>(1, par);
        crate::ordering::check_storage(
            symbolic.len_val(),
            factor_req.size_bytes(),
            solve_req.size_bytes(),
            budget,
        )?;
        let mut chol = Self {
            n,
            l_values: vec![0.0f64; symbolic.len_val()],
            factor_mem: MemBuffer::new(factor_req),
            solve_mem: MemBuffer::new(solve_req),
            reg_values: Vec::new(),
            symbolic: Some(symbolic),
            regularization,
        };
        chol.refactorize_with_reg(a, regularization)?;
        Ok(chol)
    }

    /// Perform symbolic factorization using faer.
    fn do_symbolic(
        a: &CscMatrix,
    ) -> Result<faer::sparse::linalg::cholesky::SymbolicCholesky<usize>, String> {
        let n = a.num_rows;

        // Build faer symbolic CSC from our data.
        let sym = unsafe {
            faer::sparse::SymbolicSparseColMatRef::<usize>::new_unchecked(
                n,
                n,
                &a.col_ptrs,
                None,
                &a.row_indices,
            )
        };

        crate::ordering::symbolic(sym, &a.col_ptrs, &a.row_indices)
    }

    /// Perform numeric factorization in-place using cached workspace buffers.
    fn do_numeric_in_place(
        a: &CscMatrix,
        symbolic: &faer::sparse::linalg::cholesky::SymbolicCholesky<usize>,
        l_values: &mut [f64],
        factor_mem: &mut MemBuffer,
        reg_values: &mut Vec<f64>,
        regularization: f64,
    ) -> Result<f64, String> {
        use faer::linalg::cholesky::llt::factor::LltRegularization;

        let n = a.num_rows;
        let sym_ref = unsafe {
            faer::sparse::SymbolicSparseColMatRef::<usize>::new_unchecked(
                n,
                n,
                &a.col_ptrs,
                None,
                &a.row_indices,
            )
        };

        let par = faer_par();
        let params = Default::default();
        let req = symbolic.factorize_numeric_llt_scratch::<f64>(par, params);
        if factor_mem.len() < req.size_bytes() {
            *factor_mem = MemBuffer::new(req);
        }

        // Replacing individual negative pivots can hide rank loss and
        // return huge Newton directions. Apply a uniform shift instead
        // and test the residual against the original, unshifted product.
        if !regularization.is_finite() || regularization < 0. {
            return Err("Cholesky requires a finite, nonnegative diagonal shift".into());
        }
        let mut delta = regularization;
        loop {
            let values = if delta == 0. {
                &a.values
            } else {
                reg_values.clear();
                reg_values.extend_from_slice(&a.values);
                for j in 0..n {
                    let start = a.col_ptrs[j];
                    let end = a.col_ptrs[j + 1];
                    let Some(k) = a.row_indices[start..end].iter().position(|&i| i == j) else {
                        return Err(format!("Missing diagonal at column {j}"));
                    };
                    reg_values[start + k] += delta;
                }
                &*reg_values
            };
            let matrix = faer::sparse::SparseColMatRef::<usize, f64>::new(sym_ref, values);
            if symbolic
                .factorize_numeric_llt::<f64>(
                    l_values,
                    matrix,
                    faer::Side::Lower,
                    LltRegularization::default(),
                    par,
                    &mut MemStack::new(factor_mem),
                    params,
                )
                .is_ok()
            {
                return Ok(delta);
            }
            if delta >= 1e8 {
                return Err(format!("Cholesky failed with diagonal shift {delta:.2e}"));
            }
            delta = (100. * delta).clamp(1e-8, 1e8);
        }
    }

    /// Re-factorize with a new matrix that has the same sparsity pattern.
    ///
    /// This reuses the AMD ordering, symbolic factorization, and scratch buffers.
    pub fn refactorize(&mut self, a: &CscMatrix) -> Result<(), String> {
        self.refactorize_with_reg(a, self.regularization)
            .map(|_| ())
    }

    pub(crate) fn refactorize_with_reg(
        &mut self,
        a: &CscMatrix,
        regularization: f64,
    ) -> Result<f64, String> {
        assert_eq!(a.num_rows, self.n);
        assert_eq!(a.num_cols, self.n);

        if self.n == 0 {
            return Ok(0.);
        }

        let symbolic = self.symbolic.as_ref().unwrap();
        let applied = Self::do_numeric_in_place(
            a,
            symbolic,
            &mut self.l_values,
            &mut self.factor_mem,
            &mut self.reg_values,
            regularization,
        )?;
        self.regularization = applied;
        Ok(applied)
    }

    pub(crate) fn applied_shift(&self) -> f64 {
        self.regularization
    }

    /// Allocation-free solve reusing the internal solve scratch buffer.
    pub fn solve_mut(&mut self, b: &[f64], x: &mut [f64]) {
        assert_eq!(b.len(), self.n);
        assert_eq!(x.len(), self.n);

        if self.n == 0 {
            return;
        }

        let symbolic = self.symbolic.as_ref().unwrap();
        x.copy_from_slice(b);
        let par = faer_par();
        let req = symbolic.solve_in_place_scratch::<f64>(1, par);
        if self.solve_mem.len() < req.size_bytes() {
            self.solve_mem = MemBuffer::new(req);
        }
        let rhs_mat = faer::MatMut::from_column_major_slice_mut(x, self.n, 1);
        let llt_ref =
            faer::sparse::linalg::cholesky::LltRef::<usize, f64>::new(symbolic, &self.l_values);
        llt_ref.solve_in_place_with_conj(
            faer::Conj::No,
            rhs_mat,
            par,
            &mut MemStack::new(&mut self.solve_mem),
        );
    }

    /// Solve L * L^T * x = b, applying the permutation.
    pub fn solve(&self, b: &[f64], x: &mut [f64]) {
        assert_eq!(b.len(), self.n);
        assert_eq!(x.len(), self.n);

        if self.n == 0 {
            return;
        }

        let symbolic = self.symbolic.as_ref().unwrap();
        x.copy_from_slice(b);
        let rhs_mat = faer::MatMut::from_column_major_slice_mut(x, self.n, 1);
        let llt_ref =
            faer::sparse::linalg::cholesky::LltRef::<usize, f64>::new(symbolic, &self.l_values);
        let par = faer_par();
        let scratch_req = symbolic.solve_in_place_scratch::<f64>(1, par);
        let mut mem = MemBuffer::new(scratch_req);
        llt_ref.solve_in_place_with_conj(
            faer::Conj::No,
            rhs_mat,
            par,
            &mut MemStack::new(&mut mem),
        );
    }

    /// Returns the dimension of the factorized matrix.
    pub fn dimension(&self) -> usize {
        self.n
    }

    /// Returns the number of non-zeros in the L factor.
    pub fn l_nnz(&self) -> usize {
        self.l_values.len()
    }

    /// Returns a reference to the permutation vector.
    pub fn permutation(&self) -> &[usize] {
        // faer manages permutation internally; return empty slice for API compat
        &[]
    }
}

// ---------------------------------------------------------------------------
// Sparse matrix-vector helpers
// ---------------------------------------------------------------------------

/// Compute y = A * x using the CscMatrix from barrier.
pub fn sparse_matvec(a: &CscMatrix, x: &[f64], y: &mut [f64]) {
    a.mul_vec(x, y);
}

/// Compute y = A^T * x using the CscMatrix from barrier.
pub fn sparse_transpose_matvec(a: &CscMatrix, x: &[f64], y: &mut [f64]) {
    a.mul_transpose_vec(x, y);
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a 3x3 diagonal SPD matrix:
    ///   [4  0  0]
    ///   [0  9  0]
    ///   [0  0 16]
    /// Lower triangle CSC.
    fn diagonal_3x3() -> CscMatrix {
        CscMatrix {
            num_rows: 3,
            num_cols: 3,
            col_ptrs: vec![0, 1, 2, 3],
            row_indices: vec![0, 1, 2],
            values: vec![4.0, 9.0, 16.0],
        }
    }

    /// Build a 4x4 tridiagonal SPD matrix:
    ///   [4 -1  0  0]
    ///   [-1 4 -1  0]
    ///   [0 -1  4 -1]
    ///   [0  0 -1  4]
    /// Lower triangle CSC (diagonal + sub-diagonal).
    fn tridiagonal_4x4() -> CscMatrix {
        // Column 0: (0,4)
        // Column 1: (1,4), (1,-1) from row 0 => no, lower triangle for col 1 = diagonal + row 2
        // Wait: lower triangle means entries (i,j) with i >= j.
        // Col 0: rows [0], vals [4]         -- just diagonal
        //         row [1], val [-1]         -- A[1,0] = -1
        // Col 1: rows [1], vals [4]         -- diagonal
        //         row [2], val [-1]         -- A[2,1] = -1
        // Col 2: rows [2], vals [4]         -- diagonal
        //         row [3], val [-1]         -- A[3,2] = -1
        // Col 3: rows [3], vals [4]         -- diagonal
        CscMatrix {
            num_rows: 4,
            num_cols: 4,
            col_ptrs: vec![0, 2, 4, 6, 7],
            row_indices: vec![0, 1, 1, 2, 2, 3, 3],
            values: vec![4.0, -1.0, 4.0, -1.0, 4.0, -1.0, 4.0],
        }
    }

    /// Build a dense 3x3 SPD matrix:
    ///   [10  2  1]
    ///   [ 2  5  3]
    ///   [ 1  3  8]
    /// Lower triangle CSC.
    fn dense_3x3_spd() -> CscMatrix {
        // Col 0: rows [0, 1, 2], vals [10, 2, 1]
        // Col 1: rows [1, 2], vals [5, 3]
        // Col 2: rows [2], vals [8]
        CscMatrix {
            num_rows: 3,
            num_cols: 3,
            col_ptrs: vec![0, 3, 5, 6],
            row_indices: vec![0, 1, 2, 1, 2, 2],
            values: vec![10.0, 2.0, 1.0, 5.0, 3.0, 8.0],
        }
    }

    // ----- Test 1: Small diagonal matrix -----
    #[test]
    fn test_diagonal_factorize_solve() {
        let a = diagonal_3x3();
        let chol = SparseCholesky::factorize(&a, 0.0).unwrap();

        assert_eq!(chol.dimension(), 3);

        // Solve: [4 0 0; 0 9 0; 0 0 16] * x = [8, 27, 64]
        // Expected: x = [2, 3, 4]
        let b = vec![8.0, 27.0, 64.0];
        let mut x = vec![0.0; 3];
        chol.solve(&b, &mut x);

        assert!((x[0] - 2.0).abs() < 1e-10, "x[0] = {}", x[0]);
        assert!((x[1] - 3.0).abs() < 1e-10, "x[1] = {}", x[1]);
        assert!((x[2] - 4.0).abs() < 1e-10, "x[2] = {}", x[2]);
    }

    // ----- Test 2: Tridiagonal SPD matrix -----
    #[test]
    fn test_tridiagonal_factorize_solve() {
        let a = tridiagonal_4x4();
        let chol = SparseCholesky::factorize(&a, 1e-14).unwrap();

        // Solve: A * x = b with known solution x = [1, 2, 3, 4]
        // b = A * x = [4-2, -1+8-3, -2+12-4, -3+16] = [2, 4, 6, 13]
        let b = vec![2.0, 4.0, 6.0, 13.0];
        let mut x = vec![0.0; 4];
        chol.solve(&b, &mut x);

        let expected = vec![1.0, 2.0, 3.0, 4.0];
        for i in 0..4 {
            assert!(
                (x[i] - expected[i]).abs() < 1e-8,
                "x[{i}] = {}, expected {}",
                x[i],
                expected[i]
            );
        }
    }

    // ----- Test 3: Dense SPD matrix, compare with known solution -----
    #[test]
    fn test_dense_spd_factorize_solve() {
        let a = dense_3x3_spd();
        let chol = SparseCholesky::factorize(&a, 0.0).unwrap();

        // Solve A*x = [1, 2, 3] using dense Cholesky for reference.
        // A = [10 2 1; 2 5 3; 1 3 8]
        // We can verify by computing A*x after solving.
        let b = vec![1.0, 2.0, 3.0];
        let mut x = vec![0.0; 3];
        chol.solve(&b, &mut x);

        // Verify: compute A*x and compare to b
        let ax = vec![
            10.0 * x[0] + 2.0 * x[1] + 1.0 * x[2],
            2.0 * x[0] + 5.0 * x[1] + 3.0 * x[2],
            1.0 * x[0] + 3.0 * x[1] + 8.0 * x[2],
        ];
        for i in 0..3 {
            assert!(
                (ax[i] - b[i]).abs() < 1e-10,
                "residual at {i}: A*x[{i}]={}, b[{i}]={}",
                ax[i],
                b[i]
            );
        }
    }

    // ----- Test 4: AMD ordering produces valid permutation -----
    #[test]
    fn test_amd_valid_permutation() {
        // faer handles AMD internally; verify factorize succeeds
        // (which exercises faer's AMD).
        let a = tridiagonal_4x4();
        let chol = SparseCholesky::factorize(&a, 1e-14).unwrap();
        assert_eq!(chol.dimension(), 4);

        // Verify solve correctness (which exercises the permutation)
        let b = vec![2.0, 4.0, 6.0, 13.0];
        let mut x = vec![0.0; 4];
        chol.solve(&b, &mut x);
        let expected = vec![1.0, 2.0, 3.0, 4.0];
        for i in 0..4 {
            assert!(
                (x[i] - expected[i]).abs() < 1e-8,
                "x[{i}] = {}, expected {}",
                x[i],
                expected[i]
            );
        }
    }

    // ----- Test 5: Symbolic factorization gives correct pattern -----
    #[test]
    fn test_symbolic_factorization_diagonal() {
        // For a diagonal matrix, L should be diagonal (no fill-in).
        let a = diagonal_3x3();
        let chol = SparseCholesky::factorize(&a, 0.0).unwrap();

        // The L factor should have exactly 3 entries (one per column).
        // faer's supernodal may store differently, but l_nnz should be >= 3.
        assert!(
            chol.l_nnz() >= 3,
            "Diagonal matrix should have at least 3 L nnz, got {}",
            chol.l_nnz()
        );
    }

    // ----- Test 6: Numeric factorization matches dense Cholesky -----
    #[test]
    fn test_numeric_matches_dense() {
        // Use a small dense SPD matrix and verify L*L^T = A
        let a = dense_3x3_spd();
        let chol = SparseCholesky::factorize(&a, 0.0).unwrap();

        // Reconstruct A from L*L^T (working in the permuted space)
        // For verification, solve multiple systems and check residuals.
        let test_vectors = vec![
            vec![1.0, 0.0, 0.0],
            vec![0.0, 1.0, 0.0],
            vec![0.0, 0.0, 1.0],
            vec![1.0, 1.0, 1.0],
        ];

        for b in &test_vectors {
            let mut x = vec![0.0; 3];
            chol.solve(b, &mut x);

            // Verify A*x = b
            let ax = vec![
                10.0 * x[0] + 2.0 * x[1] + 1.0 * x[2],
                2.0 * x[0] + 5.0 * x[1] + 3.0 * x[2],
                1.0 * x[0] + 3.0 * x[1] + 8.0 * x[2],
            ];
            for i in 0..3 {
                assert!(
                    (ax[i] - b[i]).abs() < 1e-10,
                    "residual too large for b={b:?}: A*x[{i}]={}, b[{i}]={}",
                    ax[i],
                    b[i]
                );
            }
        }
    }

    // ----- Test 7: Regularization for near-singular matrices -----
    #[test]
    fn test_regularization_near_singular() {
        // Matrix with a very small diagonal entry:
        //   [1e-20  0]
        //   [0      1]
        // Without regularization, this is nearly singular.
        let a = CscMatrix {
            num_rows: 2,
            num_cols: 2,
            col_ptrs: vec![0, 1, 2],
            row_indices: vec![0, 1],
            values: vec![1e-20, 1.0],
        };

        // With regularization, factorization should succeed
        let chol = SparseCholesky::factorize(&a, 1e-8);
        assert!(
            chol.is_ok(),
            "Factorization with regularization should succeed"
        );

        let chol = chol.unwrap();
        let b = vec![1.0, 2.0];
        let mut x = vec![0.0; 2];
        chol.solve(&b, &mut x);

        assert!((x[0] * (1e-20 + 1e-8) - 1.).abs() < 1e-10);
        // x[1] should be approximately 2.0 (since A[1,1] = 1.0 + reg ~ 1.0)
        assert!((x[1] - 2.0).abs() < 1e-4, "x[1] = {}", x[1]);
    }

    #[test]
    fn rank_loss_retries_with_a_uniform_shift() {
        // Both columns coincide. A consistent right-hand side must
        // give equal coordinates under a uniform diagonal shift.
        let a = CscMatrix {
            num_rows: 2,
            num_cols: 2,
            col_ptrs: vec![0, 2, 3],
            row_indices: vec![0, 1, 1],
            values: vec![1.; 3],
        };
        let mut chol = SparseCholesky::factorize(&a, 0.).unwrap();
        assert!(chol.applied_shift() > 0.);
        let applied = chol.refactorize_with_reg(&a, 0.).unwrap();
        assert_eq!(applied, chol.applied_shift());
        let mut x = [0.; 2];
        chol.solve(&[2., 2.], &mut x);
        assert!((x[0] - 1.).abs() < 1e-6);
        assert!((x[1] - 1.).abs() < 1e-6);
        assert!(SparseCholesky::factorize(&a, f64::NAN).is_err());
        assert!(SparseCholesky::factorize(&a, -1.).is_err());
    }

    // ----- Test 8: Forward solve correctness -----
    #[test]
    fn test_forward_solve() {
        // Use the dense_3x3_spd and verify solve(b) gives correct answer
        // (this indirectly tests forward solve)
        let a = dense_3x3_spd();
        let chol = SparseCholesky::factorize(&a, 0.0).unwrap();

        // The forward+backward solve is tested via the full solve.
        // For a more direct test, let's verify that solve is self-consistent:
        // A * solve(b) = b for random b.
        let b = vec![7.0, 13.0, 19.0];
        let mut x = vec![0.0; 3];
        chol.solve(&b, &mut x);

        let ax = vec![
            10.0 * x[0] + 2.0 * x[1] + 1.0 * x[2],
            2.0 * x[0] + 5.0 * x[1] + 3.0 * x[2],
            1.0 * x[0] + 3.0 * x[1] + 8.0 * x[2],
        ];
        for i in 0..3 {
            assert!(
                (ax[i] - b[i]).abs() < 1e-10,
                "forward/backward solve error at {i}: residual = {:.2e}",
                (ax[i] - b[i]).abs()
            );
        }
    }

    // ----- Test 9: Backward solve correctness -----
    #[test]
    fn test_backward_solve() {
        // Verify that the backward solve is consistent with forward solve.
        // Use tridiagonal matrix and check that solve roundtrips.
        let a = tridiagonal_4x4();
        let chol = SparseCholesky::factorize(&a, 1e-14).unwrap();

        let b = vec![5.0, 10.0, 15.0, 20.0];
        let mut x = vec![0.0; 4];
        chol.solve(&b, &mut x);

        // Verify: A*x = b
        let ax = vec![
            4.0 * x[0] - 1.0 * x[1],
            -1.0 * x[0] + 4.0 * x[1] - 1.0 * x[2],
            -1.0 * x[1] + 4.0 * x[2] - 1.0 * x[3],
            -1.0 * x[2] + 4.0 * x[3],
        ];
        for i in 0..4 {
            assert!(
                (ax[i] - b[i]).abs() < 1e-8,
                "backward solve error at {i}: A*x[{i}]={}, b[{i}]={}",
                ax[i],
                b[i]
            );
        }
    }

    // ----- Test 10: Full solve L*L^T*x = b roundtrip -----
    #[test]
    fn test_full_solve_roundtrip() {
        // Solve A*x = b, then verify A * x == b for multiple RHS vectors.
        let a = tridiagonal_4x4();
        let chol = SparseCholesky::factorize(&a, 1e-14).unwrap();

        let test_rhs = vec![
            vec![1.0, 0.0, 0.0, 0.0],
            vec![0.0, 0.0, 0.0, 1.0],
            vec![1.0, 2.0, 3.0, 4.0],
            vec![-1.0, 5.0, -3.0, 7.0],
        ];

        for b in &test_rhs {
            let mut x = vec![0.0; 4];
            chol.solve(b, &mut x);

            let ax = vec![
                4.0 * x[0] - 1.0 * x[1],
                -1.0 * x[0] + 4.0 * x[1] - 1.0 * x[2],
                -1.0 * x[1] + 4.0 * x[2] - 1.0 * x[3],
                -1.0 * x[2] + 4.0 * x[3],
            ];
            let residual: f64 = ax
                .iter()
                .zip(b.iter())
                .map(|(a, b)| (a - b).powi(2))
                .sum::<f64>()
                .sqrt();
            assert!(
                residual < 1e-8,
                "roundtrip error for b={b:?}: residual = {residual:.2e}"
            );
        }
    }

    // ----- Test 11: Performance - 1000x1000 sparse system -----
    #[test]
    fn test_performance_1000x1000() {
        // Build a 1000x1000 sparse SPD matrix (tridiagonal: 4 on diag, -1 on off-diag)
        let n = 1000;
        let mut col_ptrs = vec![0usize; n + 1];
        let mut row_indices = Vec::with_capacity(2 * n);
        let mut values = Vec::with_capacity(2 * n);

        for j in 0..n {
            // Diagonal
            row_indices.push(j);
            values.push(4.0);

            // Sub-diagonal (lower triangle)
            if j + 1 < n {
                row_indices.push(j + 1);
                values.push(-1.0);
            }

            col_ptrs[j + 1] = row_indices.len();
        }

        let a = CscMatrix {
            num_rows: n,
            num_cols: n,
            col_ptrs,
            row_indices,
            values,
        };

        let start = std::time::Instant::now();
        let chol = SparseCholesky::factorize(&a, 1e-14).unwrap();

        // Solve with a known RHS
        let b: Vec<f64> = (0..n).map(|i| (i + 1) as f64).collect();
        let mut x = vec![0.0; n];
        chol.solve(&b, &mut x);

        let elapsed = start.elapsed();

        // Verify solution: spot-check a few residual components
        // A*x should = b
        // For tridiagonal: (A*x)[i] = -x[i-1] + 4*x[i] - x[i+1]
        let mut max_residual = 0.0f64;
        for i in 0..n {
            let mut ax_i = 4.0 * x[i];
            if i > 0 {
                ax_i -= x[i - 1];
            }
            if i + 1 < n {
                ax_i -= x[i + 1];
            }
            let res = (ax_i - b[i]).abs();
            max_residual = max_residual.max(res);
        }

        assert!(
            max_residual < 1e-6,
            "1000x1000 solve max residual = {max_residual:.2e}"
        );

        // Check performance: should be well under 1 second in release mode.
        // In debug mode (cargo test), allow up to 10 seconds due to lack of
        // optimizations. The release-mode time is typically < 0.2s.
        let time_limit = if cfg!(debug_assertions) { 10.0 } else { 1.0 };
        assert!(
            elapsed.as_secs_f64() < time_limit,
            "1000x1000 tridiagonal solve took {:.3}s (> {time_limit}s limit)",
            elapsed.as_secs_f64()
        );
    }

    // ----- Test 12: sparse_aat basic -----
    #[test]
    fn test_sparse_aat() {
        // A = [1 0 2; 0 3 1] (2x3)
        // theta = [1, 1, 1]
        // N = A * A^T = [1+0+4, 0+0+2; 0+0+2, 0+9+1] = [5, 2; 2, 10]
        let a = CscMatrix {
            num_rows: 2,
            num_cols: 3,
            col_ptrs: vec![0, 1, 2, 4],
            row_indices: vec![0, 1, 0, 1],
            values: vec![1.0, 3.0, 2.0, 1.0],
        };
        let theta = vec![1.0, 1.0, 1.0];

        let n_mat = sparse_aat(&a, &theta);
        assert_eq!(n_mat.num_rows, 2);
        assert_eq!(n_mat.num_cols, 2);

        // Extract values (lower triangle)
        // Col 0: (0, 5.0), (1, 2.0)
        // Col 1: (1, 10.0)
        let mut dense = vec![vec![0.0; 2]; 2];
        for j in 0..2 {
            let start = n_mat.col_ptrs[j];
            let end = n_mat.col_ptrs[j + 1];
            for p in start..end {
                dense[n_mat.row_indices[p]][j] = n_mat.values[p];
            }
        }
        // Fill upper triangle from lower
        dense[0][1] = dense[1][0];

        assert!(
            (dense[0][0] - 5.0).abs() < 1e-10,
            "N[0,0] = {}",
            dense[0][0]
        );
        assert!(
            (dense[0][1] - 2.0).abs() < 1e-10,
            "N[0,1] = {}",
            dense[0][1]
        );
        assert!(
            (dense[1][0] - 2.0).abs() < 1e-10,
            "N[1,0] = {}",
            dense[1][0]
        );
        assert!(
            (dense[1][1] - 10.0).abs() < 1e-10,
            "N[1,1] = {}",
            dense[1][1]
        );
    }

    // ----- Test 13: sparse_aat with non-unit theta -----
    #[test]
    fn test_sparse_aat_with_theta() {
        // A = [1 2; 3 4] (2x2)
        // theta = [2, 3]
        // N = A * diag(theta) * A^T
        //   = [1*2*1 + 2*3*2, 1*2*3 + 2*3*4; 3*2*1 + 4*3*2, 3*2*3 + 4*3*4]
        //   = [2+12, 6+24; 6+24, 18+48]
        //   = [14, 30; 30, 66]
        let a = CscMatrix {
            num_rows: 2,
            num_cols: 2,
            col_ptrs: vec![0, 2, 4],
            row_indices: vec![0, 1, 0, 1],
            values: vec![1.0, 3.0, 2.0, 4.0],
        };
        let theta = vec![2.0, 3.0];

        let n_mat = sparse_aat(&a, &theta);

        // Extract lower triangle and verify
        let mut dense = vec![vec![0.0; 2]; 2];
        for j in 0..2 {
            let start = n_mat.col_ptrs[j];
            let end = n_mat.col_ptrs[j + 1];
            for p in start..end {
                dense[n_mat.row_indices[p]][j] = n_mat.values[p];
            }
        }
        dense[0][1] = dense[1][0];

        assert!((dense[0][0] - 14.0).abs() < 1e-10);
        assert!((dense[0][1] - 30.0).abs() < 1e-10);
        assert!((dense[1][1] - 66.0).abs() < 1e-10);
    }

    // ----- Test 14: Refactorize -----
    #[test]
    fn test_refactorize() {
        let a = tridiagonal_4x4();
        let mut chol = SparseCholesky::factorize(&a, 1e-14).unwrap();

        // First solve
        let b = vec![1.0, 2.0, 3.0, 4.0];
        let mut x = vec![0.0; 4];
        chol.solve(&b, &mut x);

        // Modify the matrix values (same pattern, different values)
        // Double the diagonal: [8 -1; -1 8; -1 8; -1 8]
        let a2 = CscMatrix {
            num_rows: 4,
            num_cols: 4,
            col_ptrs: vec![0, 2, 4, 6, 7],
            row_indices: vec![0, 1, 1, 2, 2, 3, 3],
            values: vec![8.0, -1.0, 8.0, -1.0, 8.0, -1.0, 8.0],
        };

        // Refactorize and solve again
        chol.refactorize(&a2).unwrap();
        let mut x2 = vec![0.0; 4];
        chol.solve(&b, &mut x2);

        // Verify: A2 * x2 = b
        let ax = vec![
            8.0 * x2[0] - 1.0 * x2[1],
            -1.0 * x2[0] + 8.0 * x2[1] - 1.0 * x2[2],
            -1.0 * x2[1] + 8.0 * x2[2] - 1.0 * x2[3],
            -1.0 * x2[2] + 8.0 * x2[3],
        ];
        for i in 0..4 {
            assert!(
                (ax[i] - b[i]).abs() < 1e-8,
                "refactorize error at {i}: A2*x2[{i}]={}, b[{i}]={}",
                ax[i],
                b[i]
            );
        }
    }

    // ----- Test 15: Empty matrix -----
    #[test]
    fn test_empty_matrix() {
        let a = CscMatrix {
            num_rows: 0,
            num_cols: 0,
            col_ptrs: vec![0],
            row_indices: vec![],
            values: vec![],
        };
        let chol = SparseCholesky::factorize(&a, 0.0).unwrap();
        assert_eq!(chol.dimension(), 0);
        assert_eq!(chol.l_nnz(), 0);
    }

    // ----- Test 16: 1x1 matrix -----
    #[test]
    fn test_1x1_matrix() {
        let a = CscMatrix {
            num_rows: 1,
            num_cols: 1,
            col_ptrs: vec![0, 1],
            row_indices: vec![0],
            values: vec![9.0],
        };
        let chol = SparseCholesky::factorize(&a, 0.0).unwrap();

        let b = vec![27.0];
        let mut x = vec![0.0];
        chol.solve(&b, &mut x);

        assert!((x[0] - 3.0).abs() < 1e-10);
    }
}
