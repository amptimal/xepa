//! Sparse LU factorization for the simplex method.
//!
//! Provides:
//! - Markowitz pivot selection for fill minimization
//! - Sparse L (column-wise) and U (row-wise) storage
//! - FTRAN: solve Bx = b (forward transformation)
//! - BTRAN: solve B^T x = b (backward transformation)
//! - product-form rank-1 updates
//! - Hyper-sparse solve when result density < 10%

mod arena;
mod border;
pub(crate) mod forrest;
pub mod hyper;
pub mod markowitz;
pub(crate) mod slack;
pub mod update;

use std::cell::RefCell;

use tracing::warn;

use crate::constants::SINGULAR_TOL;

thread_local! {
    static FTRAN_BASE_WORK: RefCell<Vec<f64>> = RefCell::new(Vec::new());
    static BTRAN_BASE_WORK: RefCell<Vec<f64>> = RefCell::new(Vec::new());
    static BTRAN_FT_WORK: RefCell<Vec<f64>> = RefCell::new(Vec::new());
}

/// Maximum reader index storage per row, in 64-bit words.
const READER_WORDS: usize = 4;

/// Sparse LU factorization: PAQ = LU
///
/// L is unit lower triangular, stored column-wise (below diagonal only).
/// U is upper triangular, stored row-wise.
/// P and Q are row and column permutations.
#[derive(Clone)]
pub struct SparseLU {
    /// Dimension (m x m basis matrix).
    pub m: usize,

    base: std::sync::Arc<Triangular>,
    border: Option<Box<border::Border>>,
    pub(crate) dse: Vec<f64>,
    /// Dynamic triangular factors. Mutually exclusive with product-form updates.
    pub(crate) forrest: Option<Box<forrest::ForrestTomlin>>,
    // --- product-form update state ---
    /// Number of FT updates applied since last full factorization.
    pub ft_update_count: usize,
    /// Eta vectors from product-form updates. Each update stores a sparse
    /// column that modifies U.
    pub ft_etas: Vec<std::sync::Arc<FtEta>>,
    /// Blocks of 64 updates, each with a bit mask per basis position.
    /// Includes the pivot itself. Long chains share bits modulo the
    /// window, which can only add work to the reverse reachability walk.
    pub(crate) eta_readers: Vec<u64>,
    spare_etas: SpareEtas,

    // --- Fill tracking for adaptive refactorization ---
    /// Off-diagonal nonzeros in L+U at initial factorization.
    pub initial_nnz: usize,
    /// Running total of FT eta fill (sum of eta vector lengths).
    pub ft_fill: usize,

    // --- History-driven refactorization ---
    /// Pivot sequence from initial factorization: (pivot_row, pivot_col) per step.
    /// Used by `refactorize()` to replay the pivot order on updated matrix values.
    pub pivot_history: Vec<(usize, usize)>,
}
// Recycled allocation capacity belongs to the session that owns it.
// It never contributes to a basis snapshot, probe or worker fork.
#[derive(Default)]
struct SpareEtas(Vec<std::sync::Arc<FtEta>>);

impl Clone for SpareEtas {
    fn clone(&self) -> Self {
        Self::default()
    }
}

/// Packed column-major LAPACK `dgetrf` output for the dense trailing Schur block
/// (`first..m`). Enables BLAS-2 `dtrsv_` solves in `ftran_base`/`btran_base`.
pub struct DenseTail {
    pub first: usize,
    pub n: usize,
    pub lu: Vec<f64>,
}

impl DenseTail {
    #[cfg(target_os = "macos")]
    #[inline]
    fn solve(&self, uplo: u8, trans: u8, diag: u8, x: &mut [f64]) {
        #[link(name = "Accelerate", kind = "framework")]
        unsafe extern "C" {
            fn dtrsv_(
                uplo: *const i8,
                trans: *const i8,
                diag: *const i8,
                n: *const i32,
                a: *const f64,
                lda: *const i32,
                x: *mut f64,
                incx: *const i32,
            );
        }
        let dim = self.n as i32;
        let inc = 1i32;
        let u = uplo as i8;
        let t = trans as i8;
        let d = diag as i8;
        debug_assert_eq!(x.len(), self.n);
        debug_assert_eq!(self.lu.len(), self.n * self.n);
        // SAFETY: Accelerate LP64 `dtrsv_` operates in-place on `x[0..n]`
        // against the `n x n` column-major `dgetrf_` factor in `self.lu`.
        unsafe {
            dtrsv_(
                &u,
                &t,
                &d,
                &dim,
                self.lu.as_ptr(),
                &dim,
                x.as_mut_ptr(),
                &inc,
            );
        }
    }
}

/// Immutable factorization shared across reversible updates.
pub struct Triangular {
    // --- L factor (unit lower triangular, column-wise) ---
    /// Column pointers for L (length m+1). L column k has entries in
    /// l_row_idx[l_col_ptr[k]..l_col_ptr[k+1]], l_values[same range].
    /// Only stores sub-diagonal entries (L has implicit unit diagonal).
    pub l_col_ptr: Vec<usize>,
    pub l_row_idx: Vec<usize>,
    pub l_values: Vec<f64>,

    // --- U factor (upper triangular, row-wise) ---
    /// Row pointers for U (length m+1). U row k has entries in
    /// u_col_idx[u_row_ptr[k]..u_row_ptr[k+1]], u_values[same range].
    /// Only strictly upper entries are stored here. The diagonal is in u_diag.
    pub u_row_ptr: Vec<usize>,
    /// Reverse adjacency for the U back solve. Numerical values stay in CSR.
    pub(crate) u_col_ptr: Vec<usize>,
    pub(crate) u_row_idx: Vec<usize>,
    pub u_col_idx: Vec<usize>,
    pub u_values: Vec<f64>,
    /// Diagonal of U stored separately for fast access. u_diag[k] = U[k,k].
    pub u_diag: Vec<f64>,

    // --- Permutations ---
    /// Row permutation: original row p_row[k] maps to position k.
    pub p_row: Vec<usize>,
    /// Column permutation: original column q_col[k] maps to position k.
    pub q_col: Vec<usize>,
    /// Inverse row permutation: position k maps to original row p_row_inv[k].
    pub p_row_inv: Vec<usize>,
    /// Inverse column permutation: position k maps to original column q_col_inv[k].
    pub q_col_inv: Vec<usize>,

    // --- L transpose (row-wise) for hyper-sparse BTRAN ---
    /// Row pointers for L^T (length m+1).
    pub lt_row_ptr: Vec<usize>,
    /// Column indices in L^T (same nnz as L).
    pub lt_col_idx: Vec<usize>,
    /// The ordinary gather solves only need the transpose pattern.
    /// Forrest-Tomlin scatter solves additionally need numeric values.
    lt_values: std::sync::OnceLock<Vec<f64>>,
    /// Optional packed BLAS dense trailing Schur block from Accelerate `dgetrf_`.
    pub(crate) dense_tail: Option<DenseTail>,
}
impl Triangular {
    fn transpose_values(&self) -> &[f64] {
        self.lt_values.get_or_init(|| {
            // Columns are visited in exactly the same order as the symbolic
            // transpose, including any leading slack block.
            let mut out = vec![0.; self.l_values.len()];
            let mut cursor = self.lt_row_ptr.clone();
            for (&i, &v) in self.l_row_idx.iter().zip(&self.l_values) {
                out[cursor[i]] = v;
                cursor[i] += 1;
            }
            out
        })
    }
}
impl std::ops::Deref for SparseLU {
    type Target = Triangular;
    fn deref(&self) -> &Triangular {
        &self.base
    }
}

/// A single product-form eta vector (rank-1 basis update).
#[derive(Clone)]
pub struct FtEta {
    /// The pivot position in the triangular system.
    pub pivot_pos: usize,
    /// Row indices of the eta vector entries (in permuted space).
    pub row_indices: Vec<usize>,
    /// Values of the eta vector entries.
    pub values: Vec<f64>,
    /// The new diagonal element.
    pub new_diag: f64,
}

impl SparseLU {
    /// Solve Bx = b (FTRAN).
    ///
    /// Given the factorization PAQ = LU, solving Bx = b means:
    ///   x = Q * U^{-1} * L^{-1} * P * b
    ///
    /// With FT updates (B' = B * E_1 * E_2 * ...):
    ///   x = E_n^{-1} * ... * E_1^{-1} * B^{-1} * b
    pub fn ftran(&self, b: &[f64], x: &mut [f64]) {
        if let Some(border) = &self.border {
            return self.bordered_ftran(border, b, x);
        }
        if let Some(ft) = &self.forrest {
            return ft.solve(self, b, x, false);
        }
        let m = self.m;
        debug_assert_eq!(b.len(), m);
        debug_assert_eq!(x.len(), m);

        // Step 1: Solve original B using LU factors
        self.ftran_base(b, x);

        // Step 2: Apply FT updates in original space
        self.apply_ft_ftran(x);
    }

    /// Base FTRAN without FT updates: x = Q * U^{-1} * L^{-1} * P * b
    fn ftran_base(&self, b: &[f64], x: &mut [f64]) {
        let m = self.m;
        FTRAN_BASE_WORK.with(|scratch| {
            let mut work = scratch.borrow_mut();
            // The permutation below overwrites every entry.
            work.resize(m, 0.0);

            // Apply row permutation P: work = P * b
            for (value, &i) in work.iter_mut().zip(&self.p_row) {
                *value = b[i];
            }

            // Forward substitution L * y = work (L is unit lower triangular)
            #[cfg(target_os = "macos")]
            let split = self.dense_tail.as_ref().map_or(m, |t| t.first);
            #[cfg(not(target_os = "macos"))]
            let split = m;
            for k in 0..split {
                let yk = work[k];
                if yk == 0.0 {
                    continue;
                }
                let start = self.l_col_ptr[k];
                let end = self.l_col_ptr[k + 1];
                for idx in start..end {
                    work[self.l_row_idx[idx]] -= self.l_values[idx] * yk;
                }
            }
            #[cfg(target_os = "macos")]
            if let Some(tail) = &self.dense_tail {
                tail.solve(b'L', b'N', b'U', &mut work[tail.first..m]);
                tail.solve(b'U', b'N', b'N', &mut work[tail.first..m]);
            }

            // Back substitution U * z = y (U is upper triangular, row-wise)
            for k in (0..split).rev() {
                let mut val = work[k];
                let start = self.u_row_ptr[k];
                let end = self.u_row_ptr[k + 1];
                for idx in start..end {
                    val -= self.u_values[idx] * work[self.u_col_idx[idx]];
                }
                let diag = self.u_diag[k];
                if diag.abs() < SINGULAR_TOL {
                    warn!(k, diag, "Near-zero diagonal in U during FTRAN");
                    work[k] = 0.0;
                } else {
                    work[k] = val / diag;
                }
            }

            // Apply column permutation Q: x[q_col[k]] = work[k]
            for k in 0..m {
                x[self.q_col[k]] = work[k];
            }
        });
    }

    /// Solve B^T x = b (BTRAN).
    ///
    /// With FT updates (B' = B * E_1 * ... * E_n):
    ///   B'^T = E_n^T * ... * E_1^T * B^T
    ///   x = B'^{-T} b = B^{-T} * E_1^{-T} * ... * E_n^{-T} * b
    pub fn btran(&self, b: &[f64], x: &mut [f64]) {
        if let Some(border) = &self.border {
            return self.bordered_btran(border, b, x);
        }
        if let Some(ft) = &self.forrest {
            return ft.solve(self, b, x, true);
        }
        let m = self.m;
        debug_assert_eq!(b.len(), m);
        debug_assert_eq!(x.len(), m);

        if self.ft_etas.is_empty() {
            self.btran_base(b, x);
        } else {
            // Apply FT updates first (in reverse), then base BTRAN
            BTRAN_FT_WORK.with(|scratch| {
                let mut work = scratch.borrow_mut();
                if work.len() != m {
                    work.resize(m, 0.0);
                }
                work[..m].copy_from_slice(b);
                self.apply_ft_btran(work.as_mut_slice());
                self.btran_base(&work[..m], x);
            });
        }
    }

    /// Base BTRAN without FT updates.
    /// Solves B^T x = b: x = P^T * L^{-T} * U^{-T} * Q^T * b
    fn btran_base(&self, b: &[f64], x: &mut [f64]) {
        let m = self.m;
        BTRAN_BASE_WORK.with(|scratch| {
            let mut work = scratch.borrow_mut();
            // The permutation below overwrites every entry.
            work.resize(m, 0.0);

            // Apply Q^T: work[k] = b[q_col[k]]
            for (value, &j) in work.iter_mut().zip(&self.q_col) {
                *value = b[j];
            }

            // Forward substitution U^T * y = work
            #[cfg(target_os = "macos")]
            let split = self.dense_tail.as_ref().map_or(m, |t| t.first);
            #[cfg(not(target_os = "macos"))]
            let split = m;
            for k in 0..split {
                let diag = self.u_diag[k];
                if diag.abs() < SINGULAR_TOL {
                    work[k] = 0.0;
                    continue;
                }
                work[k] /= diag;
                let yk = work[k];
                if yk == 0.0 {
                    continue;
                }
                let start = self.u_row_ptr[k];
                let end = self.u_row_ptr[k + 1];
                for idx in start..end {
                    work[self.u_col_idx[idx]] -= self.u_values[idx] * yk;
                }
            }
            #[cfg(target_os = "macos")]
            if let Some(tail) = &self.dense_tail {
                tail.solve(b'U', b'T', b'N', &mut work[tail.first..m]);
                tail.solve(b'L', b'T', b'U', &mut work[tail.first..m]);
            }

            // Back substitution L^T * z = y
            for k in (0..split).rev() {
                let start = self.l_col_ptr[k];
                let end = self.l_col_ptr[k + 1];
                let mut value = work[k];
                for idx in start..end {
                    value -= self.l_values[idx] * work[self.l_row_idx[idx]];
                }
                work[k] = value;
            }

            // Apply P^T: x[p_row[i]] = work[i]
            for i in 0..m {
                x[self.p_row[i]] = work[i];
            }
        });
    }

    /// Apply product-form eta updates during FTRAN (in original space).
    ///
    /// Each eta represents E^{-1} where E = I with column `pivot_pos` = alpha.
    /// E^{-1} z:
    ///   x[pivot] = z[pivot] / alpha[pivot]
    ///   x[i] = z[i] - (alpha[i] / alpha[pivot]) * z[pivot]  for i != pivot
    fn apply_ft_ftran(&self, x: &mut [f64]) {
        Self::forward_etas(&self.ft_etas, x);
    }
    fn forward_etas(etas: &[std::sync::Arc<FtEta>], x: &mut [f64]) {
        for eta in etas {
            let pivot = eta.pivot_pos;
            if eta.new_diag.abs() < SINGULAR_TOL {
                continue;
            }
            let z_pivot = x[pivot];
            if z_pivot == 0.0 {
                continue;
            }
            let x_pivot = z_pivot / eta.new_diag;

            for (&row, &val) in eta.row_indices.iter().zip(eta.values.iter()) {
                x[row] -= val * x_pivot;
            }

            x[pivot] = x_pivot;
        }
    }

    /// Apply product-form eta updates during BTRAN (reverse order, in original space).
    ///
    /// For BTRAN we apply E_n^{-T} * ... * E_1^{-T}:
    ///   (E^{-T} z)[pivot] = (z[pivot] - sum_{i != pivot} alpha[i] * z[i]) / alpha[pivot]
    ///   (E^{-T} z)[j] = z[j]  for j != pivot
    fn apply_ft_btran(&self, work: &mut [f64]) {
        Self::reverse_etas(&self.ft_etas, work);
    }
    fn reverse_etas(etas: &[std::sync::Arc<FtEta>], work: &mut [f64]) {
        for eta in etas.iter().rev() {
            let pivot = eta.pivot_pos;
            if eta.new_diag.abs() < SINGULAR_TOL {
                continue;
            }
            let mut sum = work[pivot];
            for (&row, &val) in eta.row_indices.iter().zip(eta.values.iter()) {
                sum -= val * work[row];
            }
            work[pivot] = sum / eta.new_diag;
        }
    }

    /// Check if the factorization needs a full refactorization.
    ///
    /// Trigger on the update count limit or excessive eta storage.
    pub fn needs_refactorize(&self, max_updates: usize) -> bool {
        self.ft_update_count >= max_updates || self.excess_fill()
    }

    pub(crate) fn excess_fill(&self) -> bool {
        // Near-diagonal bases otherwise refactor after just one sparse
        // update. Allow at least one diagonal's worth of eta storage on
        // large bases. The independent update count limit still applies.
        let floor = if self.m >= 1024 { self.m } else { 0 };
        self.initial_nnz > 0 && self.ft_fill > (5 * self.initial_nnz).max(floor)
    }
}

#[cfg(test)]
mod tests {
    use super::markowitz;

    #[test]
    fn test_identity_factorization() {
        // Factor a 3x3 identity matrix
        let m = 3;
        let col_ptrs = vec![0, 1, 2, 3];
        let row_indices = vec![0, 1, 2];
        let values = vec![1.0, 1.0, 1.0];

        let lu = markowitz::factorize(m, &col_ptrs, &row_indices, &values, 0.1)
            .expect("Identity should factorize");

        // FTRAN: Bx = b should give x = b
        let b = vec![3.0, 7.0, 11.0];
        let mut x = vec![0.0; 3];
        lu.ftran(&b, &mut x);

        for i in 0..3 {
            assert!(
                (x[i] - b[i]).abs() < 1e-10,
                "FTRAN: x[{i}]={}, expected {}",
                x[i],
                b[i]
            );
        }

        // BTRAN: B^T x = b should give x = b (since B = I = B^T)
        let mut xt = vec![0.0; 3];
        lu.btran(&b, &mut xt);
        for i in 0..3 {
            assert!(
                (xt[i] - b[i]).abs() < 1e-10,
                "BTRAN: x[{i}]={}, expected {}",
                xt[i],
                b[i]
            );
        }
    }

    #[test]
    fn test_small_dense_matrix() {
        // A = [2 1 0; 1 3 1; 0 1 2] (symmetric positive definite)
        // CSC format:
        let m = 3;
        let col_ptrs = vec![0, 2, 5, 7];
        let row_indices = vec![0, 1, 0, 1, 2, 1, 2];
        let values = vec![2.0, 1.0, 1.0, 3.0, 1.0, 1.0, 2.0];

        let lu = markowitz::factorize(m, &col_ptrs, &row_indices, &values, 0.1)
            .expect("Should factorize");

        // Solve Ax = [1; 2; 3]
        let b = vec![1.0, 2.0, 3.0];
        let mut x = vec![0.0; 3];
        lu.ftran(&b, &mut x);

        // Verify: Ax should equal b
        // A*x: row0 = 2*x0 + 1*x1, row1 = 1*x0 + 3*x1 + 1*x2, row2 = 1*x1 + 2*x2
        let ax0 = 2.0 * x[0] + 1.0 * x[1];
        let ax1 = 1.0 * x[0] + 3.0 * x[1] + 1.0 * x[2];
        let ax2 = 1.0 * x[1] + 2.0 * x[2];

        assert!((ax0 - 1.0).abs() < 1e-10, "Ax[0]={ax0}, expected 1");
        assert!((ax1 - 2.0).abs() < 1e-10, "Ax[1]={ax1}, expected 2");
        assert!((ax2 - 3.0).abs() < 1e-10, "Ax[2]={ax2}, expected 3");
    }

    #[test]
    fn test_btran_consistency() {
        // For any matrix A, FTRAN solves Ax=b, BTRAN solves A^T x = b.
        // Verify: x_btran^T * A = b^T, or equivalently A^T * x_btran = b.
        let m = 3;
        let col_ptrs = vec![0, 2, 5, 7];
        let row_indices = vec![0, 1, 0, 1, 2, 1, 2];
        let values = vec![2.0, 1.0, 1.0, 3.0, 1.0, 1.0, 2.0];

        let lu = markowitz::factorize(m, &col_ptrs, &row_indices, &values, 0.1)
            .expect("Should factorize");

        let b = vec![5.0, -1.0, 3.0];
        let mut x = vec![0.0; 3];
        lu.btran(&b, &mut x);

        // Verify: A^T * x = b
        // A^T rows: [2,1,0], [1,3,1], [0,1,2]
        let atx0 = 2.0 * x[0] + 1.0 * x[1];
        let atx1 = 1.0 * x[0] + 3.0 * x[1] + 1.0 * x[2];
        let atx2 = 1.0 * x[1] + 2.0 * x[2];

        assert!((atx0 - 5.0).abs() < 1e-10, "A^T x[0]={atx0}, expected 5");
        assert!(
            (atx1 - (-1.0)).abs() < 1e-10,
            "A^T x[1]={atx1}, expected -1"
        );
        assert!((atx2 - 3.0).abs() < 1e-10, "A^T x[2]={atx2}, expected 3");
    }

    #[test]
    fn test_nonsymmetric_matrix() {
        // A = [4 1; 2 3] — nonsymmetric, well-conditioned
        let m = 2;
        let col_ptrs = vec![0, 2, 4];
        let row_indices = vec![0, 1, 0, 1];
        let values = vec![4.0, 2.0, 1.0, 3.0];

        let lu = markowitz::factorize(m, &col_ptrs, &row_indices, &values, 0.1)
            .expect("Should factorize");

        // det(A) = 12-2 = 10
        // A^{-1} = [3/10, -1/10; -2/10, 4/10]
        let b = vec![1.0, 2.0];
        let mut x = vec![0.0; 2];
        lu.ftran(&b, &mut x);

        // x = A^{-1} b = [3/10 - 2/10, -2/10 + 8/10] = [1/10, 6/10]
        assert!((x[0] - 0.1).abs() < 1e-10, "x[0]={}", x[0]);
        assert!((x[1] - 0.6).abs() < 1e-10, "x[1]={}", x[1]);
    }

    #[test]
    fn test_sparse_with_zeros() {
        // A = [1 0 2; 0 3 0; 4 0 5] — sparse
        let m = 3;
        let col_ptrs = vec![0, 2, 3, 5];
        let row_indices = vec![0, 2, 1, 0, 2];
        let values = vec![1.0, 4.0, 3.0, 2.0, 5.0];

        let lu = markowitz::factorize(m, &col_ptrs, &row_indices, &values, 0.1)
            .expect("Should factorize");

        let b = vec![1.0, 1.0, 1.0];
        let mut x = vec![0.0; 3];
        lu.ftran(&b, &mut x);

        // Verify
        let ax0 = 1.0 * x[0] + 2.0 * x[2];
        let ax1 = 3.0 * x[1];
        let ax2 = 4.0 * x[0] + 5.0 * x[2];

        assert!((ax0 - 1.0).abs() < 1e-10, "Ax[0]={ax0}");
        assert!((ax1 - 1.0).abs() < 1e-10, "Ax[1]={ax1}");
        assert!((ax2 - 1.0).abs() < 1e-10, "Ax[2]={ax2}");
    }
}
