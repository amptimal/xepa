//! Augmented system solver for the IPM.
//!
//! For dense problems where the normal equations matrix N = A * D * A^T becomes
//! dense and Cholesky factorization requires too much memory, we solve the KKT
//! system directly using the augmented (quasi-definite) formulation:
//!
//! ```text
//! [-D⁻¹   A^T] [dx]   [r1]
//! [ A    δ·I ] [dy] = [r2]
//! ```
//!
//! This matrix is (n+m) x (n+m) but always sparse (its sparsity pattern is
//! determined by A plus two block diagonals). The matrix is symmetric indefinite
//! (quasi-definite), with the (1,1) block negative definite and the (2,2) block
//! positive definite. faer's sparse LDLT with dynamic regularization signs
//! handles this correctly.
//!
//! # When to use
//!
//! - When `estimate_aat_memory()` exceeds the memory limit (dense N = A*D*A^T)
//! - When A has very dense columns that cause catastrophic fill-in in Cholesky
//! - As a fallback when normal equations Cholesky fails

use crate::barrier::CscMatrix;
use crate::cholesky::faer_par;
use faer::dyn_stack::{MemBuffer, MemStack};

use faer::sparse::linalg::cholesky::{
    SymbolicCholesky, SymbolicCholeskyRaw, simplicial, supernodal,
};
// The off-diagonal block is immutable for the lifetime of a solver.
// Keep the triangle faer's numeric kernel consumes and scatter only
// the changing diagonal. The original CSC is retained for refinement.
struct OrderedTriangle {
    cols: Vec<usize>,
    rows: Vec<usize>,
    values: Vec<f64>,
    diagonal: Vec<usize>,
    signs: Vec<i8>,
}

impl OrderedTriangle {
    fn new(
        symbolic: &SymbolicCholesky<usize>,
        matrix: faer::sparse::SparseColMatRef<'_, usize, f64>,
        primal: usize,
    ) -> Result<Self, String> {
        use faer::sparse::utils::{permute_self_adjoint_scratch, permute_self_adjoint_to_unsorted};
        let dim = matrix.nrows();
        let nnz = matrix.val().len();
        let perm = symbolic.perm().ok_or("symmetric ordering missing")?;
        let mut cols = vec![0; dim + 1];
        let mut rows = vec![0; nnz];
        let mut values = vec![0.; nnz];
        let side = match symbolic.raw() {
            SymbolicCholeskyRaw::Simplicial(_) => faer::Side::Upper,
            SymbolicCholeskyRaw::Supernodal(_) => faer::Side::Lower,
        };
        let mut work = MemBuffer::new(permute_self_adjoint_scratch::<usize>(dim));
        let _ = permute_self_adjoint_to_unsorted(
            &mut values,
            &mut cols,
            &mut rows,
            matrix,
            perm,
            faer::Side::Lower,
            side,
            MemStack::new(&mut work),
        );
        let mut diagonal = vec![0; dim];
        let mut signs = Vec::with_capacity(dim);
        for (j, &original) in perm.arrays().0.iter().enumerate() {
            signs.push(if original < primal { -1 } else { 1 });
            diagonal[original] = (cols[j]..cols[j + 1])
                .find(|&k| rows[k] == j)
                .ok_or("Missing augmented diagonal")?;
        }
        Ok(Self {
            cols,
            rows,
            values,
            diagonal,
            signs,
        })
    }

    fn as_ref(&self) -> faer::sparse::SparseColMatRef<'_, usize, f64> {
        let dim = self.diagonal.len();
        // SAFETY: faer's self-adjoint permutation produced this square CSC.
        // Only values change between factorizations, never indices or offsets.
        let pattern = unsafe {
            faer::sparse::SymbolicSparseColMatRef::new_unchecked(
                dim, dim, &self.cols, None, &self.rows,
            )
        };
        faer::sparse::SparseColMatRef::new(pattern, &self.values)
    }
}

// Both numeric implementations must apply identical pivot regularization.
const PIVOT_EPSILON: f64 = 1e-13;
const PIVOT_DELTA: f64 = 1e-9;

// Left-looking LDL^T updates visit the same columns in every iteration.
// Record their order once. A column's first subdiagonal is its parent in
// the elimination tree. Keep the original path order for roundoff parity.
struct ReachPlan {
    triangular: Option<TriangularPlan>,
    fork: Option<Box<Fork>>,
    ptr: Vec<usize>,
    steps: Vec<(u32, u32)>,
    work: Vec<f64>,
    prefix: Vec<usize>,
}

impl ReachPlan {
    fn build(a: &OrderedTriangle, col: &[usize], row: &[usize]) -> Option<Self> {
        // Each off-diagonal uses 8 bytes for factorization and, if
        // parallel, 8 more for substitution. Bound both schedules together
        // at 256 MB of entries, excluding the linear workspace vectors.
        // Retain the smaller cutoff for the sequential kernel.
        let n = col.len() - 1;
        if row.len() > 16_000_000 || (row.len() > 4_000_000 && rayon::current_num_threads() == 1) {
            return None;
        }
        let mut reach = Self {
            triangular: None,
            fork: None,
            ptr: Vec::with_capacity(n + 1),
            steps: Vec::with_capacity(row.len() - n),
            work: vec![0.; n],
            prefix: vec![0; n],
        };
        reach.ptr.push(0);
        let mut seen = vec![usize::MAX; n];
        let mut last = col[..n].to_vec();
        let mut path = Vec::new();
        for k in 0..n {
            // Contiguous row prefixes permit vectorized updates without
            // changing the sequence of contributions to any one entry.
            let start = col[k] + 1;
            let mut end = start;
            while end < col[k + 1] && row[end] == k + end - col[k] {
                end += 1;
            }
            reach.prefix[k] = end;
            path.clear();
            seen[k] = k;
            for &v in &a.rows[a.cols[k]..a.cols[k + 1]] {
                let mut j = v;
                let top = path.len();
                while seen[j] != k {
                    if j >= k || col[j] + 1 >= col[j + 1] {
                        return None;
                    }
                    seen[j] = k;
                    last[j] += 1;
                    if last[j] >= col[j + 1] || row[last[j]] != k {
                        return None;
                    }
                    path.push((j as u32, last[j] as u32));
                    j = row[col[j] + 1];
                }
                path[top..].reverse();
            }
            reach.steps.extend(path.iter().rev().copied());
            reach.ptr.push(reach.steps.len());
        }
        if reach.steps.len() != row.len() - n {
            return None;
        }
        if rayon::current_num_threads() > 1 && reach.steps.len() >= 32_768 {
            reach.fork = Fork::plan(&reach);
            if reach.fork.is_some() {
                reach.triangular = Some(TriangularPlan::new(&reach.ptr, &reach.steps));
            }
        }
        Some(reach)
    }

    fn numeric(
        &mut self,
        a: &OrderedTriangle,
        col: &[usize],
        row: &[usize],
        l: &mut [f64],
    ) -> Result<(), String> {
        let kernel = Numeric {
            a,
            col,
            row,
            ptr: &self.ptr,
            steps: &self.steps,
            prefix: &self.prefix,
        };
        kernel.visit(0, self.fork.as_deref(), &mut self.work, l)
    }
}

// A closed interval contains every earlier column touched by its rows.
// Sibling intervals write disjoint L columns and scratch entries. Only
// after both complete may a separator row touch either child's columns.
struct Fork {
    mid: usize,
    end: usize,
    left: Option<Box<Fork>>,
    right: Option<Box<Fork>>,
}
impl Fork {
    fn plan(plan: &ReachPlan) -> Option<Box<Self>> {
        let n = plan.ptr.len() - 1;
        // until[j] is the first pivot at or beyond j that needs any
        // column below j. A single sweep resolves all crossed boundaries.
        let mut until = vec![n; n];
        let mut pending = Vec::with_capacity(n);
        for k in 0..n {
            pending.push(k);
            for &(j, _) in &plan.steps[plan.ptr[k]..plan.ptr[k + 1]] {
                while pending.last().is_some_and(|&i| i > j as usize) {
                    until[pending.pop().unwrap()] = k;
                }
            }
        }
        Self::split(0, n, &until, &plan.ptr, 0)
    }

    fn split(
        lo: usize,
        hi: usize,
        until: &[usize],
        ptr: &[usize],
        depth: usize,
    ) -> Option<Box<Self>> {
        if depth >= 12 || ptr[hi] - ptr[lo] < 16_384 {
            return None;
        }
        // Prefer balanced independent work. Zero-degree vertices around
        // a large connected component must not hide interior parallelism.
        let mut best = 2048;
        let mut cut = None;
        for i in lo + 1..hi {
            let end = until[i].min(hi);
            let gain = (ptr[i] - ptr[lo]).min(ptr[end] - ptr[i]);
            if gain > best {
                best = gain;
                cut = Some((i, end));
            }
        }
        let (mid, end) = cut?;
        Some(Box::new(Self {
            mid,
            end,
            left: Self::split(lo, mid, until, ptr, depth + 1),
            right: Self::split(mid, end, until, ptr, depth + 1),
        }))
    }
}
// For one RHS, split on the same closed intervals as factorization.
// Forward substitution gathers each row in original CSC column order.
// Back substitution consumes separator entries before either child starts.
// Each slot has a single writer and rayon::join supplies the synchronization.
struct TriangularPlan {
    incoming: Vec<(u32, u32)>,
    x: Vec<std::sync::atomic::AtomicU64>,
}
impl TriangularPlan {
    fn new(ptr: &[usize], steps: &[(u32, u32)]) -> Self {
        let mut incoming = steps.to_vec();
        for range in ptr.windows(2) {
            incoming[range[0]..range[1]].sort_unstable_by_key(|a| a.0);
        }
        Self {
            incoming,
            x: (1..ptr.len()).map(|_| Default::default()).collect(),
        }
    }
    #[inline]
    fn get(&self, i: usize) -> f64 {
        f64::from_bits(self.x[i].load(std::sync::atomic::Ordering::Relaxed))
    }
    #[inline]
    fn set(&self, i: usize, v: f64) {
        self.x[i].store(v.to_bits(), std::sync::atomic::Ordering::Relaxed)
    }
}

struct Substitution<'a> {
    plan: &'a TriangularPlan,
    col: &'a [usize],
    row: &'a [usize],
    l: &'a [f64],
    ptr: &'a [usize],
    perm: &'a [usize],
}
impl Substitution<'_> {
    fn forward(&self, start: usize, end: usize, fork: Option<&Fork>, rhs: &[f64]) {
        let mut first = start;
        if let Some(f) = fork {
            rayon::join(
                || self.forward(start, f.mid, f.left.as_deref(), rhs),
                || self.forward(f.mid, f.end, f.right.as_deref(), rhs),
            );
            first = f.end;
        }
        for j in first..end {
            let mut v = rhs[self.perm[j]];
            for &(i, p) in &self.plan.incoming[self.ptr[j]..self.ptr[j + 1]] {
                v -= self.l[p as usize] * self.plan.get(i as usize);
            }
            self.plan.set(j, v);
        }
    }
    fn backward(&self, start: usize, end: usize, fork: Option<&Fork>) {
        for j in (fork.map_or(start, |f| f.end)..end).rev() {
            let diag = self.col[j];
            let range = diag + 1..self.col[j + 1];
            let mut sum = 0.;
            for (&i, &v) in self.row[range.clone()].iter().zip(&self.l[range]).rev() {
                sum += v * self.plan.get(i);
            }
            self.plan
                .set(j, self.plan.get(j) * self.l[diag].recip() - sum);
        }
        if let Some(f) = fork {
            rayon::join(
                || self.backward(start, f.mid, f.left.as_deref()),
                || self.backward(f.mid, f.end, f.right.as_deref()),
            );
        }
    }
    fn solve(&self, fork: Option<&Fork>, rhs: &[f64], out: &mut [f64]) {
        self.forward(0, rhs.len(), fork, rhs);
        self.backward(0, rhs.len(), fork);
        for (i, &j) in self.perm.iter().enumerate() {
            out[j] = self.plan.get(i);
        }
    }
}

struct Numeric<'a> {
    a: &'a OrderedTriangle,
    col: &'a [usize],
    row: &'a [usize],
    ptr: &'a [usize],
    steps: &'a [(u32, u32)],
    prefix: &'a [usize],
}
impl Numeric<'_> {
    fn visit(
        &self,
        base: usize,
        fork: Option<&Fork>,
        x: &mut [f64],
        l: &mut [f64],
    ) -> Result<(), String> {
        let offset = self.col[base];
        let mut first = base;
        if let Some(f) = fork {
            let (x1, x2) = x[..f.end - base].split_at_mut(f.mid - base);
            let (l1, l2) = l[..self.col[f.end] - offset].split_at_mut(self.col[f.mid] - offset);
            let (left, right) = rayon::join(
                || self.visit(base, f.left.as_deref(), x1, l1),
                || self.visit(f.mid, f.right.as_deref(), x2, l2),
            );
            left?;
            right?;
            first = f.end;
        }
        let Self {
            a,
            col,
            row,
            ptr,
            steps,
            prefix,
        } = self;
        for k in first..base + x.len() {
            for pos in a.cols[k]..a.cols[k + 1] {
                x[a.rows[pos] - base] += a.values[pos];
            }
            let mut d = std::mem::take(&mut x[k - base]);
            for &(j, p) in &steps[ptr[k]..ptr[k + 1]] {
                let (j, p) = (j as usize, p as usize);
                let start = col[j];
                let v = std::mem::take(&mut x[j - base]);
                let e = v * l[start - offset].recip();
                let mut i = start + 1;
                if p >= i + 8 && prefix[j] >= i + 8 {
                    let end = p.min(prefix[j]);
                    for (z, &lij) in x[j - base + 1..j - base + 1 + end - i]
                        .iter_mut()
                        .zip(&l[i - offset..end - offset])
                    {
                        *z -= lij * v;
                    }
                    i = end;
                }
                for (&r, &lij) in row[i..p].iter().zip(&l[i - offset..p - offset]) {
                    x[r - base] -= lij * v;
                }
                d -= e * v;
                l[p - offset] = e;
            }
            if a.signs[k] > 0 && d <= PIVOT_EPSILON {
                d = PIVOT_DELTA;
            }
            if a.signs[k] < 0 && d >= -PIVOT_EPSILON {
                d = -PIVOT_DELTA;
            }
            if !d.is_finite() || d == 0. {
                x.fill(0.);
                return Err(format!("Invalid LDL pivot at {k}"));
            }
            l[col[k] - offset] = d;
        }
        Ok(())
    }
}

/// Augmented system solver using faer's sparse LDLT factorization.
///
/// Solves the quasi-definite system:
/// ```text
/// [-D⁻¹   A^T] [dx]   [r1]
/// [ A    δ·I ] [dy] = [r2]
/// ```
///
/// The LDLT factorization with sign-aware dynamic regularization handles
/// the indefiniteness of this system.
pub struct AugmentedSystemSolver {
    /// Number of primal variables (n).
    n: usize,
    /// Number of constraints (m).
    m: usize,
    /// Symbolic factorization (computed once from the sparsity pattern, reused).
    symbolic: faer::sparse::linalg::cholesky::SymbolicCholesky<usize>,
    /// Numeric factorization values (L factor in LDLT).
    l_values: Vec<f64>,
    ordered: OrderedTriangle,
    reach: Option<ReachPlan>,
    par: faer::Par,
    /// The augmented matrix stored in lower-triangle CSC format (our CscMatrix).
    /// Updated each factorization with new D⁻¹ values.
    aug_col_ptrs: Vec<usize>,
    aug_row_indices: Vec<usize>,
    aug_values: Vec<f64>,
    /// Reusable factorization scratch memory.
    factor_mem: MemBuffer,
    /// Reusable solve scratch memory and iterative-refinement buffers.
    solve_mem: MemBuffer,
    residual: Vec<f64>,
    correction: Vec<f64>,
}

use crate::ordering::{FactorError, check_storage};

impl AugmentedSystemSolver {
    /// Map the changing strict-upper entries of a symmetric primal block
    /// to both its original residual matrix and its permuted factor input.
    /// Called once per symbolic analysis. No hashing during Newton steps.
    pub(crate) fn coupling_slots(
        &self,
        edges: &[(usize, usize, f64)],
    ) -> Result<Vec<(usize, usize)>, String> {
        let mut ids = std::collections::HashMap::with_capacity(edges.len());
        for (k, &(i, j, _)) in edges.iter().enumerate() {
            if i >= j || j >= self.n || ids.insert((i, j), k).is_some() {
                return Err("invalid primal coupling pattern".into());
            }
        }
        let mut slots = vec![(usize::MAX, usize::MAX); edges.len()];
        let perm = self
            .symbolic
            .perm()
            .ok_or("missing symmetric permutation")?;
        let order = perm.arrays().0;
        for j in 0..self.n {
            for p in self.aug_col_ptrs[j] + 1..self.aug_col_ptrs[j + 1] {
                let i = self.aug_row_indices[p];
                if i >= self.n {
                    break;
                }
                if let Some(&k) = ids.get(&(j, i)) {
                    slots[k].0 = p;
                }
            }
        }
        for (j, &u) in order.iter().enumerate() {
            if u >= self.n {
                continue;
            }
            for p in self.ordered.cols[j]..self.ordered.cols[j + 1] {
                let v = order[self.ordered.rows[p]];
                if v < self.n
                    && u != v
                    && let Some(&k) = ids.get(&(u.min(v), u.max(v)))
                {
                    slots[k].1 = p;
                }
            }
        }
        if slots
            .iter()
            .any(|&(a, b)| a == usize::MAX || b == usize::MAX)
        {
            return Err("incomplete primal coupling pattern".into());
        }
        Ok(slots)
    }

    pub(crate) fn set_couplings(
        &mut self,
        slots: &[(usize, usize)],
        edges: &[(usize, usize, f64)],
    ) {
        assert_eq!(slots.len(), edges.len());
        for (&(a, b), &(_, _, v)) in slots.iter().zip(edges) {
            self.aug_values[a] = -v;
            self.ordered.values[b] = -v;
        }
    }

    /// Create a new augmented system solver for the given constraint matrix A.
    ///
    /// This performs symbolic factorization once based on the sparsity pattern
    /// of A. The numeric factorization is deferred to `factorize()`.
    ///
    /// # Arguments
    /// * `a_csc` - The constraint matrix A in CSC format (m x n)
    /// * `n` - Number of primal variables (columns of A)
    /// * `m` - Number of constraints (rows of A)
    pub fn new(a_csc: &CscMatrix, n: usize, m: usize) -> Result<Self, String> {
        Self::with_couplings(a_csc, n, m, &[])
    }

    /// The strict upper triangle of Q maps to the fixed lower entries
    /// of -Q. Factorization only updates the diagonal in later iterations.
    pub(crate) fn with_couplings(
        a_csc: &CscMatrix,
        n: usize,
        m: usize,
        edges: &[(usize, usize, f64)],
    ) -> Result<Self, String> {
        Self::with_budget(a_csc, n, m, edges, usize::MAX).map_err(|e| e.to_string())
    }

    pub(crate) fn with_budget(
        a_csc: &CscMatrix,
        n: usize,
        m: usize,
        edges: &[(usize, usize, f64)],
        budget: usize,
    ) -> Result<Self, FactorError> {
        assert_eq!(a_csc.num_rows, m);
        assert_eq!(a_csc.num_cols, n);

        let dim = n + m;
        if dim == 0 {
            return Err(FactorError::Analysis(
                "Augmented system has zero dimension".into(),
            ));
        }

        // Build the augmented matrix sparsity pattern (lower triangle).
        // We use placeholder values; the actual values are set in factorize().
        let (aug_col_ptrs, aug_row_indices, aug_values) =
            build_augmented_lower_triangle(a_csc, n, m, &vec![1.0; n], 1e-8, edges);

        // Build faer symbolic CSC reference for the augmented pattern.
        let sym_ref = unsafe {
            faer::sparse::SymbolicSparseColMatRef::<usize>::new_unchecked(
                dim,
                dim,
                &aug_col_ptrs,
                None,
                &aug_row_indices,
            )
        };

        let symbolic = crate::ordering::symbolic(sym_ref, &aug_col_ptrs, &aug_row_indices)?;

        let par = faer_par();
        let factor_req = match symbolic.raw() {
            SymbolicCholeskyRaw::Simplicial(_) => {
                simplicial::factorize_simplicial_numeric_ldlt_scratch::<usize, f64>(dim)
            }
            SymbolicCholeskyRaw::Supernodal(s) => {
                supernodal::factorize_supernodal_numeric_ldlt_scratch::<usize, f64>(
                    s,
                    par,
                    Default::default(),
                )
            }
        };
        let solve_req = symbolic.solve_in_place_scratch::<f64>(1, par);
        check_storage(
            symbolic.len_val(),
            factor_req.size_bytes(),
            solve_req.size_bytes(),
            budget,
        )?;

        let matrix = faer::sparse::SparseColMatRef::new(sym_ref, &aug_values);
        let ordered = OrderedTriangle::new(&symbolic, matrix, n)?;
        let reach = match symbolic.raw() {
            SymbolicCholeskyRaw::Simplicial(s) if dim >= 4096 => {
                ReachPlan::build(&ordered, s.col_ptr(), s.row_idx())
            }
            _ => None,
        };
        let l_values = vec![0.0f64; symbolic.len_val()];
        let factor_mem = MemBuffer::new(factor_req);
        let solve_mem = MemBuffer::new(solve_req);

        Ok(Self {
            n,
            m,
            symbolic,
            l_values,
            ordered,
            reach,
            par,
            aug_col_ptrs,
            aug_row_indices,
            aug_values,
            factor_mem,
            solve_mem,
            residual: vec![0.0; dim],
            correction: vec![0.0; dim],
        })
    }

    /// Perform numeric LDLT factorization with current D⁻¹ values.
    ///
    /// Updates the augmented matrix values and factorizes:
    /// ```text
    /// K = [-diag(d_inv)    A^T  ]
    ///     [    A         δ·I     ]
    /// ```
    ///
    /// # Arguments
    /// * `a_csc` - The constraint matrix A (same sparsity as in `new`)
    /// * `d_inv` - The diagonal D⁻¹ = s/x values (length n)
    /// * `delta` - Dual regularization parameter (small positive value)
    pub fn factorize(
        &mut self,
        a_csc: &CscMatrix,
        d_inv: &[f64],
        delta: f64,
    ) -> Result<(), String> {
        let _ = a_csc;
        assert_eq!(d_inv.len(), self.n);
        for j in 0..self.n {
            self.aug_values[self.aug_col_ptrs[j]] = -d_inv[j];
        }
        for i in 0..self.m {
            self.aug_values[self.aug_col_ptrs[self.n + i]] = delta;
        }
        self.factorize_numeric()
    }

    /// Perform numeric LDLT factorization with arbitrary per-row positive diagonal
    /// `row_diag` (length `m`), enabling algebraic elimination of inequality slacks.
    pub fn factorize_with_row_diag(
        &mut self,
        d_inv: &[f64],
        row_diag: &[f64],
    ) -> Result<(), String> {
        assert_eq!(d_inv.len(), self.n);
        assert_eq!(row_diag.len(), self.m);
        for j in 0..self.n {
            self.aug_values[self.aug_col_ptrs[j]] = -d_inv[j];
        }
        for i in 0..self.m {
            self.aug_values[self.aug_col_ptrs[self.n + i]] = row_diag[i];
        }
        self.factorize_numeric()
    }

    fn factorize_numeric(&mut self) -> Result<(), String> {
        use faer::linalg::cholesky::ldlt::factor::LdltRegularization;
        for (j, &slot) in self.ordered.diagonal.iter().enumerate() {
            self.ordered.values[slot] = self.aug_values[self.aug_col_ptrs[j]];
        }
        if let (Some(plan), SymbolicCholeskyRaw::Simplicial(s)) =
            (&mut self.reach, self.symbolic.raw())
        {
            return plan.numeric(&self.ordered, s.col_ptr(), s.row_idx(), &mut self.l_values);
        }
        let a = self.ordered.as_ref();
        let reg = LdltRegularization {
            dynamic_regularization_signs: Some(&self.ordered.signs),
            dynamic_regularization_delta: PIVOT_DELTA,
            dynamic_regularization_epsilon: PIVOT_EPSILON,
        };
        let stack = MemStack::new(&mut self.factor_mem);
        match self.symbolic.raw() {
            SymbolicCholeskyRaw::Simplicial(s) => {
                simplicial::factorize_simplicial_numeric_ldlt(&mut self.l_values, a, reg, s, stack)
                    .map_err(|e| format!("Augmented LDLT factorization failed: {e:?}"))?;
            }
            SymbolicCholeskyRaw::Supernodal(s) => {
                supernodal::factorize_supernodal_numeric_ldlt(
                    &mut self.l_values,
                    a,
                    reg,
                    s,
                    self.par,
                    stack,
                    Default::default(),
                )
                .map_err(|e| format!("Augmented LDLT factorization failed: {e:?}"))?;
            }
        }
        Ok(())
    }

    /// Allocation-free solve with iterative refinement using cached buffers.
    pub fn solve_mut(&mut self, rhs: &[f64], out: &mut [f64]) {
        self.solve_direction(rhs, out, true)
    }

    pub(crate) fn solve_direction(&mut self, rhs: &[f64], out: &mut [f64], refine: bool) {
        let dim = self.n + self.m;
        assert_eq!(rhs.len(), dim);
        assert_eq!(out.len(), dim);
        if dim == 0 {
            return;
        }

        let par = faer_par();
        let req = self.symbolic.solve_in_place_scratch::<f64>(1, par);
        if self.solve_mem.len() < req.size_bytes() {
            self.solve_mem = MemBuffer::new(req);
        }

        let mut apply = |rhs: &[f64], dst: &mut [f64]| {
            if let (Some(plan), SymbolicCholeskyRaw::Simplicial(s)) =
                (&self.reach, self.symbolic.raw())
                && let Some(triangular) = &plan.triangular
            {
                Substitution {
                    plan: triangular,
                    col: s.col_ptr(),
                    row: s.row_idx(),
                    l: &self.l_values,
                    ptr: &plan.ptr,
                    perm: self.symbolic.perm().unwrap().arrays().0,
                }
                .solve(plan.fork.as_deref(), rhs, dst);
                return;
            }
            dst.copy_from_slice(rhs);
            let rhs_mat = faer::MatMut::from_column_major_slice_mut(dst, dim, 1);
            let ldlt_ref = faer::sparse::linalg::cholesky::LdltRef::<usize, f64>::new(
                &self.symbolic,
                &self.l_values,
            );
            ldlt_ref.solve_in_place_with_conj(
                faer::Conj::No,
                rhs_mat,
                par,
                &mut MemStack::new(&mut self.solve_mem),
            );
        };
        apply(rhs, out);

        if !refine {
            return;
        }
        crate::refine::refine(
            rhs,
            out,
            &mut self.residual,
            &mut self.correction,
            1e-11,
            |x, ax| {
                ax.fill(0.);
                for j in 0..dim {
                    for p in self.aug_col_ptrs[j]..self.aug_col_ptrs[j + 1] {
                        let i = self.aug_row_indices[p];
                        let v = self.aug_values[p];
                        ax[i] += v * x[j];
                        if i != j {
                            ax[j] += v * x[i];
                        }
                    }
                }
            },
            apply,
        );
    }

    /// Solve the augmented system K * [dx; dy] = [rhs_x; rhs_y] with
    /// iterative refinement for improved accuracy.
    ///
    /// Performs 1-2 steps of iterative refinement:
    /// 1. Solve K * x = rhs
    /// 2. Compute residual r = rhs - K * x
    /// 3. Solve K * dx = r
    /// 4. Update x += dx
    ///
    /// # Arguments
    /// * `rhs` - Right-hand side vector of length n+m.
    /// * `out` - Output solution vector of length n+m.
    pub fn solve(&self, rhs: &[f64], out: &mut [f64]) {
        let dim = self.n + self.m;
        assert_eq!(rhs.len(), dim);
        assert_eq!(out.len(), dim);

        if dim == 0 {
            return;
        }

        // Initial solve: K * out = rhs
        self.solve_direct(rhs, out);

        // Iterative refinement (up to 2 steps)
        let mut residual = vec![0.0; dim];
        let mut correction = vec![0.0; dim];

        crate::refine::refine(
            rhs,
            out,
            &mut residual,
            &mut correction,
            1e-11,
            |x, ax| self.symmetric_matvec(x, ax),
            |r, dx| self.solve_direct(r, dx),
        );
    }

    /// Direct LDLT solve without iterative refinement.
    fn solve_direct(&self, rhs: &[f64], out: &mut [f64]) {
        let dim = self.n + self.m;
        out.copy_from_slice(rhs);

        {
            let rhs_mat = faer::MatMut::from_column_major_slice_mut(out, dim, 1);

            let ldlt_ref = faer::sparse::linalg::cholesky::LdltRef::<usize, f64>::new(
                &self.symbolic,
                &self.l_values,
            );

            let par = faer_par();
            let scratch_req = self.symbolic.solve_in_place_scratch::<f64>(1, par);
            let mut mem = faer::dyn_stack::MemBuffer::new(scratch_req);

            ldlt_ref.solve_in_place_with_conj(
                faer::Conj::No,
                rhs_mat,
                par,
                &mut faer::dyn_stack::MemStack::new(&mut mem),
            );
        }
    }

    /// Compute y = K * x using the lower-triangle CSC representation.
    ///
    /// Since K is symmetric and stored as lower triangle, for each entry
    /// K[i,j] in the lower triangle (i >= j): y[i] += K[i,j] * x[j]
    /// and y[j] += K[i,j] * x[i] (unless i == j).
    fn symmetric_matvec(&self, x: &[f64], y: &mut [f64]) {
        let dim = self.n + self.m;
        y[..dim].fill(0.0);

        for j in 0..dim {
            let start = self.aug_col_ptrs[j];
            let end = self.aug_col_ptrs[j + 1];
            for p in start..end {
                let i = self.aug_row_indices[p];
                let v = self.aug_values[p];
                y[i] += v * x[j];
                if i != j {
                    y[j] += v * x[i];
                }
            }
        }
    }

    /// Returns the dimension of the augmented system (n + m).
    pub fn dimension(&self) -> usize {
        self.n + self.m
    }

    /// Returns the number of primal variables.
    pub fn num_primal(&self) -> usize {
        self.n
    }

    /// Returns the number of constraints.
    pub fn num_dual(&self) -> usize {
        self.m
    }
}

/// Compact dual-reduced SQD solver for tall inequality LPs (`m_ineq >> n_vars`).
///
/// Eliminates selected inequality rows (`i` with slack `s_i`, weight `w_i = theta_s[i]^{-1}`)
/// into the `n_vars x n_vars` top-left block, leaving a much smaller `(n_vars + m_eq)`
/// symmetric quasi-definite system:
///
/// ```text
/// [ -(diag(d_inv) + A_ineq^T diag(w) A_ineq)   A_eq^T ] [ dx    ] = [ r_x_eff ]
/// [ A_eq                                       delta I ] [ dy_eq ]   [ r_y_eq  ]
/// ```
pub struct CompactDualSolver {
    n_vars: usize,
    m_eq: usize,
    eq_rows: Vec<usize>,
    ineq_rows: Vec<usize>,
    ineq_row_ptrs: Vec<usize>,
    ineq_col_indices: Vec<usize>,
    ineq_values: Vec<f64>,
    /// CSC of A_ineq (column -> list of `(ineq_row, a_ij)`), for O(1) scatter assembly.
    ineq_col_ptrs: Vec<usize>,
    ineq_col_row_idx: Vec<usize>,
    ineq_col_vals: Vec<f64>,
    /// Reusable dense accumulator of length `n_vars` for O(1) scatter.
    accum: crate::assembly::Scatter,
    col_ptrs: Vec<usize>,
    row_indices: Vec<usize>,
    values: Vec<f64>,
    symbolic: faer::sparse::linalg::cholesky::SymbolicCholesky<usize>,
    l_values: Vec<f64>,
    signs: Vec<i8>,
    factor_mem: MemBuffer,
    solve_mem: MemBuffer,
    residual: Vec<f64>,
    correction: Vec<f64>,
}

impl CompactDualSolver {
    /// Build static sparsity pattern and symbolic LDLT factorization.
    /// Set `is_ineq[i]` to eliminate a short inequality. The remaining
    /// rows may include inequalities with a separate slack diagonal.
    pub fn new(a_orig: &CscMatrix, is_ineq: &[bool]) -> Result<Self, String> {
        Self::with_budget(a_orig, is_ineq, usize::MAX).map_err(|e| e.to_string())
    }

    pub(crate) fn with_budget(
        a_orig: &CscMatrix,
        is_ineq: &[bool],
        budget: usize,
    ) -> Result<Self, FactorError> {
        let m = a_orig.num_rows;
        let n_vars = a_orig.num_cols;
        assert_eq!(is_ineq.len(), m);

        let mut eq_rows = Vec::new();
        let mut ineq_rows = Vec::new();
        let mut row_to_eq = vec![usize::MAX; m];
        let mut row_to_ineq = vec![usize::MAX; m];
        for (i, &ineq) in is_ineq.iter().enumerate() {
            if ineq {
                row_to_ineq[i] = ineq_rows.len();
                ineq_rows.push(i);
            } else {
                row_to_eq[i] = eq_rows.len();
                eq_rows.push(i);
            }
        }
        let m_eq = eq_rows.len();
        let m_ineq = ineq_rows.len();
        let dim = n_vars + m_eq;
        if dim == 0 {
            return Err(FactorError::Analysis(
                "CompactDualSolver has zero dimension".into(),
            ));
        }

        // Build CSR of A_ineq (rows 0..m_ineq, cols 0..n_vars)
        let mut ineq_row_counts = vec![0usize; m_ineq];
        for j in 0..n_vars {
            for p in a_orig.col_ptrs[j]..a_orig.col_ptrs[j + 1] {
                let ir = row_to_ineq[a_orig.row_indices[p]];
                if ir != usize::MAX && a_orig.values[p] != 0.0 {
                    ineq_row_counts[ir] += 1;
                }
            }
        }
        let mut ineq_row_ptrs = vec![0usize; m_ineq + 1];
        for ir in 0..m_ineq {
            ineq_row_ptrs[ir + 1] = ineq_row_ptrs[ir] + ineq_row_counts[ir];
        }
        let total_ineq_nnz = ineq_row_ptrs[m_ineq];
        let mut ineq_col_indices = vec![0usize; total_ineq_nnz];
        let mut ineq_values = vec![0.0_f64; total_ineq_nnz];
        let mut cursor = ineq_row_ptrs[..m_ineq].to_vec();
        for j in 0..n_vars {
            for p in a_orig.col_ptrs[j]..a_orig.col_ptrs[j + 1] {
                let ir = row_to_ineq[a_orig.row_indices[p]];
                if ir != usize::MAX && a_orig.values[p] != 0.0 {
                    let pos = cursor[ir];
                    ineq_col_indices[pos] = j;
                    ineq_values[pos] = a_orig.values[p];
                    cursor[ir] += 1;
                }
            }
        }

        let mut ineq_col_ptrs = Vec::with_capacity(n_vars + 1);
        let mut ineq_col_row_idx = Vec::with_capacity(total_ineq_nnz);
        let mut ineq_col_vals = Vec::with_capacity(total_ineq_nnz);
        for j in 0..n_vars {
            ineq_col_ptrs.push(ineq_col_row_idx.len());
            for p in a_orig.col_ptrs[j]..a_orig.col_ptrs[j + 1] {
                let ir = row_to_ineq[a_orig.row_indices[p]];
                if ir != usize::MAX && a_orig.values[p] != 0.0 {
                    ineq_col_row_idx.push(ir);
                    ineq_col_vals.push(a_orig.values[p]);
                }
            }
        }
        ineq_col_ptrs.push(ineq_col_row_idx.len());

        let mut col_ptrs = Vec::with_capacity(dim + 1);
        let mut row_indices = Vec::new();
        let mut eq_entries = Vec::new();
        let mut marker = vec![usize::MAX; n_vars];
        let mut col_rows: Vec<usize> = Vec::with_capacity(128);
        let mut eq_col_pairs: Vec<(usize, f64)> = Vec::new();

        for j in 0..n_vars {
            col_ptrs.push(row_indices.len());
            col_rows.clear();
            marker[j] = j;
            col_rows.push(j);
            for p_c in ineq_col_ptrs[j]..ineq_col_ptrs[j + 1] {
                let ir = ineq_col_row_idx[p_c];
                for p in ineq_row_ptrs[ir]..ineq_row_ptrs[ir + 1] {
                    let k = ineq_col_indices[p];
                    if k >= j && marker[k] != j {
                        marker[k] = j;
                        col_rows.push(k);
                    }
                }
            }
            col_rows.sort_unstable();
            row_indices.extend_from_slice(&col_rows);

            eq_col_pairs.clear();
            for p in a_orig.col_ptrs[j]..a_orig.col_ptrs[j + 1] {
                let er = row_to_eq[a_orig.row_indices[p]];
                if er != usize::MAX && a_orig.values[p] != 0.0 {
                    eq_col_pairs.push((n_vars + er, a_orig.values[p]));
                }
            }
            eq_col_pairs.sort_unstable_by_key(|&(row, _)| row);
            for &(row, val) in &eq_col_pairs {
                let pos = row_indices.len();
                row_indices.push(row);
                eq_entries.push((pos, val));
            }
        }

        for er in 0..m_eq {
            col_ptrs.push(row_indices.len());
            row_indices.push(n_vars + er);
        }
        col_ptrs.push(row_indices.len());

        let mut values = vec![0.0_f64; row_indices.len()];
        for &(pos, val) in &eq_entries {
            values[pos] = val;
        }

        let sym_ref = unsafe {
            faer::sparse::SymbolicSparseColMatRef::<usize>::new_unchecked(
                dim,
                dim,
                &col_ptrs,
                None,
                &row_indices,
            )
        };
        let symbolic = crate::ordering::symbolic(sym_ref, &col_ptrs, &row_indices)?;

        let mut signs = vec![-1i8; dim];
        for s in &mut signs[n_vars..dim] {
            *s = 1;
        }

        let par = faer_par();
        let factor_req = symbolic.factorize_numeric_ldlt_scratch::<f64>(par, Default::default());
        let solve_req = symbolic.solve_in_place_scratch::<f64>(1, par);
        check_storage(
            symbolic.len_val(),
            factor_req.size_bytes(),
            solve_req.size_bytes(),
            budget,
        )?;
        let l_values = vec![0.0_f64; symbolic.len_val()];
        let factor_mem = MemBuffer::new(factor_req);
        let solve_mem = MemBuffer::new(solve_req);

        Ok(Self {
            n_vars,
            m_eq,
            eq_rows,
            ineq_rows,
            ineq_row_ptrs,
            ineq_col_indices,
            ineq_values,
            ineq_col_ptrs,
            ineq_col_row_idx,
            ineq_col_vals,
            accum: Default::default(),
            col_ptrs,
            row_indices,
            values,
            symbolic,
            l_values,
            signs,
            factor_mem,
            solve_mem,
            residual: vec![0.0; dim],
            correction: vec![0.0; dim],
        })
    }

    pub fn eq_rows(&self) -> &[usize] {
        &self.eq_rows
    }

    pub fn ineq_rows(&self) -> &[usize] {
        &self.ineq_rows
    }

    /// Assemble `-(diag(d_inv) + A_ineq^T diag(w_ineq) A_ineq)` + `A_eq` + `delta I`
    /// and run numeric LDLT factorization.
    pub fn factorize(
        &mut self,
        d_inv: &[f64],
        w_ineq: &[f64],
        delta_eq: f64,
    ) -> Result<(), String> {
        self.factorize_diagonal(d_inv, w_ineq, |_| delta_eq)
    }

    /// Retained inequalities contribute their eliminated slack diagonal
    /// to the dual block. True equalities need only dual regularization.
    pub(crate) fn factorize_diagonal(
        &mut self,
        d_inv: &[f64],
        w_ineq: &[f64],
        diagonal: impl Fn(usize) -> f64,
    ) -> Result<(), String> {
        let n_vars = self.n_vars;
        let m_eq = self.m_eq;
        let dim = n_vars + m_eq;
        assert_eq!(d_inv.len(), n_vars);
        assert_eq!(w_ineq.len(), self.ineq_rows.len());

        // Column-by-column O(1) scatter into `accum` (no linear scans in row_indices).
        self.accum.fill(
            &self.col_ptrs[..=n_vars],
            &mut self.values,
            |j, accum, out| {
                let c_start = self.col_ptrs[j];
                let c_end = self.col_ptrs[j + 1];
                // Scatter -(A_ineq^T W A_ineq)[:, j] for rows k >= j
                for p_c in self.ineq_col_ptrs[j]..self.ineq_col_ptrs[j + 1] {
                    let ir = self.ineq_col_row_idx[p_c];
                    let w = w_ineq[ir];
                    if w == 0.0 {
                        continue;
                    }
                    let w_aj = -w * self.ineq_col_vals[p_c];
                    let r_start = self.ineq_row_ptrs[ir];
                    let r_end = self.ineq_row_ptrs[ir + 1];
                    let cols = &self.ineq_col_indices[r_start..r_end];
                    let vals = &self.ineq_values[r_start..r_end];
                    // Rows in CSR are strictly sorted by col index, so binary-search `j`
                    // or scan from the end (k >= j) to skip all k < j immediately.
                    let mut idx = cols.len();
                    while idx > 0 {
                        idx -= 1;
                        let k = cols[idx];
                        if k < j {
                            break;
                        }
                        accum[k] += w_aj * vals[idx];
                    }
                }
                accum[j] -= d_inv[j];
                for p in c_start..c_end {
                    let r = self.row_indices[p];
                    if r < n_vars {
                        out[p - c_start] = accum[r];
                        accum[r] = 0.0;
                    } else {
                        break;
                    }
                }
            },
        );
        for er in 0..m_eq {
            self.values[self.col_ptrs[n_vars + er]] = diagonal(er);
        }

        let sym_ref = unsafe {
            faer::sparse::SymbolicSparseColMatRef::<usize>::new_unchecked(
                dim,
                dim,
                &self.col_ptrs,
                None,
                &self.row_indices,
            )
        };
        let mat_ref = faer::sparse::SparseColMatRef::<usize, f64>::new(sym_ref, &self.values);

        use faer::linalg::cholesky::ldlt::factor::LdltRegularization;
        let par = faer_par();
        let params = Default::default();
        let scratch_req = self
            .symbolic
            .factorize_numeric_ldlt_scratch::<f64>(par, params);
        if self.factor_mem.len() < scratch_req.size_bytes() {
            self.factor_mem = MemBuffer::new(scratch_req);
        }
        self.l_values.fill(0.0);

        let regularization = LdltRegularization {
            dynamic_regularization_signs: Some(&self.signs),
            dynamic_regularization_delta: 1e-10,
            dynamic_regularization_epsilon: 1e-14,
        };
        self.symbolic
            .factorize_numeric_ldlt(
                &mut self.l_values,
                mat_ref,
                faer::Side::Lower,
                regularization,
                par,
                &mut MemStack::new(&mut self.factor_mem),
                params,
            )
            .map_err(|e| format!("CompactDual LDLT factorization failed: {e:?}"))?;
        Ok(())
    }

    /// Solve the compact SQD system with up to 2 steps of residual-guarded iterative refinement.
    pub fn solve_mut(&mut self, rhs: &[f64], out: &mut [f64]) {
        let dim = self.n_vars + self.m_eq;
        assert_eq!(rhs.len(), dim);
        assert_eq!(out.len(), dim);
        if dim == 0 {
            return;
        }
        let par = faer_par();
        let scratch_req = self.symbolic.solve_in_place_scratch::<f64>(1, par);
        if self.solve_mem.len() < scratch_req.size_bytes() {
            self.solve_mem = MemBuffer::new(scratch_req);
        }
        out.copy_from_slice(rhs);
        {
            let rhs_mat = faer::MatMut::from_column_major_slice_mut(out, dim, 1);
            let ldlt_ref = faer::sparse::linalg::cholesky::LdltRef::<usize, f64>::new(
                &self.symbolic,
                &self.l_values,
            );
            ldlt_ref.solve_in_place_with_conj(
                faer::Conj::No,
                rhs_mat,
                par,
                &mut MemStack::new(&mut self.solve_mem),
            );
        }

        crate::refine::refine(
            rhs,
            out,
            &mut self.residual,
            &mut self.correction,
            1e-11,
            |x, ax| {
                ax.fill(0.);
                for j in 0..dim {
                    for p in self.col_ptrs[j]..self.col_ptrs[j + 1] {
                        let i = self.row_indices[p];
                        let v = self.values[p];
                        ax[i] += v * x[j];
                        if i != j {
                            ax[j] += v * x[i];
                        }
                    }
                }
            },
            |residual, trial| {
                trial.copy_from_slice(residual);
                let rhs_mat = faer::MatMut::from_column_major_slice_mut(trial, dim, 1);
                let ldlt_ref = faer::sparse::linalg::cholesky::LdltRef::<usize, f64>::new(
                    &self.symbolic,
                    &self.l_values,
                );
                ldlt_ref.solve_in_place_with_conj(
                    faer::Conj::No,
                    rhs_mat,
                    par,
                    &mut MemStack::new(&mut self.solve_mem),
                );
            },
        );
    }

    /// Compute `out_x += A_ineq^T * vec_ineq` (vec_ineq indexed by `0..m_ineq`).
    pub fn add_at_ineq(&self, vec_ineq: &[f64], out_x: &mut [f64]) {
        for (ir, &v) in vec_ineq.iter().enumerate() {
            if v == 0.0 {
                continue;
            }
            for p in self.ineq_row_ptrs[ir]..self.ineq_row_ptrs[ir + 1] {
                out_x[self.ineq_col_indices[p]] += v * self.ineq_values[p];
            }
        }
    }

    /// Compute `out_ineq[ir] = (A_ineq * x)[ir]` for `ir in 0..m_ineq`.
    pub fn mul_a_ineq(&self, x: &[f64], out_ineq: &mut [f64]) {
        for (ir, dst) in out_ineq.iter_mut().enumerate() {
            let mut sum = 0.0;
            for p in self.ineq_row_ptrs[ir]..self.ineq_row_ptrs[ir + 1] {
                sum += self.ineq_values[p] * x[self.ineq_col_indices[p]];
            }
            *dst = sum;
        }
    }
}

/// Build the lower triangle of the augmented matrix K in CSC format.
///
/// ```text
/// K = [-diag(d_inv)    A^T  ]   (symmetric, only lower triangle stored)
///     [    A         δ·I     ]
/// ```
///
/// Lower triangle means:
/// - For columns 0..n (primal block): diagonal entry -d_inv[j] at row j,
///   plus entries from A's column j at rows n+i for each nonzero A[i,j].
/// - For columns n..n+m (dual block): only diagonal entry δ at row n+i.
pub(crate) fn build_augmented_lower_triangle(
    a_csc: &CscMatrix,
    n: usize,
    m: usize,
    d_inv: &[f64],
    delta: f64,
    edges: &[(usize, usize, f64)],
) -> (Vec<usize>, Vec<usize>, Vec<f64>) {
    let dim = n + m;

    // Count nnz per column of the lower triangle.
    // Primal columns (0..n): 1 (diagonal) + nnz_in_col_j_of_A
    // Dual columns (n..n+m): 1 (diagonal)
    let mut col_ptrs = vec![0usize; dim + 1];

    for &(i, j, _) in edges {
        debug_assert!(i < j && j < n);
        col_ptrs[i + 1] += 1;
    }
    for j in 0..n {
        let col_nnz_a = a_csc.col_ptrs[j + 1] - a_csc.col_ptrs[j];
        col_ptrs[j + 1] += col_ptrs[j] + 1 + col_nnz_a; // diagonal + A entries
    }
    for i in 0..m {
        col_ptrs[n + i + 1] = col_ptrs[n + i] + 1; // just diagonal
    }

    let total_nnz = col_ptrs[dim];
    let mut row_indices = vec![0usize; total_nnz];
    let mut values = vec![0.0f64; total_nnz];

    if !edges.is_empty() {
        let mut next = col_ptrs[..n].to_vec();
        for &(i, j, v) in edges {
            next[i] += 1;
            row_indices[next[i]] = j;
            values[next[i]] = -v;
        }
    }
    // Fill primal columns (0..n).
    for j in 0..n {
        let offset = col_ptrs[j];

        // Diagonal entry: -d_inv[j] at row j
        row_indices[offset] = j;
        values[offset] = -d_inv[j];

        // Entries from A: for each nonzero A[i,j], place at row n+i
        let a_start = a_csc.col_ptrs[j];
        let a_end = a_csc.col_ptrs[j + 1];
        let start = col_ptrs[j + 1] - (a_end - a_start);
        for (k, p) in (a_start..a_end).enumerate() {
            let i = a_csc.row_indices[p];
            row_indices[start + k] = n + i;
            values[start + k] = a_csc.values[p];
        }
    }

    // Fill dual columns (n..n+m).
    for i in 0..m {
        let offset = col_ptrs[n + i];
        row_indices[offset] = n + i;
        values[offset] = delta;
    }

    (col_ptrs, row_indices, values)
}

/// Update the augmented matrix values in-place (same sparsity pattern).
///
/// This is called each iteration with new D⁻¹ values and delta.
#[allow(dead_code)]
fn update_augmented_values(
    values: &mut [f64],
    col_ptrs: &[usize],
    row_indices: &[usize],
    a_csc: &CscMatrix,
    n: usize,
    m: usize,
    d_inv: &[f64],
    delta: f64,
) {
    // Update primal columns (0..n).
    for j in 0..n {
        let offset = col_ptrs[j];

        // Diagonal: -d_inv[j]
        debug_assert_eq!(row_indices[offset], j);
        values[offset] = -d_inv[j];

        // A entries (values may have changed if A is scaled differently,
        // but for IPM the matrix A is fixed -- only D changes).
        let a_start = a_csc.col_ptrs[j];
        let a_end = a_csc.col_ptrs[j + 1];
        for (k, p) in (a_start..a_end).enumerate() {
            values[offset + 1 + k] = a_csc.values[p];
        }
    }

    // Update dual columns (n..n+m).
    for i in 0..m {
        let offset = col_ptrs[n + i];
        debug_assert_eq!(row_indices[offset], n + i);
        values[offset] = delta;
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parallel_reach_reuses_scratch_and_matches_serial_factors() {
        // Unequal paths, isolated columns and independent cycles. A few
        // linking rows force separator pivots after the disjoint subtrees.
        let n = 24576;
        let mut a = CscMatrix {
            num_rows: n + 1,
            num_cols: n,
            col_ptrs: vec![0],
            row_indices: vec![],
            values: vec![],
        };
        for j in 0..n {
            a.row_indices.push(j);
            a.values.push(1.);
            if j % 96 < 95 && j % 97 != 0 {
                a.row_indices.push(j + 1);
                a.values.push(-0.25);
            }
            if j % 960 == 10 {
                a.row_indices.push(n);
                a.values.push(0.5);
            }
            a.col_ptrs.push(a.values.len());
        }
        let run = |threads| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| {
                    let mut s = AugmentedSystemSolver::new(&a, n, n + 1).unwrap();
                    assert_eq!(s.reach.as_ref().unwrap().fork.is_some(), threads > 1);
                    let mut d = vec![1.; n];
                    s.factorize(&a, &d, 1e-6).unwrap();
                    let first = s.l_values.clone();
                    d[n / 2] = f64::NAN;
                    assert!(s.factorize(&a, &d, 1e-6).is_err());
                    for (j, v) in d.iter_mut().enumerate() {
                        *v = 0.1 + (j % 89) as f64 * 0.25;
                    }
                    s.factorize(&a, &d, 0.03).unwrap();
                    let rhs: Vec<_> = (0..2 * n + 1)
                        .map(|i| ((i * 41) % 53) as f64 / 11. - 2.)
                        .collect();
                    let mut expected = vec![0.; rhs.len()];
                    let mut got = expected.clone();
                    s.solve_direct(&rhs, &mut expected);
                    s.solve_direction(&rhs, &mut got, false);
                    assert!(expected == got);
                    s.solve_direction(&rhs, &mut got, true);
                    (first, s.l_values, got)
                })
        };
        let serial = run(1);
        let parallel = run(4);
        assert!(serial == parallel);
    }

    #[test]
    fn failed_reach_solve_does_not_poison_later_factors() {
        let a = CscMatrix {
            num_cols: 2300,
            num_rows: 2300,
            col_ptrs: (0..=2300).collect(),
            row_indices: (0..2300).collect(),
            values: vec![1.; 2300],
        };
        let mut s = AugmentedSystemSolver::new(&a, 2300, 2300).unwrap();
        assert!(s.reach.is_some());
        s.factorize(&a, &vec![2.; 2300], 1e-8).unwrap();
        let values = s.l_values.clone();
        let mut bad = vec![2.; 2300];
        bad[73] = f64::NAN;
        assert!(s.factorize(&a, &bad, 1e-8).is_err());
        s.factorize(&a, &vec![2.; 2300], 1e-8).unwrap();
        assert_eq!(values, s.l_values);
    }

    #[test]
    fn ordered_updates_match_faer_on_sparse_and_dense_systems() {
        use faer::linalg::cholesky::ldlt::factor::LdltRegularization;
        for &(m, n, width) in &[
            (17, 24, 3),
            (192, 216, 192),
            (2190, 2161, 3),
            (2304, 2304, 7),
        ] {
            let dim = m + n;
            let a = CscMatrix {
                num_rows: m,
                num_cols: n,
                col_ptrs: (0..=n).map(|j| j * width).collect(),
                row_indices: (0..n * width)
                    .map(|k| (k % width + k / width) % m)
                    .collect(),
                values: (0..n * width)
                    .map(|k| ((k * 13 % 97) as f64 - 40.) / 91.)
                    .collect(),
            };
            let mut system = AugmentedSystemSolver::new(&a, n, m).unwrap();
            if dim >= 4096 {
                assert!(system.reach.is_some());
            }
            let signs: Vec<i8> = (0..dim).map(|v| if v < n { -1 } else { 1 }).collect();
            let reg = LdltRegularization {
                dynamic_regularization_signs: Some(&signs),
                dynamic_regularization_delta: 1e-9,
                dynamic_regularization_epsilon: 1e-13,
            };
            for scale in [1., 1e-14, 1e8, 0.5] {
                let d: Vec<_> = (0..n).map(|j| scale * (1. + (j % 13) as f64)).collect();
                let r: Vec<_> = (0..m).map(|i| 0.01 + scale / (1 + i) as f64).collect();
                system.factorize_with_row_diag(&d, &r).unwrap();
                let pat = faer::sparse::SymbolicSparseColMatRef::new_unsorted_checked(
                    dim,
                    dim,
                    &system.aug_col_ptrs,
                    None,
                    &system.aug_row_indices,
                );
                let mat = faer::sparse::SparseColMatRef::new(pat, &system.aug_values);
                let mut values = vec![0.; system.l_values.len()];
                let mut scratch = MemBuffer::new(
                    system
                        .symbolic
                        .factorize_numeric_ldlt_scratch::<f64>(system.par, Default::default()),
                );
                system
                    .symbolic
                    .factorize_numeric_ldlt(
                        &mut values,
                        mat,
                        faer::Side::Lower,
                        reg,
                        system.par,
                        MemStack::new(&mut scratch),
                        Default::default(),
                    )
                    .unwrap();
                assert!(values.iter().zip(&system.l_values).all(|(a, b)| a == b));
            }
        }
    }

    /// Test the augmented system solver on a simple 1-constraint, 3-variable problem.
    ///
    /// A = [1, 1, 1] (1x3), so the augmented matrix is:
    /// [-d_inv[0]   0         0        1]
    /// [  0      -d_inv[1]    0        1]
    /// [  0         0      -d_inv[2]   1]
    /// [  1         1         1        δ]
    #[test]
    fn test_augmented_simple() {
        let a = CscMatrix {
            num_rows: 1,
            num_cols: 3,
            col_ptrs: vec![0, 1, 2, 3],
            row_indices: vec![0, 0, 0],
            values: vec![1.0, 1.0, 1.0],
        };

        let n = 3;
        let m = 1;

        let mut solver = AugmentedSystemSolver::new(&a, n, m).unwrap();

        // D⁻¹ = [2, 3, 4], delta = 0.001
        let d_inv = vec![2.0, 3.0, 4.0];
        let delta = 0.001;

        solver.factorize(&a, &d_inv, delta).unwrap();

        // Solve K * [dx; dy] = [1, 2, 3, 4]
        let rhs = vec![1.0, 2.0, 3.0, 4.0];
        let mut out = vec![0.0; 4];
        solver.solve(&rhs, &mut out);

        // Verify: K * out should equal rhs.
        // K (full, symmetric):
        // [-2    0    0    1]   [out[0]]   [1]
        // [ 0   -3    0    1] * [out[1]] = [2]
        // [ 0    0   -4    1]   [out[2]]   [3]
        // [ 1    1    1  0.001] [out[3]]   [4]
        let r0 = -2.0 * out[0] + out[3];
        let r1 = -3.0 * out[1] + out[3];
        let r2 = -4.0 * out[2] + out[3];
        let r3 = out[0] + out[1] + out[2] + 0.001 * out[3];

        assert!((r0 - 1.0).abs() < 1e-6, "r0 = {r0}, expected 1.0");
        assert!((r1 - 2.0).abs() < 1e-6, "r1 = {r1}, expected 2.0");
        assert!((r2 - 3.0).abs() < 1e-6, "r2 = {r2}, expected 3.0");
        assert!((r3 - 4.0).abs() < 1e-6, "r3 = {r3}, expected 4.0");
    }

    /// Test with a 2x3 constraint matrix.
    #[test]
    fn test_augmented_2x3() {
        // A = [1 0 2; 0 3 1] (2x3)
        let a = CscMatrix {
            num_rows: 2,
            num_cols: 3,
            col_ptrs: vec![0, 1, 2, 4],
            row_indices: vec![0, 1, 0, 1],
            values: vec![1.0, 3.0, 2.0, 1.0],
        };

        let n = 3;
        let m = 2;

        let mut solver = AugmentedSystemSolver::new(&a, n, m).unwrap();

        let d_inv = vec![1.0, 2.0, 0.5];
        let delta = 1e-6;

        solver.factorize(&a, &d_inv, delta).unwrap();

        // Test with a known RHS
        let rhs = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let mut out = vec![0.0; 5];
        solver.solve(&rhs, &mut out);

        // Verify K * out = rhs by computing the full matrix-vector product.
        // K (5x5, symmetric):
        // [-1    0    0    1    0  ]
        // [ 0   -2    0    0    3  ]
        // [ 0    0  -0.5   2    1  ]
        // [ 1    0    2    δ    0  ]
        // [ 0    3    1    0    δ  ]
        let check = [
            -1.0 * out[0] + 1.0 * out[3],
            -2.0 * out[1] + 3.0 * out[4],
            -0.5 * out[2] + 2.0 * out[3] + 1.0 * out[4],
            1.0 * out[0] + 2.0 * out[2] + delta * out[3],
            3.0 * out[1] + 1.0 * out[2] + delta * out[4],
        ];

        for i in 0..5 {
            assert!(
                (check[i] - rhs[i]).abs() < 1e-5,
                "component {i}: K*out = {}, rhs = {}",
                check[i],
                rhs[i]
            );
        }
    }

    /// Test that refactorization with different D⁻¹ values works.
    #[test]
    fn test_augmented_refactorize() {
        let a = CscMatrix {
            num_rows: 1,
            num_cols: 2,
            col_ptrs: vec![0, 1, 2],
            row_indices: vec![0, 0],
            values: vec![1.0, 1.0],
        };

        let n = 2;
        let m = 1;

        let mut solver = AugmentedSystemSolver::new(&a, n, m).unwrap();

        // First factorization
        solver.factorize(&a, &[1.0, 1.0], 1e-6).unwrap();
        let rhs = vec![1.0, 2.0, 3.0];
        let mut out1 = vec![0.0; 3];
        solver.solve(&rhs, &mut out1);

        // Second factorization with different D⁻¹
        solver.factorize(&a, &[10.0, 0.1], 1e-6).unwrap();
        let mut out2 = vec![0.0; 3];
        solver.solve(&rhs, &mut out2);

        // Solutions should be different since D⁻¹ changed
        assert!(
            (out1[0] - out2[0]).abs() > 1e-3 || (out1[1] - out2[1]).abs() > 1e-3,
            "Solutions should differ for different D⁻¹"
        );

        // Verify second solution: K2 * out2 = rhs
        // K2 = [-10    0    1]
        //      [  0  -0.1   1]
        //      [  1    1    δ]
        let delta = 1e-6;
        let r0 = -10.0 * out2[0] + out2[2];
        let r1 = -0.1 * out2[1] + out2[2];
        let r2 = out2[0] + out2[1] + delta * out2[2];

        assert!((r0 - 1.0).abs() < 1e-5, "r0 = {r0}");
        assert!((r1 - 2.0).abs() < 1e-5, "r1 = {r1}");
        assert!((r2 - 3.0).abs() < 1e-5, "r2 = {r2}");
    }

    /// Test with a larger sparse system.
    #[test]
    fn test_augmented_larger() {
        // Build a 50x100 sparse constraint matrix
        let m = 50;
        let n = 100;
        let mut col_ptrs = vec![0usize; n + 1];
        let mut row_indices = Vec::new();
        let mut values = Vec::new();

        // Each column has 2-3 nonzeros
        for j in 0..n {
            let i1 = j % m;
            let i2 = (j + 7) % m;
            row_indices.push(i1);
            values.push(1.0 + (j as f64) * 0.01);
            if i1 != i2 {
                // Ensure sorted row indices within column
                if i2 > i1 {
                    row_indices.push(i2);
                    values.push(0.5 + (j as f64) * 0.005);
                } else {
                    // Insert before the last entry to maintain sorted order
                    let last_val = values.pop().unwrap();
                    let last_row = row_indices.pop().unwrap();
                    row_indices.push(i2);
                    values.push(0.5 + (j as f64) * 0.005);
                    row_indices.push(last_row);
                    values.push(last_val);
                }
            }
            col_ptrs[j + 1] = row_indices.len();
        }

        let a = CscMatrix {
            num_rows: m,
            num_cols: n,
            col_ptrs,
            row_indices,
            values,
        };

        let mut solver = AugmentedSystemSolver::new(&a, n, m).unwrap();

        // D⁻¹ values typical of IPM iteration
        let d_inv: Vec<f64> = (0..n).map(|j| 0.1 + (j as f64) * 0.01).collect();
        let delta = 1e-8;

        solver.factorize(&a, &d_inv, delta).unwrap();

        // Solve with a test RHS
        let rhs: Vec<f64> = (0..(n + m)).map(|i| (i as f64 + 1.0) * 0.1).collect();
        let mut out = vec![0.0; n + m];
        solver.solve(&rhs, &mut out);

        // Verify: compute K * out and check against rhs.
        // K * out = [-D⁻¹ * dx + A^T * dy; A * dx + δ * dy]
        let dx = &out[..n];
        let dy = &out[n..];

        // Compute -D⁻¹ * dx + A^T * dy
        let mut check_x = vec![0.0; n];
        a.mul_transpose_vec(dy, &mut check_x);
        for j in 0..n {
            check_x[j] += -d_inv[j] * dx[j];
        }

        // Compute A * dx + δ * dy
        let mut check_y = vec![0.0; m];
        a.mul_vec(dx, &mut check_y);
        for i in 0..m {
            check_y[i] += delta * dy[i];
        }

        // Check residuals
        let mut max_res = 0.0f64;
        for j in 0..n {
            max_res = max_res.max((check_x[j] - rhs[j]).abs());
        }
        for i in 0..m {
            max_res = max_res.max((check_y[i] - rhs[n + i]).abs());
        }

        assert!(
            max_res < 1e-4,
            "Max residual = {max_res:.2e}, expected < 1e-4"
        );
    }
}
