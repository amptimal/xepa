//! macOS sparse Cholesky and LDLT with reusable symbolic and numerical storage.
use crate::barrier::CscMatrix;
use std::{ffi::c_void, ptr::NonNull};

unsafe extern "C" {
    fn xepa_sparse_order(n: i32, ptr: *mut i64, idx: *mut i32, order: *mut i32) -> i32;
    fn xepa_sparse_new(
        n: i32,
        ptr: *mut i64,
        idx: *mut i32,
        metis: i32,
        spd: i32,
        budget: usize,
        over_budget: *mut i32,
    ) -> *mut c_void;
    fn xepa_sparse_factor(s: *mut c_void, values: *mut f64) -> i32;
    fn xepa_sparse_solve(s: *mut c_void, x: *mut f64);
    fn xepa_sparse_free(s: *mut c_void);
}

pub(crate) struct Native {
    handle: NonNull<c_void>,
    n: usize,
    ptr: Vec<i64>,
    rows: Vec<i32>,
    values: Vec<f64>,
    residual: Vec<f64>,
    trial: Vec<f64>,
    ready: bool,
}

impl Drop for Native {
    fn drop(&mut self) {
        // The handle is unique and both CSC buffers are still alive.
        unsafe { xepa_sparse_free(self.handle.as_ptr()) }
    }
}

#[derive(Debug, PartialEq)]
pub(crate) enum AnalysisError {
    Unsupported,
    MemoryLimit,
}

fn lower_dimension(p: &[usize], i: &[usize]) -> Result<usize, AnalysisError> {
    let dim = p.len().checked_sub(1).ok_or(AnalysisError::Unsupported)?;
    if dim == 0
        || dim > i32::MAX as usize
        || i.len() > i32::MAX as usize
        || p[0] != 0
        || p[dim] != i.len()
    {
        return Err(AnalysisError::Unsupported);
    }
    for j in 0..dim {
        let r = i.get(p[j]..p[j + 1]).ok_or(AnalysisError::Unsupported)?;
        if r.first() != Some(&j)
            || *r.last().ok_or(AnalysisError::Unsupported)? >= dim
            || r.windows(2).any(|pair| pair[0] >= pair[1])
        {
            return Err(AnalysisError::Unsupported);
        }
    }
    Ok(dim)
}

/// Convert Apple's old-to-new map to faer's elimination order. Reject a
/// partial permutation before passing any indices to the symbolic solver.
fn elimination_order(positions: &[i32]) -> Option<Vec<usize>> {
    let mut order = vec![usize::MAX; positions.len()];
    for (old, &new) in positions.iter().enumerate() {
        let slot = order.get_mut(usize::try_from(new).ok()?)?;
        if *slot != usize::MAX {
            return None;
        }
        *slot = old;
    }
    Some(order)
}

pub(crate) fn dissection(ptr: &[usize], idx: &[usize]) -> Option<Vec<usize>> {
    let n = lower_dimension(ptr, idx).ok()?;
    let mut p: Vec<i64> = ptr.iter().map(|&v| v as i64).collect();
    let mut i: Vec<i32> = idx.iter().map(|&v| v as i32).collect();
    let mut positions = vec![-1; n];
    // Dimension and nonzero count fit i32. Each sorted lower column
    // starts with the diagonal. All buffers stay live through cleanup.
    let ok = unsafe {
        xepa_sparse_order(
            n as i32,
            p.as_mut_ptr(),
            i.as_mut_ptr(),
            positions.as_mut_ptr(),
        )
    };
    if ok != 1 {
        return None;
    }
    elimination_order(&positions)
}

impl Native {
    pub(crate) fn new(a: &CscMatrix, metis: bool, budget: usize) -> Result<Self, AnalysisError> {
        let n = a.num_cols;
        let m = a.num_rows;
        let dim = n.checked_add(m).ok_or(AnalysisError::Unsupported)?;
        if n == 0 || m == 0 || dim > i32::MAX as usize || a.nnz() > i32::MAX as usize - dim {
            return Err(AnalysisError::Unsupported);
        }
        if a.col_ptrs.len() != n + 1
            || a.col_ptrs[0] != 0
            || a.col_ptrs[n] != a.values.len()
            || a.row_indices.len() != a.values.len()
            || a.col_ptrs.windows(2).any(|w| w[0] > w[1])
        {
            return Err(AnalysisError::Unsupported);
        }
        for j in 0..n {
            let idx = &a.row_indices[a.col_ptrs[j]..a.col_ptrs[j + 1]];
            if idx.last().is_some_and(|&r| r >= m) || idx.windows(2).any(|w| w[0] >= w[1]) {
                return Err(AnalysisError::Unsupported);
            }
        }
        let (p, i, values) =
            crate::augmented::build_augmented_lower_triangle(a, n, m, &vec![1.; n], 1., &[]);
        Self::create(n, p, i, values, metis, false, budget)
    }

    fn create(
        n: usize,
        p: Vec<usize>,
        i: Vec<usize>,
        values: Vec<f64>,
        metis: bool,
        spd: bool,
        budget: usize,
    ) -> Result<Self, AnalysisError> {
        let dim = lower_dimension(&p, &i)?;
        if i.len() != values.len() {
            return Err(AnalysisError::Unsupported);
        }
        let mut ptr: Vec<_> = p.into_iter().map(|v| v as i64).collect();
        let mut rows: Vec<_> = i.into_iter().map(|v| v as i32).collect();
        // Lower triangle with a diagonal in each column. The handle
        // borrows the two allocations, which never resize or move.
        let mut over_budget = 0;
        let handle = NonNull::new(unsafe {
            xepa_sparse_new(
                dim as i32,
                ptr.as_mut_ptr(),
                rows.as_mut_ptr(),
                match std::env::var("XEPA_IPM_ORDER").as_deref() {
                    Ok("mtmetis") => 2,
                    Ok("amd") => 0,
                    Ok("metis") => 1,
                    _ => metis as i32,
                },
                spd as i32,
                budget,
                &mut over_budget,
            )
        })
        .ok_or(if over_budget != 0 {
            AnalysisError::MemoryLimit
        } else {
            AnalysisError::Unsupported
        })?;
        Ok(Self {
            handle,
            n,
            ptr,
            rows,
            values,
            residual: vec![0.; dim],
            trial: Vec::new(),
            ready: false,
        })
    }

    pub(crate) fn normal(a: &CscMatrix, reg: f64, budget: usize) -> Result<Self, AnalysisError> {
        let mut f = Self::create(
            a.num_cols,
            a.col_ptrs.clone(),
            a.row_indices.clone(),
            a.values.clone(),
            true,
            true,
            budget,
        )?;
        f.refactorize(a, reg)
            .then_some(f)
            .ok_or(AnalysisError::Unsupported)
    }

    pub(crate) fn refactorize(&mut self, a: &CscMatrix, reg: f64) -> bool {
        self.values.copy_from_slice(&a.values);
        for j in 0..self.n {
            let d = &mut self.values[self.ptr[j] as usize];
            *d += reg.max(2e-14 * d.abs());
        }
        self.numeric()
    }

    pub(crate) fn factor(&mut self, inv: &[f64], diag: &[f64]) -> bool {
        assert_eq!(inv.len(), self.n);
        assert_eq!(inv.len() + diag.len(), self.residual.len());
        for (i, v) in inv
            .iter()
            .map(|x| -*x)
            .chain(diag.iter().copied())
            .enumerate()
        {
            self.values[self.ptr[i] as usize] = v;
        }
        self.numeric()
    }

    fn numeric(&mut self) -> bool {
        if !self.values.iter().all(|v| v.is_finite()) {
            self.ready = false;
            return false;
        }
        // The value buffer exactly matches the pattern supplied at creation.
        self.ready =
            unsafe { xepa_sparse_factor(self.handle.as_ptr(), self.values.as_mut_ptr()) == 0 };
        self.ready
    }

    pub(crate) fn solve(&mut self, rhs: &[f64], out: &mut [f64]) {
        self.direct(rhs, out);
        self.refine(rhs, out);
    }

    pub(crate) fn direct(&mut self, rhs: &[f64], out: &mut [f64]) {
        assert!(self.ready);
        assert_eq!(out.len(), self.residual.len());
        out.copy_from_slice(rhs);
        // All RHS arrays have dimension n+m and are exclusively borrowed.
        unsafe {
            xepa_sparse_solve(self.handle.as_ptr(), out.as_mut_ptr());
        }
    }

    fn refine(&mut self, rhs: &[f64], out: &mut [f64]) {
        self.trial.resize(out.len(), 0.);
        crate::refine::refine(
            rhs,
            out,
            &mut self.residual,
            &mut self.trial,
            1e-10,
            |x, ax| {
                ax.fill(0.);
                for j in 0..x.len() {
                    for t in self.ptr[j] as usize..self.ptr[j + 1] as usize {
                        let i = self.rows[t] as usize;
                        ax[i] += self.values[t] * x[j];
                        if i != j {
                            ax[j] += self.values[t] * x[i];
                        }
                    }
                }
            },
            |r, dx| {
                dx.copy_from_slice(r);
                // SAFETY: the initialized handle has dimension dx.len().
                // The trial buffer is exclusive and the pointer does not escape.
                unsafe {
                    xepa_sparse_solve(self.handle.as_ptr(), dx.as_mut_ptr());
                }
            },
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn symbolic_order_checks_pattern_and_permutation_direction() {
        assert_eq!(elimination_order(&[2, 0, 1]), Some(vec![1, 2, 0]));
        for invalid in [[0, -1, 1], [0, 2, 2], [0, 1, 3]] {
            assert!(elimination_order(&invalid).is_none());
        }
        assert!(dissection(&[], &[]).is_none());
        assert!(dissection(&[0, 2, 3], &[0, 0, 1]).is_none());
        assert!(dissection(&[0, 2, 3], &[0, 2, 1]).is_none());
        assert!(dissection(&[0, 1, 2], &[1, 1]).is_none());
        let mut order = dissection(&[0, 2, 4, 5], &[0, 1, 1, 2, 2]).unwrap();
        order.sort_unstable();
        assert_eq!(order, [0, 1, 2]);
    }

    #[test]
    fn both_orderings_reuse_the_pattern_across_diagonal_changes() {
        let a = CscMatrix {
            num_rows: 2,
            num_cols: 2,
            col_ptrs: vec![0, 2, 3],
            row_indices: vec![0, 1, 1],
            values: vec![1., 2., -3.],
        };
        for metis in [true, false] {
            assert!(matches!(
                Native::new(&a, metis, 0),
                Err(AnalysisError::MemoryLimit)
            ));
            let mut kkt = Native::new(&a, metis, 1 << 24).unwrap();
            for t in [1., 2., 1e-3, 10.] {
                assert!(kkt.factor(&[t, 2.], &[0.5, t]));
                let rhs = [-t + 3. + 8., -4. - 12., 1. + 1.5, 2. - 6. + 4. * t];
                let mut out = [0.; 4];
                kkt.solve(&rhs, &mut out);
                for (&v, target) in out.iter().zip([1., 2., 3., 4.]) {
                    assert!((v - target).abs() < 1e-10);
                }
            }
        }
        let mut malformed = a;
        malformed.row_indices[1] = 0;
        assert!(Native::new(&malformed, true, 1 << 24).is_err());
        malformed.col_ptrs[1] = 10;
        assert!(Native::new(&malformed, false, 1 << 24).is_err());
    }

    #[test]
    fn native_normal_equations_use_the_current_diagonal() {
        let mut a = CscMatrix {
            num_rows: 2,
            num_cols: 2,
            col_ptrs: vec![0, 2, 3],
            row_indices: vec![0, 1, 1],
            values: vec![2., 1., 2.],
        };
        // Accelerate sizes its workspace by host thread count even for
        // a 2x2 matrix. Check the budget guard independently of refactors.
        assert!(matches!(
            Native::normal(&a, 0., 0),
            Err(AnalysisError::MemoryLimit)
        ));
        let mut factor = Native::normal(&a, 0., 1 << 26).unwrap();
        for v in [2., 3., 9., 100.] {
            a.values[2] = v;
            assert!(factor.refactorize(&a, 1e-8));
            let mut out = [0.; 2];
            factor.direct(&[4. + 1e-8, 1. + 2. * (v + 1e-8)], &mut out);
            assert!((out[0] - 1.).abs() < 1e-10 && (out[1] - 2.).abs() < 1e-10);
        }
    }
}
