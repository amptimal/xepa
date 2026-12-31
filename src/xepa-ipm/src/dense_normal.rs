//! Panelized normal equations for short, wide LPs with a dense row graph.
//! A panel contains at most PANEL columns. The full dense A is never stored.
use super::{CscMatrix, IPMStatus};
use rayon::prelude::*;

const PANEL: usize = 1024;
unsafe extern "C" {
    fn dsyrk_(
        side: *const u8,
        op: *const u8,
        n: &i32,
        k: &i32,
        alpha: &f64,
        a: *const f64,
        lda: &i32,
        beta: &f64,
        c: *mut f64,
        ldc: &i32,
    );
    fn dpotrf_(side: *const u8, n: &i32, a: *mut f64, lda: &i32, info: &mut i32);
    fn dpotrs_(
        side: *const u8,
        n: &i32,
        nrhs: &i32,
        a: *const f64,
        lda: &i32,
        b: *mut f64,
        ldb: &i32,
        info: &mut i32,
    );
}

/// A sparse matrix may have a nearly complete row-intersection graph.
/// Build each lower-triangular Gram column independently in source column
/// order. The index points into CSC, never copying coefficients.
struct Incidence {
    offsets: Vec<usize>,
    positions: Vec<(u32, u32)>,
}

impl Incidence {
    fn bytes(a: &CscMatrix) -> Option<usize> {
        u32::try_from(a.nnz()).ok()?;
        u32::try_from(a.num_cols).ok()?;
        a.nnz().checked_add(2 * a.num_rows + 1)?.checked_mul(8)
    }

    fn new(a: &CscMatrix) -> Result<Self, IPMStatus> {
        let mut offsets = vec![0; a.num_rows + 1];
        for &i in &a.row_indices {
            offsets[i + 1] += 1;
        }
        for i in 0..a.num_rows {
            offsets[i + 1] += offsets[i];
        }
        let mut next = offsets[..a.num_rows].to_vec();
        let mut positions = vec![(0, 0); a.nnz()];
        for j in 0..a.num_cols {
            if j % 4096 == 0 && xepa_core::execution::cancelled() {
                return Err(IPMStatus::TimeLimit);
            }
            for k in a.col_ptrs[j]..a.col_ptrs[j + 1] {
                let cursor = &mut next[a.row_indices[k]];
                positions[*cursor] = (j as u32, k as u32);
                *cursor += 1;
            }
        }
        Ok(Self { offsets, positions })
    }

    fn assemble(&self, a: &CscMatrix, theta: &[f64], gram: &mut [f64]) -> Result<(), String> {
        let m = a.num_rows;
        let column = |(i, col): (usize, &mut [f64])| {
            if xepa_core::execution::cancelled() {
                return Err("interrupted".to_owned());
            }
            col[i..].fill(0.);
            for &(j, k) in &self.positions[self.offsets[i]..self.offsets[i + 1]] {
                let j = j as usize;
                let v = theta[j] * a.values[k as usize];
                for q in a.col_ptrs[j]..a.col_ptrs[j + 1] {
                    let row = a.row_indices[q];
                    if row >= i {
                        col[row] = v.mul_add(a.values[q], col[row]);
                    }
                }
            }
            Ok(())
        };
        if rayon::current_num_threads() > 1 {
            gram.par_chunks_mut(m).enumerate().try_for_each(column)
        } else {
            gram.chunks_mut(m).enumerate().try_for_each(column)
        }
    }
}

pub(super) struct Dense {
    m: i32,
    pub reg: f64,
    panel: Vec<f64>,
    incidence: Option<Incidence>,
    factor: Vec<f64>,
    theta: Vec<f64>,
    tmp: Vec<f64>,
    rhs: Vec<f64>,
    residual: Vec<f64>,
    trial: Vec<f64>,
}

impl Dense {
    pub fn eligible(a: &CscMatrix, budget: usize) -> bool {
        let (m, n) = (a.num_rows, a.num_cols);
        if !(128..=24_000).contains(&m) || n < 2 * m || n > i32::MAX as usize {
            return false;
        }
        if Self::use_panels(a) {
            return Self::bytes(m, n).is_some_and(|b| b <= budget);
        }
        if Self::sparse_bytes(a).is_none_or(|b| b > budget) {
            return false;
        }
        // Expect substantial fill from many sparse columns. A single
        // high-degree column is better handled by a Schur border.
        let pairs: u128 = a
            .col_ptrs
            .windows(2)
            .map(|p| {
                let d = (p[1] - p[0]).min(m / 8) as u128;
                d * d
            })
            .sum();
        m >= 1024 && pairs >= 2 * (m as u128).pow(2)
    }

    fn use_panels(a: &CscMatrix) -> bool {
        let (m, n) = (a.num_rows, a.num_cols);
        a.nnz() >= m.saturating_mul(n) / 16
            && n.saturating_mul(m).saturating_mul(m) <= 120_000_000_000
    }

    fn sparse_bytes(a: &CscMatrix) -> Option<usize> {
        Self::bytes(a.num_rows, a.num_cols)?
            .checked_sub(a.num_rows * PANEL * 8)?
            .checked_add(Incidence::bytes(a)?)
    }

    pub fn for_matrix(a: &CscMatrix, budget: usize, reg: f64) -> Result<Self, IPMStatus> {
        if Self::use_panels(a) {
            return Self::new(a.num_rows, a.num_cols, budget, reg);
        }
        if Self::sparse_bytes(a).is_none_or(|b| b > budget) {
            return Err(IPMStatus::MemoryLimit);
        }
        Ok(Self::allocate(
            a.num_rows,
            a.num_cols,
            reg,
            Some(Incidence::new(a)?),
        ))
    }

    fn bytes(m: usize, n: usize) -> Option<usize> {
        let matrix = m.checked_mul(m.checked_add(PANEL + 3)?)?;
        matrix.checked_add(n.checked_mul(2)?)?.checked_mul(8)
    }

    pub fn new(m: usize, n: usize, budget: usize, reg: f64) -> Result<Self, IPMStatus> {
        if m == 0 || n == 0 || m > i32::MAX as usize || Self::bytes(m, n).is_none_or(|b| b > budget)
        {
            return Err(IPMStatus::MemoryLimit);
        }
        Ok(Self::allocate(m, n, reg, None))
    }

    fn allocate(m: usize, n: usize, reg: f64, incidence: Option<Incidence>) -> Self {
        Self {
            m: m as i32,
            reg: reg.clamp(1e-12, 1e-8),
            panel: vec![0.; if incidence.is_some() { 0 } else { m * PANEL }],
            incidence,
            factor: vec![0.; m * m],
            theta: vec![0.; n],
            tmp: vec![0.; n],
            rhs: vec![0.; m],
            residual: vec![0.; m],
            trial: vec![0.; m],
        }
    }

    pub fn factorize(&mut self, a: &CscMatrix, inv: &[f64]) -> Result<(), String> {
        let m = self.m as usize;
        assert_eq!(m, a.num_rows);
        assert_eq!(self.theta.len(), a.num_cols);
        assert_eq!(inv.len(), a.num_cols);
        for (t, &v) in self.theta.iter_mut().zip(inv) {
            *t = v.recip();
            if !t.is_finite() || *t <= 0. {
                return Err("invalid diagonal weight".into());
            }
        }
        for _ in 0..8 {
            // POTRF overwrites its input. Rebuild only on a failed
            // regularization attempt instead of retaining a second m² array.
            self.assemble(a)?;
            for i in 0..m {
                self.factor[i * (m + 1)] += self.reg;
            }
            let mut info = 0;
            // SAFETY: the factor owns an m by m buffer, with stride m.
            unsafe {
                dpotrf_(
                    b"L".as_ptr(),
                    &self.m,
                    self.factor.as_mut_ptr(),
                    &self.m,
                    &mut info,
                );
            }
            if info == 0 && (0..m).all(|i| self.factor[i * (m + 1)].is_finite()) {
                return Ok(());
            }
            if info < 0 {
                break;
            }
            self.reg *= 10.;
        }
        Err("dense normal factorization failed".into())
    }

    fn assemble(&mut self, a: &CscMatrix) -> Result<(), String> {
        let m = self.m as usize;
        if let Some(index) = &self.incidence {
            return index.assemble(a, &self.theta, &mut self.factor);
        }
        self.factor.fill(0.);
        for start in (0..a.num_cols).step_by(PANEL) {
            if xepa_core::execution::cancelled() {
                return Err("interrupted".into());
            }
            let width = (a.num_cols - start).min(PANEL);
            self.panel[..width * m].fill(0.);
            for j in start..start + width {
                let scale = self.theta[j].sqrt();
                let base = (j - start) * m;
                for pos in a.col_ptrs[j]..a.col_ptrs[j + 1] {
                    self.panel[base + a.row_indices[pos]] += scale * a.values[pos];
                }
            }
            // SAFETY: column-major m by width and m by m buffers with
            // disjoint storage. Both dimensions fit Accelerate LP64.
            unsafe {
                dsyrk_(
                    b"L".as_ptr(),
                    b"N".as_ptr(),
                    &self.m,
                    &(width as i32),
                    &1.,
                    self.panel.as_ptr(),
                    &self.m,
                    &1.,
                    self.factor.as_mut_ptr(),
                    &self.m,
                );
            }
        }
        Ok(())
    }

    pub fn solve(
        &mut self,
        a: &CscMatrix,
        rx: &[f64],
        ry: &[f64],
        dx: &mut [f64],
        dy: &mut [f64],
    ) -> Result<(), IPMStatus> {
        let m = self.m;
        assert_eq!(dy.len(), m as usize);
        let factor = &self.factor;
        let solve = |b: &mut [f64]| {
            assert_eq!(b.len(), m as usize);
            let mut info = 0;
            // SAFETY: read the m by m factor and overwrite one distinct
            // right-hand side of length m. Neither pointer escapes.
            unsafe {
                dpotrs_(
                    b"L".as_ptr(),
                    &m,
                    &1,
                    factor.as_ptr(),
                    &m,
                    b.as_mut_ptr(),
                    &m,
                    &mut info,
                );
            }
            if info == 0 && b.iter().all(|v| v.is_finite()) {
                Ok(())
            } else {
                Err(IPMStatus::NumericalError)
            }
        };
        for j in 0..a.num_cols {
            self.tmp[j] = self.theta[j] * rx[j];
        }
        a.mul_vec(&self.tmp, &mut self.rhs);
        for i in 0..a.num_rows {
            self.rhs[i] += ry[i];
        }
        self.trial.copy_from_slice(&self.rhs);
        solve(&mut self.trial)?;
        let mut best = f64::INFINITY;
        // Use A itself to measure the unshifted residual. Forming it
        // through the Gram matrix can hide cancellation on a thin face.
        for pass in 0..=3 {
            a.mul_transpose_vec(&self.trial, &mut self.tmp);
            for j in 0..a.num_cols {
                self.tmp[j] = self.theta[j] * (self.tmp[j] - rx[j]);
                if !self.tmp[j].is_finite() {
                    return Err(IPMStatus::NumericalError);
                }
            }
            a.mul_vec(&self.tmp, &mut self.residual);
            let mut norm = 0_f64;
            for i in 0..a.num_rows {
                self.residual[i] = ry[i] - self.residual[i];
                let error = self.residual[i].abs() / (1. + ry[i].abs());
                if !error.is_finite() {
                    return Err(IPMStatus::NumericalError);
                }
                norm = norm.max(error);
            }
            if norm >= best {
                break;
            }
            best = norm;
            dy.copy_from_slice(&self.trial);
            dx.copy_from_slice(&self.tmp);
            if pass == 3 || norm <= 1e-11 {
                break;
            }
            solve(&mut self.residual)?;
            for i in 0..a.num_rows {
                self.trial[i] += self.residual[i];
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Includes a duplicate coordinate, a short final panel and a nonzero
    // entry in the very last column. The reduced system is full rank.
    fn sample() -> CscMatrix {
        let n = PANEL + 1;
        let mut ptrs = vec![4; n + 1];
        ptrs[0] = 0;
        ptrs[1] = 3;
        ptrs[n] = 6;
        CscMatrix {
            num_rows: 2,
            num_cols: n,
            col_ptrs: ptrs,
            row_indices: vec![0, 0, 1, 1, 0, 1],
            values: vec![1., 2., -1., 1., 2., 3.],
        }
    }

    #[test]
    fn recovers_unshifted_newton_step_across_panels_and_refactors() {
        let a = sample();
        let n = a.num_cols;
        let mut d = Dense::new(2, n, usize::MAX, 1e-8).unwrap();
        for weight in [1., 0.01, 50.] {
            let mut inv = vec![2.; n];
            inv[n - 1] = weight;
            d.factorize(&a, &inv).unwrap();
            let mut x = vec![0.25; n];
            x[0] = -0.75;
            x[n - 1] = 1.5;
            let y = [2., -1.];
            let mut rx = vec![0.; n];
            let mut ry = [0.; 2];
            a.mul_transpose_vec(&y, &mut rx);
            for j in 0..n {
                rx[j] -= x[j] * inv[j];
            }
            a.mul_vec(&x, &mut ry);
            let mut dx = vec![0.; n];
            let mut dy = [0.; 2];
            d.solve(&a, &rx, &ry, &mut dx, &mut dy).unwrap();
            for (got, exact) in dx.iter().chain(&dy).zip(x.iter().chain(&y)) {
                assert!((got - exact).abs() < 1e-10);
            }
        }
    }

    #[test]
    fn sparse_assembly_matches_panels_with_duplicate_entries() {
        let a = sample();
        let bytes = Dense::sparse_bytes(&a).unwrap();
        assert!(Dense::for_matrix(&a, bytes - 1, 1e-8).is_err());
        let mut sparse = Dense::for_matrix(&a, bytes, 1e-8).unwrap();
        let mut panel = Dense::new(2, a.num_cols, usize::MAX, 1e-8).unwrap();
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(3)
            .build()
            .unwrap();
        for scale in [1., 0.01, 12.] {
            let inv: Vec<_> = (0..a.num_cols)
                .map(|j| scale * (1 + j % 7) as f64)
                .collect();
            pool.install(|| sparse.factorize(&a, &inv)).unwrap();
            panel.factorize(&a, &inv).unwrap();
            for k in [0, 1, 3] {
                assert!((panel.factor[k] - sparse.factor[k]).abs() < 1e-10);
            }
        }
    }

    #[test]
    fn workspace_and_selection_limits() {
        let mut a = sample();
        assert!(!Dense::eligible(&a, usize::MAX));
        a.num_rows = 128;
        a.values.resize((a.num_cols * a.num_rows) / 16, 1.);
        let bytes = Dense::bytes(a.num_rows, a.num_cols).unwrap();
        assert!(Dense::eligible(&a, bytes));
        assert!(!Dense::eligible(&a, bytes - 1));
        assert!(matches!(
            Dense::new(a.num_rows, a.num_cols, bytes - 1, 1e-8),
            Err(IPMStatus::MemoryLimit)
        ));
        assert!(Dense::bytes(4096, usize::MAX).is_none());
        a.values.pop();
        assert!(!Dense::eligible(&a, bytes));
    }

    #[test]
    fn rejects_invalid_weights_and_observes_cancel() {
        use std::sync::{Arc, atomic::AtomicBool};
        let a = sample();
        let mut d = Dense::new(2, a.num_cols, usize::MAX, 1e-8).unwrap();
        let mut inv = vec![1.; a.num_cols];
        for w in [0., -1., f64::NAN, f64::INFINITY] {
            inv[0] = w;
            assert!(d.factorize(&a, &inv).is_err());
        }
        inv[0] = 1.;
        xepa_core::execution::with_stop(Some(Arc::new(AtomicBool::new(true))), || {
            assert!(d.factorize(&a, &inv).is_err());
        });
        d.factorize(&a, &inv).unwrap();
    }
}
