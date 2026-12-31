//! Dense-column correction to the normal equations.
//! N = H + U D U^T. Cache W = H^-1 U and the Cholesky factor of
//! S = D^-1 + U^T W across predictor, corrector and refinement solves.
use crate::barrier::CscMatrix;
use crate::boxed::NormalBackend;

const MAX_COLUMNS: usize = 2048;
const PANEL: usize = 512;

#[cfg(xepa_accelerate)]
unsafe extern "C" {
    fn dgemm_(
        ta: *const u8,
        tb: *const u8,
        m: &i32,
        n: &i32,
        k: &i32,
        alpha: &f64,
        a: *const f64,
        lda: &i32,
        b: *const f64,
        ldb: &i32,
        beta: &f64,
        c: *mut f64,
        ldc: &i32,
    );
    fn dpotrf_(side: *const u8, n: &i32, a: *mut f64, lda: &i32, info: &mut i32);
}

pub(crate) struct Schur {
    #[cfg(xepa_accelerate)]
    panel: Vec<f64>,
    pub(crate) cols: Vec<usize>,
    w: Vec<f64>,
    l: Vec<f64>,
    rhs: Vec<f64>,
    z: Vec<f64>,
    best: Vec<f64>,
    residual: Vec<f64>,
}

impl Schur {
    pub(crate) fn candidates(a: &CscMatrix, budget: usize) -> Option<Vec<usize>> {
        let mut cols = Vec::new();
        let mut pairs = 0u64;
        for j in 0..a.num_cols {
            let d = (a.col_ptrs[j + 1] - a.col_ptrs[j]) as u64;
            if d > 256 && d * d > 8 * a.nnz() as u64 {
                cols.push(j);
                if cols.len() > MAX_COLUMNS {
                    return None;
                }
            } else {
                pairs = pairs.saturating_add(d * d);
            }
        }
        let k = cols.len() as u64;
        let m = a.num_rows as u64;
        let workspace = (k + 1)
            .checked_mul(m)?
            .checked_add(k * (k + PANEL as u64 + 4))?;
        let bytes = pairs
            .checked_mul(40)?
            .checked_add(workspace.checked_mul(8)?)?;
        if cols.is_empty() || pairs > 32_000_000 || bytes > budget as u64 {
            None
        } else {
            Some(cols)
        }
    }

    // Avoid a rank-deficient sparse core on automatic selection.
    // A dense column alone may support several otherwise empty rows.
    pub(crate) fn automatic(a: &CscMatrix, budget: usize) -> bool {
        let Some(cols) = Self::candidates(a, budget) else {
            return false;
        };
        let mut dense = cols.iter().copied().peekable();
        let mut supported = vec![false; a.num_rows];
        let mut pairs = 0u64;
        for j in 0..a.num_cols {
            if dense.peek() == Some(&j) {
                dense.next();
                continue;
            }
            let degree = (a.col_ptrs[j + 1] - a.col_ptrs[j]) as u64;
            pairs += degree * degree;
            for i in a.col_ptrs[j]..a.col_ptrs[j + 1] {
                if a.values[i] != 0. {
                    supported[a.row_indices[i]] = true;
                }
            }
        }
        // A dense remaining core requires a triangular solve per
        // border column on every Newton step. Prefer the augmented
        // system when sparse assembly alone outgrows the input eightfold.
        pairs <= 8 * a.nnz() as u64 && supported.iter().all(|v| *v)
    }

    pub(crate) fn new(cols: Vec<usize>, m: usize) -> Self {
        let k = cols.len();
        Self {
            #[cfg(xepa_accelerate)]
            panel: Vec::new(),
            cols,
            w: vec![0.; m * k],
            l: vec![0.; k * k],
            rhs: vec![0.; m],
            z: vec![0.; k],
            best: vec![0.; k],
            residual: vec![0.; k],
        }
    }

    fn dot(a: &CscMatrix, j: usize, x: &[f64]) -> f64 {
        (a.col_ptrs[j]..a.col_ptrs[j + 1])
            .map(|p| a.values[p] * x[a.row_indices[p]])
            .sum()
    }

    pub(crate) fn factor(
        &mut self,
        a: &CscMatrix,
        inv: &[f64],
        chol: &mut NormalBackend,
    ) -> Result<(), String> {
        let k = self.cols.len();
        let m = a.num_rows;
        for (i, &col) in self.cols.iter().enumerate() {
            self.rhs.fill(0.);
            for p in a.col_ptrs[col]..a.col_ptrs[col + 1] {
                self.rhs[a.row_indices[p]] += a.values[p];
            }
            let w = &mut self.w[m * i..m * (i + 1)];
            chol.solve_mut(&self.rhs, w);
        }
        #[cfg(xepa_accelerate)]
        if k >= 8
            && self.cols.iter().all(|&j| {
                let rows = &a.row_indices[a.col_ptrs[j]..a.col_ptrs[j + 1]];
                rows.is_sorted()
            })
        {
            return self.factor_panel(a, inv);
        }
        for (i, &col) in self.cols.iter().enumerate() {
            let w = &self.w[m * i..m * (i + 1)];
            for j in 0..=i {
                let mut v = Self::dot(a, self.cols[j], w);
                if i == j {
                    v += inv[col];
                }
                for t in 0..j {
                    v -= self.l[i * k + t] * self.l[j * k + t];
                }
                if !v.is_finite() || (i == j && v <= 0.) {
                    return Err("Indefinite dense-column Schur complement".into());
                }
                self.l[i * k + j] = if i == j {
                    v.sqrt()
                } else {
                    v / self.l[j * k + j]
                };
            }
        }
        Ok(())
    }

    /// Pack short row panels of U rather than materializing a second
    /// m-by-k dense matrix. W is column-major. LAPACK's upper triangle
    /// coincides with the row-major lower factor used by correct().
    #[cfg(xepa_accelerate)]
    fn factor_panel(&mut self, a: &CscMatrix, inv: &[f64]) -> Result<(), String> {
        let m = a.num_rows;
        let k = self.cols.len();
        let ld = i32::try_from(m).map_err(|_| "Dense border exceeds BLAS index range")?;
        let n = k as i32;
        self.l.fill(0.);
        self.panel.resize(k * PANEL, 0.);
        let mut cursor: Vec<_> = self.cols.iter().map(|&j| a.col_ptrs[j]).collect();
        for first in (0..m).step_by(PANEL) {
            let last = (first + PANEL).min(m);
            let rows = (last - first) as i32;
            self.panel.fill(0.);
            for (col, (&j, pos)) in self.cols.iter().zip(&mut cursor).enumerate() {
                while *pos < a.col_ptrs[j + 1] {
                    let i = a.row_indices[*pos];
                    if i >= last {
                        break;
                    }
                    if i < first {
                        return Err("Unordered dense column".into());
                    }
                    self.panel[col * PANEL + i - first] += a.values[*pos];
                    *pos += 1;
                }
            }
            // SAFETY: W[first..] has rows valid entries in each of k
            // columns at stride m. panel and l have k columns at their
            // respective declared strides, and the buffers are disjoint.
            unsafe {
                dgemm_(
                    b"T".as_ptr(),
                    b"N".as_ptr(),
                    &n,
                    &n,
                    &rows,
                    &1.,
                    self.w[first..].as_ptr(),
                    &ld,
                    self.panel.as_ptr(),
                    &(PANEL as i32),
                    &1.,
                    self.l.as_mut_ptr(),
                    &n,
                );
            }
        }
        for (i, &j) in self.cols.iter().enumerate() {
            self.l[i * k + i] += inv[j];
        }
        let saved_upper = self.l.clone();
        let mut info = 0;
        // SAFETY: square k-by-k contiguous storage, k <= MAX_COLUMNS.
        unsafe {
            dpotrf_(b"U".as_ptr(), &n, self.l.as_mut_ptr(), &n, &mut info);
        }
        if info != 0 || !self.l.iter().all(|v| v.is_finite()) {
            // Independent Schur diagonal regularization before forcing a full sparse refactor.
            let max_diag = (0..k).fold(1.0_f64, |acc, i| acc.max(saved_upper[i * k + i].abs()));
            let reg = 1e-11 * max_diag;
            self.l.copy_from_slice(&saved_upper);
            for i in 0..k {
                self.l[i * k + i] += reg;
            }
            info = 0;
            unsafe {
                dpotrf_(b"U".as_ptr(), &n, self.l.as_mut_ptr(), &n, &mut info);
            }
            if info != 0 || !self.l.iter().all(|v| v.is_finite()) {
                return Err("Invalid dense-column Schur complement".into());
            }
        }
        Ok(())
    }

    // Keep the border variables explicit instead of forming
    // theta_j (A_j' dy - rx_j), which can lose the entire answer
    // as theta grows. Solve the two residual equations together.
    pub(crate) fn solve_border(&mut self, a: &CscMatrix, x: &mut [f64], rhs: Option<&[f64]>) {
        let k = self.cols.len();
        for i in 0..k {
            let mut v =
                Self::dot(a, self.cols[i], x) - rhs.map_or(self.residual[i], |r| r[self.cols[i]]);
            for j in 0..i {
                v -= self.l[i * k + j] * self.z[j];
            }
            self.z[i] = v / self.l[i * k + i];
        }
        for i in (0..k).rev() {
            let mut v = self.z[i];
            for j in i + 1..k {
                v -= self.l[j * k + i] * self.z[j];
            }
            self.z[i] = v / self.l[i * k + i];
            for (xi, &wi) in x.iter_mut().zip(&self.w[i * a.num_rows..]) {
                *xi -= wi * self.z[i];
            }
        }

        if rhs.is_some() {
            self.accept();
        } else {
            for (v, b) in self.z.iter_mut().zip(&self.best) {
                *v += b;
            }
        }
    }

    pub(crate) fn accept(&mut self) {
        self.best.copy_from_slice(&self.z);
    }

    pub(crate) fn recover(&self, x: &mut [f64]) {
        for (&j, &v) in self.cols.iter().zip(&self.best) {
            x[j] = v;
        }
    }

    pub(crate) fn residual(
        &mut self,
        a: &CscMatrix,
        theta: &[f64],
        x: &[f64],
        rhs: &[f64],
        out: &mut [f64],
    ) -> f64 {
        let mut norm = 0f64;
        for (i, &j) in self.cols.iter().enumerate() {
            let v = self.z[i];
            for pos in a.col_ptrs[j]..a.col_ptrs[j + 1] {
                let k = a.row_indices[pos];
                out[k] = a.values[pos].mul_add(v, out[k]);
            }
            let delta = rhs[j] - Self::dot(a, j, x) + v / theta[j];
            if !delta.is_finite() {
                return f64::INFINITY;
            }
            self.residual[i] = delta;
            norm = norm.max(delta.abs());
        }
        norm
    }
}
