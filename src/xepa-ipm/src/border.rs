//! Block elimination for an augmented system with a small dense column border.
//!
//! Deleting the border exposes independent, bounded-order KKT systems K_i.
//! Pivot each complete block, including its free variables and equality rows.
//! Only the rows incident to the border enter the dense Schur complement.
//! A single factorization serves every predictor and corrector in an iteration.

use super::{CscMatrix, IPMStatus};
use faer::{Accum, Mat, Par, linalg::matmul::matmul};

const MAX_BLOCK: usize = 32;
const MAX_BORDER: usize = 384;

fn root(ids: &mut [usize], mut i: usize) -> usize {
    while ids[i] != i {
        ids[i] = ids[ids[i]];
        i = ids[i];
    }
    i
}

/// Partial pivoting avoids eliminating the small diagonal of a free
/// column before its row. Storage is row-major and overwritten in place.
fn factor(a: &mut [f64], piv: &mut [usize]) -> Result<(), String> {
    let n = piv.len();
    for k in 0..n {
        let mut p = k;
        for i in k + 1..n {
            if a[i * n + k].abs() > a[p * n + k].abs() {
                p = i;
            }
        }
        let v = a[p * n + k];
        if !v.is_finite() || v == 0. {
            return Err("singular block pivot".into());
        }
        piv[k] = p;
        if p != k {
            for j in 0..n {
                a.swap(k * n + j, p * n + j);
            }
        }
        for i in k + 1..n {
            let u = a[i * n + k] / v;
            a[i * n + k] = u;
            for j in k + 1..n {
                a[i * n + j] = (-u).mul_add(a[k * n + j], a[i * n + j]);
            }
        }
    }
    Ok(())
}

fn solve(a: &[f64], piv: &[usize], x: &mut [f64]) {
    let n = piv.len();
    for (i, &p) in piv.iter().enumerate() {
        x.swap(i, p);
    }
    for i in 0..n {
        for j in 0..i {
            x[i] -= a[i * n + j] * x[j];
        }
    }
    for i in (0..n).rev() {
        for j in i + 1..n {
            x[i] -= a[i * n + j] * x[j];
        }
        x[i] /= a[i * n + i];
    }
}

struct Block {
    vars: Vec<usize>,
    // Local index and compact row index of each row touching the border.
    links: Vec<(usize, usize)>,
    matrix: Vec<f64>,
    lu: Vec<f64>,
    piv: Vec<usize>,
}

pub(super) struct Border {
    cols: Vec<usize>,
    blocks: Vec<Block>,
    transform: Mat<f64>,
    coupling: Mat<f64>,
    product: Mat<f64>,
    schur: Vec<f64>,
    piv: Vec<usize>,
    rhs: Vec<f64>,
    local: Vec<f64>,
    pub reg: f64,
    pub refinement_steps: usize,
    diagonal: Vec<f64>,
    refinement: Vec<f64>,
}

impl Border {
    pub fn analyze(a: &CscMatrix, budget: usize) -> Option<Self> {
        let (m, n) = (a.num_rows, a.num_cols);
        let threshold = 128.max(m / 32);
        let cols: Vec<_> = (0..n)
            .filter(|&j| a.col_ptrs[j + 1] - a.col_ptrs[j] >= threshold)
            .take(MAX_BORDER + 1)
            .collect();
        if cols.is_empty() || cols.len() > MAX_BORDER {
            return None;
        }
        let dim = m.checked_add(n)?;
        let mut bytes = dim.checked_mul(160)?;
        if bytes > budget {
            return None;
        }
        let mut ids: Vec<_> = (0..dim).collect();
        let mut size = vec![1usize; dim];
        let mut links = vec![usize::MAX; m];
        let mut count = 0;
        for j in 0..n {
            let border = cols.binary_search(&j).is_ok();
            for p in a.col_ptrs[j]..a.col_ptrs[j + 1] {
                let i = a.row_indices[p];
                if border {
                    if links[i] == usize::MAX {
                        links[i] = count;
                        count += 1;
                    }
                } else {
                    let u = root(&mut ids, j);
                    let v = root(&mut ids, n + i);
                    if u != v {
                        size[u] += size[v];
                        if size[u] > MAX_BLOCK {
                            return None;
                        }
                        ids[v] = u;
                    }
                }
            }
        }
        let k = cols.len();
        // Thin SVD and the dense product have no interruption hooks.
        // Bound both the operation count and their temporary storage.
        if count < k || count.checked_mul(k * k)? > 1_000_000_000 {
            return None;
        }
        let entries = count.checked_mul(6)?.checked_add(12 * k)?;
        bytes = bytes.checked_add(entries.checked_mul(k * 8)?)?;
        if bytes > budget {
            return None;
        }
        let mut owner = vec![usize::MAX; dim];
        let mut pos = vec![0; dim];
        let mut blocks: Vec<Block> = vec![];
        for j in 0..dim {
            if cols.binary_search(&j).is_ok() {
                continue;
            }
            let u = root(&mut ids, j);
            if owner[u] == usize::MAX {
                let b = size[u];
                bytes = bytes.checked_add(16 * b * b + 192)?;
                if bytes > budget {
                    return None;
                }
                owner[u] = blocks.len();
                blocks.push(Block {
                    vars: Vec::with_capacity(b),
                    links: vec![],
                    matrix: vec![0.; b * b],
                    lu: vec![0.; b * b],
                    piv: vec![0; b],
                });
            }
            owner[j] = owner[u];
            let block = &mut blocks[owner[j]];
            pos[j] = block.vars.len();
            if j >= n && links[j - n] != usize::MAX {
                block.links.push((pos[j], links[j - n]));
            }
            block.vars.push(j);
        }
        let mut coupling = Mat::<f64>::zeros(count, k);
        for j in 0..n {
            for p in a.col_ptrs[j]..a.col_ptrs[j + 1] {
                let i = a.row_indices[p];
                if owner[j] == usize::MAX {
                    coupling[(links[i], cols.binary_search(&j).ok()?)] += a.values[p];
                } else {
                    let block = &mut blocks[owner[j]];
                    let b = block.vars.len();
                    block.matrix[pos[n + i] * b + pos[j]] += a.values[p];
                    block.matrix[pos[j] * b + pos[n + i]] += a.values[p];
                }
            }
        }
        // Null directions of the coupling otherwise get lost when
        // the Schur product is much larger than the barrier diagonal.
        // Rotate the full border before forming any weighted products.
        // Keep all directions, including those with tiny singular values.
        let transform = coupling.thin_svd().ok()?.V().to_owned();
        let mut rotated = Mat::zeros(count, k);
        matmul(
            rotated.as_mut(),
            Accum::Replace,
            coupling.as_ref(),
            transform.as_ref(),
            1.,
            Par::Seq,
        );
        let coupling = rotated;
        Some(Self {
            cols,
            blocks,
            transform,
            coupling,
            product: Mat::zeros(count, k),
            schur: vec![0.; k * k],
            piv: vec![0; k],
            rhs: vec![0.; k],
            local: vec![0.; dim],
            reg: 1e-9,
            refinement_steps: 2,
            diagonal: vec![0.; n],
            refinement: vec![0.; dim * 2],
        })
    }

    pub fn factorize(&mut self, inv: &[f64]) -> Result<(), String> {
        let k = self.cols.len();
        self.diagonal.copy_from_slice(inv);
        let mut unit = [0.; MAX_BLOCK];
        self.product.fill(0.);
        for block in &mut self.blocks {
            let b = block.vars.len();
            block.lu.copy_from_slice(&block.matrix);
            for (i, &j) in block.vars.iter().enumerate() {
                block.lu[i * b + i] = if j < inv.len() { -inv[j] } else { self.reg };
            }
            factor(&mut block.lu, &mut block.piv)?;
            for &(i, r) in &block.links {
                unit[..b].fill(0.);
                unit[i] = 1.;
                solve(&block.lu, &block.piv, &mut unit);
                for &(j, s) in &block.links {
                    let w = unit[j];
                    for t in 0..k {
                        self.product[(s, t)] += w * self.coupling[(r, t)];
                    }
                }
            }
        }
        // S = D + U' K^-1 U. Form its transpose so the contiguous
        // column-major buffer is the row-major input of factor().
        matmul(
            faer::MatMut::from_column_major_slice_mut(&mut self.schur, k, k),
            Accum::Replace,
            self.product.as_ref().transpose(),
            self.coupling.as_ref(),
            1.,
            Par::Seq,
        );
        // Add V' D V without materializing the diagonal matrix.
        for i in 0..k {
            for j in 0..=i {
                let mut v = 0.;
                for (r, &col) in self.cols.iter().enumerate() {
                    v += self.transform[(r, i)] * self.transform[(r, j)] * inv[col];
                }
                self.schur[i * k + j] += v;
                if i != j {
                    self.schur[j * k + i] += v;
                }
            }
        }
        factor(&mut self.schur, &mut self.piv)
    }

    // Reapply the original sparse operator. Forming U' K^-1 U and
    // rotating a nearly rank-deficient dense matrix can lose directions
    // whose residual is invisible to a check in transformed coordinates.
    pub fn solve(
        &mut self,
        a: &CscMatrix,
        rx: &[f64],
        ry: &[f64],
        dx: &mut [f64],
        dy: &mut [f64],
    ) -> Result<(), IPMStatus> {
        self.direction(rx, ry, dx, dy)?;
        if self.refinement_steps == 0 {
            return Ok(());
        }
        let mut work = std::mem::take(&mut self.refinement);
        let (r, c) = work.split_at_mut(rx.len() + ry.len());
        let (sx, sy) = r.split_at_mut(rx.len());
        let (cx, cy) = c.split_at_mut(rx.len());
        let mut previous = f64::INFINITY;
        let limit = super::norm_inf(rx).max(super::norm_inf(ry)).max(1.) * 1e-14;
        cx.copy_from_slice(dx);
        cy.copy_from_slice(dy);
        for step in 0..=self.refinement_steps {
            a.mul_transpose_vec(cy, sx);
            a.mul_vec(cx, sy);
            for &j in &self.cols {
                let mut sum = 0.;
                let mut correction = 0.;
                for p in a.col_ptrs[j]..a.col_ptrs[j + 1] {
                    let v = a.values[p] * cy[a.row_indices[p]] - correction;
                    let next = sum + v;
                    correction = (next - sum) - v;
                    sum = next;
                }
                sx[j] = sum;
            }
            for j in 0..sx.len() {
                sx[j] = (rx[j] - sx[j]) + self.diagonal[j] * cx[j];
            }
            for i in 0..sy.len() {
                sy[i] = (ry[i] - sy[i]) - self.reg * cy[i];
            }
            let residual = super::norm_inf(sx).max(super::norm_inf(sy));
            if residual >= previous || sx.iter().chain(sy.iter()).any(|v| !v.is_finite()) {
                break;
            }
            dx.copy_from_slice(cx);
            dy.copy_from_slice(cy);
            if residual <= limit || step == self.refinement_steps {
                break;
            }
            previous = residual;
            if self.direction(sx, sy, cx, cy).is_err() {
                break;
            }
            for j in 0..cx.len() {
                cx[j] += dx[j];
            }
            for i in 0..cy.len() {
                cy[i] += dy[i];
            }
        }
        self.refinement = work;
        Ok(())
    }

    fn direction(
        &mut self,
        rx: &[f64],
        ry: &[f64],
        dx: &mut [f64],
        dy: &mut [f64],
    ) -> Result<(), IPMStatus> {
        let n = rx.len();
        let mut tmp = [0.; MAX_BLOCK];
        for (i, v) in self.rhs.iter_mut().enumerate() {
            *v = 0.;
            for (j, &col) in self.cols.iter().enumerate() {
                *v -= self.transform[(j, i)] * rx[col];
            }
        }
        self.local[..n].copy_from_slice(rx);
        self.local[n..].copy_from_slice(ry);
        for block in &self.blocks {
            for (i, &j) in block.vars.iter().enumerate() {
                tmp[i] = self.local[j];
            }
            solve(&block.lu, &block.piv, &mut tmp);
            for &(i, r) in &block.links {
                for (t, v) in self.rhs.iter_mut().enumerate() {
                    *v += self.coupling[(r, t)] * tmp[i];
                }
            }
        }
        solve(&self.schur, &self.piv, &mut self.rhs);
        for block in &self.blocks {
            for (i, &j) in block.vars.iter().enumerate() {
                tmp[i] = self.local[j];
            }
            for &(i, r) in &block.links {
                for (t, &v) in self.rhs.iter().enumerate() {
                    tmp[i] -= self.coupling[(r, t)] * v;
                }
            }
            solve(&block.lu, &block.piv, &mut tmp);
            for (i, &j) in block.vars.iter().enumerate() {
                self.local[j] = tmp[i];
            }
        }
        for (i, &j) in self.cols.iter().enumerate() {
            self.local[j] = self
                .rhs
                .iter()
                .enumerate()
                .map(|(k, v)| self.transform[(i, k)] * v)
                .sum();
        }
        if self.local.iter().any(|v| !v.is_finite()) {
            return Err(IPMStatus::NumericalError);
        }
        dx.copy_from_slice(&self.local[..n]);
        dy.copy_from_slice(&self.local[n..]);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn example() -> CscMatrix {
        let m = 256;
        let mut a = CscMatrix {
            num_rows: m,
            num_cols: m + 3,
            col_ptrs: vec![0],
            row_indices: vec![],
            values: vec![],
        };
        for j in 0..a.num_cols {
            if j < 3 {
                // The third dense column is the sum of the first two.
                for i in 0..m {
                    let v = (i % 7) as f64 / 9.;
                    a.row_indices.push(i);
                    a.values.push([1., v, 1. + v][j]);
                }
            } else {
                let i = j - 3;
                a.row_indices.push(i);
                a.values.push(1.);
                if i % 2 == 0 {
                    a.row_indices.push(i + 1);
                    a.values.push(-2.);
                }
            }
            a.col_ptrs.push(a.values.len());
        }
        a
    }

    #[test]
    fn independent_blocks_preserve_full_newton_equations_with_dependent_border() {
        let a = example();
        let (m, n) = (a.num_rows, a.num_cols);
        let mut b = Border::analyze(&a, 1 << 20).unwrap();
        assert_eq!(b.blocks.len(), m / 2);
        assert_eq!(b.cols, [0, 1, 2]);
        let mut d = vec![1.; n];
        let mut rx = vec![0.; n];
        let mut ry = vec![0.; m];
        let mut dx = vec![0.; n];
        let mut dy = vec![0.; m];
        let mut ax = vec![0.; m];
        let mut aty = vec![0.; n];
        for scale in [0.1, 1., 100.] {
            for (i, v) in d.iter_mut().enumerate() {
                *v = if i >= 3 && i % 2 == 1 {
                    1e-10
                } else {
                    scale * (1. + (i % 5) as f64)
                };
            }
            b.factorize(&d).unwrap();
            for seed in 0..4 {
                b.refinement_steps = seed;
                for (j, v) in rx.iter_mut().enumerate() {
                    *v = (j as f64 + seed as f64).sin();
                }
                for (i, v) in ry.iter_mut().enumerate() {
                    *v = (i as f64 + seed as f64).cos();
                }
                b.solve(&a, &rx, &ry, &mut dx, &mut dy).unwrap();
                a.mul_vec(&dx, &mut ax);
                a.mul_transpose_vec(&dy, &mut aty);
                for j in 0..n {
                    assert!((aty[j] - d[j] * dx[j] - rx[j]).abs() < 1e-7);
                }
                for i in 0..m {
                    assert!((ax[i] + b.reg * dy[i] - ry[i]).abs() < 1e-7);
                }
            }
        }
    }

    #[test]
    fn planted_optima_with_dependent_border_and_free_variables() {
        use crate::{BoxedIpmSolver, BoxedLpInput};
        let mut a = example();
        let (m, n) = (a.num_rows, a.num_cols);
        let mut x = vec![0.; n];
        let mut y = vec![0.; m];
        let mut b = vec![0.; m];
        let mut c = vec![0.; n];
        let mut lo = vec![-1.; n];
        let mut hi = vec![2.; n];
        for j in (3..n).step_by(2) {
            lo[j] = f64::NEG_INFINITY;
            hi[j] = f64::INFINITY;
        }
        let mut state = 4051u64;
        let mut uniform = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            (state >> 32) as f64 / 4294967296.
        };
        let trials = std::env::var("XEPA_BORDER_CASES")
            .ok()
            .and_then(|n| n.parse().ok())
            .unwrap_or(4);
        for case in 0..trials {
            // Generate the RHS from a feasible point and the cost from
            // independent row multipliers and signed bound prices. KKT
            // proves its value globally even if the minimizer is nonunique.
            for i in 0..m {
                a.values[i] = 2. * uniform() - 1.;
                a.values[m + i] = uniform() - 0.5;
                a.values[2 * m + i] = a.values[i] + a.values[m + i];
                y[i] = uniform() - 0.5;
            }
            a.mul_transpose_vec(&y, &mut c);
            let sense = if case % 2 == 0 { 1. } else { -1. };
            for j in 0..n {
                let price = if j < 3 { uniform() - 0.5 } else { 0. };
                x[j] = if price > 0. {
                    lo[j]
                } else if price < 0. {
                    hi[j]
                } else {
                    uniform()
                };
                c[j] = sense * (c[j] + price);
            }
            a.mul_vec(&x, &mut b);
            let lp = BoxedLpInput {
                a: &a,
                cost: &c,
                row_lower: &b,
                row_upper: &b,
                col_lower: &lo,
                col_upper: &hi,
                minimize: sense > 0.,
                offset: 1.,
            };
            let r = BoxedIpmSolver::with_defaults().solve(&lp, None);
            let exact = 1. + super::super::dot(&x, &c);
            assert_eq!(r.status, IPMStatus::Optimal, "case {case}");
            assert!((r.primal_objective - exact).abs() <= 1e-6 * (1. + exact.abs()));
            assert!((r.dual_objective - exact).abs() <= 1e-6 * (1. + exact.abs()));
            a.mul_vec(&r.x, &mut y);
            assert!(y.iter().zip(&b).all(|(p, q)| (p - q).abs() <= 1e-6));
            assert!(
                r.x.iter()
                    .enumerate()
                    .all(|(j, &v)| v >= lo[j] - 1e-6 && v <= hi[j] + 1e-6)
            );
        }
    }

    #[test]
    fn storage_and_component_limits_decline_before_dense_allocation() {
        let mut a = example();
        assert!(Border::analyze(&a, 1).is_none());
        a.num_cols += 1;
        a.row_indices.extend(0..MAX_BLOCK);
        a.values.extend([1.; MAX_BLOCK]);
        a.col_ptrs.push(a.values.len());
        assert!(Border::analyze(&a, 1 << 20).is_none());
    }
}
