//! Row extension by a block triangular solve. Each batch contributes
//! [B 0; C I], with C in the basis order at insertion. A pivot after the
//! batch acts on *all* rows. Reordering it across C would change the basis.
use super::{RefCell, SpareEtas, SparseLU};
use std::sync::Arc;
use xepa_core::CscMatrix;

#[derive(Clone)]
pub(super) struct Border {
    core: Arc<SparseLU>,
    blocks: Vec<Arc<Block>>,
}

struct Block {
    after: usize,
    // (new row, old basis position, coefficient)
    entries: Vec<(usize, usize, f64)>,
}

thread_local! {
    static TRANSPOSE: RefCell<Vec<f64>> = const { RefCell::new(Vec::new()) };
}

impl SparseLU {
    /// Freeze the current factor (including FT transformations) exactly
    /// once. Subsequent blocks and product-form pivots share the same core.
    pub(crate) fn append_slacks(&mut self, rows: &CscMatrix, index: &[usize]) {
        let mut entries = Vec::new();
        let mut k = 0;
        // Skip empty columns in very wide sparse cuts.
        while k < rows.values.len() {
            let j = rows.col_ptrs.partition_point(|&p| p <= k) - 1;
            let end = rows.col_ptrs[j + 1];
            let pos = index[j];
            if pos < self.m {
                entries
                    .extend((k..end).map(|i| (self.m + rows.row_indices[i], pos, rows.values[i])));
            }
            k = end;
        }
        if self.border.is_none() {
            let next = Self {
                m: self.m,
                base: self.base.clone(),
                border: None,
                dse: std::mem::take(&mut self.dse),
                forrest: None,
                ft_update_count: self.ft_update_count,
                ft_etas: Vec::new(),
                eta_readers: Vec::new(),
                spare_etas: SpareEtas::default(),
                initial_nnz: self.initial_nnz,
                ft_fill: self.ft_fill,
                pivot_history: Vec::new(),
            };
            let core = Arc::new(std::mem::replace(self, next));
            self.border = Some(Box::new(Border {
                core,
                blocks: vec![],
            }));
        }
        self.initial_nnz += entries.len() + rows.nrows;
        self.border.as_mut().unwrap().blocks.push(Arc::new(Block {
            after: self.ft_etas.len(),
            entries,
        }));
        if self.dse.len() == self.m {
            self.dse.resize(self.m + rows.nrows, 1.);
        }
        self.m += rows.nrows;
    }

    pub(super) fn bordered_ftran(&self, border: &Border, b: &[f64], x: &mut [f64]) {
        let n = border.core.m;
        border.core.ftran(&b[..n], &mut x[..n]);
        x[n..].copy_from_slice(&b[n..]);
        let mut start = 0;
        for block in &border.blocks {
            Self::forward_etas(&self.ft_etas[start..block.after], x);
            for &(i, j, a) in &block.entries {
                x[i] -= a * x[j];
            }
            start = block.after;
        }
        Self::forward_etas(&self.ft_etas[start..], x);
    }

    /// Hyper-sparse bordered FTRAN: keeps `border.core` on its hyper-sparse
    /// indexed path and applies border blocks + trailing etas sparsely.
    pub(super) fn bordered_ftran_indexed(
        &self,
        border: &Border,
        b_indices: &[usize],
        b_values: &[f64],
        x: &mut [f64],
        ws: &mut super::hyper::HyperWorkspace,
        support: &mut Vec<usize>,
    ) {
        let n = border.core.m;
        let mut core_idx = Vec::new();
        let mut core_val = Vec::new();
        let mut extra_idx = Vec::new();
        for (&i, &v) in b_indices.iter().zip(b_values.iter()) {
            if i < n {
                core_idx.push(i);
                core_val.push(v);
            } else if v != 0.0 {
                x[i] = v;
                extra_idx.push(i);
            }
        }
        if !core_idx.is_empty() {
            border
                .core
                .ftran_indexed(&core_idx, &core_val, &mut x[..n], ws, support);
        }
        for &i in support.iter() {
            ws.mark1[i] = true;
        }
        for i in extra_idx {
            if !ws.mark1[i] {
                ws.mark1[i] = true;
                support.push(i);
            }
        }
        let mut start = 0;
        for block in &border.blocks {
            for eta in &self.ft_etas[start..block.after] {
                eta.apply_indexed(x, ws, support);
            }
            for &(i, j, a) in &block.entries {
                let xj = x[j];
                if xj != 0.0 {
                    x[i] -= a * xj;
                    if x[i] != 0.0 && !ws.mark1[i] {
                        ws.mark1[i] = true;
                        support.push(i);
                    }
                }
            }
            start = block.after;
        }
        for eta in &self.ft_etas[start..] {
            eta.apply_indexed(x, ws, support);
        }
        for &i in support.iter() {
            ws.mark1[i] = false;
        }
        support.retain(|&i| x[i] != 0.0);
    }

    pub(super) fn bordered_btran(&self, border: &Border, b: &[f64], x: &mut [f64]) {
        let n = border.core.m;
        TRANSPOSE.with_borrow_mut(|work| {
            work.resize(self.m, 0.);
            work.copy_from_slice(b);
            let mut end = self.ft_etas.len();
            for block in border.blocks.iter().rev() {
                Self::reverse_etas(&self.ft_etas[block.after..end], work);
                for &(i, j, a) in &block.entries {
                    work[j] -= a * work[i];
                }
                end = block.after;
            }
            Self::reverse_etas(&self.ft_etas[..end], work);
            x[n..].copy_from_slice(&work[n..]);
            border.core.btran(&work[..n], &mut x[..n]);
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lu::markowitz::factorize;
    fn factor(a: &[Vec<f64>]) -> SparseLU {
        let n = a.len();
        let ptr: Vec<_> = (0..=n).map(|j| j * n).collect();
        let idx: Vec<_> = (0..n).cycle().take(n * n).collect();
        factorize(n, &ptr, &idx, &a.concat(), 0.1).unwrap()
    }
    fn check(lu: &SparseLU, cols: &[Vec<f64>]) {
        let exact = factor(cols);
        let rhs: Vec<_> = (0..lu.m).map(|i| 1. + i as f64).collect();
        let mut x = vec![0.; lu.m];
        let mut y = x.clone();
        for solve in [SparseLU::ftran, SparseLU::btran] {
            solve(lu, &rhs, &mut x);
            solve(&exact, &rhs, &mut y);
            for (v, w) in x.iter().zip(&y) {
                assert!((v - w).abs() < 1e-10, "{x:?} vs {y:?}");
            }
        }
    }
    #[test]
    fn row_batches_interleave_with_basis_exchanges_in_both_directions() {
        for ft in [false, true] {
            let mut cols = vec![vec![2., 1.], vec![3., -2.]];
            let mut lu = factor(&cols);
            if ft {
                lu.enable_forrest()
            } else {
                cols[0] = vec![1., 5.];
                let mut pivot = [0.; 2];
                lu.ftran(&cols[0], &mut pivot);
                assert!(lu.update(&pivot, 0));
            }
            let saved = lu.clone();
            let before = cols.clone();
            for step in 0..10 {
                let last = lu.m - 1;
                let c = CscMatrix::from_coo(&[0, 0, 0], &[0, 1, 2], &[0.125, -0.25, 17.], 1, 3);
                lu.append_slacks(&c, &[0, last, usize::MAX]);
                lu.enable_forrest();
                for (j, col) in cols.iter_mut().enumerate() {
                    col.push(if j == 0 {
                        0.125
                    } else if j == last {
                        -0.25
                    } else {
                        0.
                    });
                }
                cols.push(vec![0.; lu.m]);
                cols[lu.m - 1][lu.m - 1] = 1.;
                check(&lu, &cols);
                let pos = if step % 2 == 0 { lu.m - 1 } else { 0 };
                cols[pos][0] += 0.25;
                cols[pos][lu.m - 1] += 0.5;
                let mut pivot = vec![0.; lu.m];
                lu.ftran(&cols[pos], &mut pivot);
                assert!(lu.update(&pivot, pos));
                check(&lu, &cols);
            }
            check(&saved, &before);
        }
    }
}
