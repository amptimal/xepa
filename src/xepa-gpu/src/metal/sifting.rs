//! Apple Silicon Metal GPU column pricer for ultra-wide sifting.
//!
//! Uploads the CSC constraint matrix and objective vector once into unified
//! memory (`MTLResourceStorageModeShared`). On each sifting round, computes a
//! conservative `f32` lower bound on reduced cost `c_j - a_j^T y - 1e-5 * (|c_j| + |a_j|^T |y|)`
//! across all columns in parallel on the GPU, then verifies only the small set
//! of candidate columns in exact `f64` on the CPU.
use super::device::{Launch, Session};
use super::valid;
use xepa_core::LpProblem;

pub struct MetalColumnPricer {
    session: Session,
    n: usize,
    m: usize,
    ptr: u32,
    row: u32,
    val: u32,
    cost: u32,
    y_buf: u32,
    rc_lb: u32,
    wide_idx: Option<(u32, usize)>,
    y_f32: Vec<f32>,
}

impl MetalColumnPricer {
    /// Upload `p`'s CSC matrix and costs to unified-memory Metal buffers.
    pub fn new(p: &LpProblem) -> Option<Self> {
        if !valid(p) || p.num_cols == 0 || p.num_rows == 0 || p.a_matrix.nnz() > 50_000_000 {
            return None;
        }
        let mut session = Session::new()?;
        let a = &p.a_matrix;
        let ptr = session.indices(&a.col_ptrs)?;
        let row = session.indices(&a.row_indices)?;
        let vals_f32: Vec<f32> = a.values.iter().map(|&v| v as f32).collect();
        let val = session.f(&vals_f32)?;
        let cost_f32: Vec<f32> = p.cost.iter().map(|&v| v as f32).collect();
        let cost = session.f(&cost_f32)?;
        let y_buf = session.alloc(p.num_rows)?;
        let rc_lb = session.alloc(p.num_cols)?;
        let wide_cols: Vec<usize> = a
            .col_ptrs
            .windows(2)
            .enumerate()
            .filter_map(|(j, w)| (w[1] - w[0] > 64).then_some(j))
            .collect();
        let wide_idx = if wide_cols.is_empty() {
            None
        } else {
            let slot = session.indices(&wide_cols)?;
            Some((slot, wide_cols.len()))
        };
        Some(Self {
            session,
            n: p.num_cols,
            m: p.num_rows,
            ptr,
            row,
            val,
            cost,
            y_buf,
            rc_lb,
            wide_idx,
            y_f32: vec![0.0_f32; p.num_rows],
        })
    }

    /// Screen all inactive columns on GPU and push exact-`f64`-verified negative
    /// reduced cost columns `(rc_f64, col_idx)` into `entering`.
    ///
    /// Returns `None` if `y` cannot be safely represented in `f32` or GPU launch fails
    /// (caller should fall back to exact CPU pricing).
    pub fn price_inactive(
        &mut self,
        p: &LpProblem,
        y: &[f64],
        active: &[bool],
        dual_tol: f64,
        entering: &mut Vec<(f64, usize)>,
    ) -> Option<()> {
        if p.sense != xepa_core::ObjSense::Minimize
            || y.len() != self.m
            || active.len() != self.n
            || p.num_cols != self.n
        {
            return None;
        }
        // Reject extreme dual vectors where f32 conversion could overflow or lose margin.
        let mut max_y = 0.0_f64;
        for (dst, &v) in self.y_f32.iter_mut().zip(y.iter()) {
            let vf = v as f32;
            if !v.is_finite() || !vf.is_finite() {
                return None;
            }
            max_y = max_y.max(v.abs());
            *dst = vf;
        }
        if max_y > 1e12 {
            return None;
        }
        self.session.write(self.y_buf, &self.y_f32);
        let mut jobs = Vec::with_capacity(2);
        jobs.push(Launch::new(
            c"price_cols",
            self.n,
            &[
                self.ptr, self.row, self.val, self.cost, self.y_buf, self.rc_lb,
            ],
            &[self.n as u32],
        ));
        if let Some((w_slot, w_len)) = self.wide_idx {
            jobs.push(Launch::new(
                c"price_cols_wide",
                w_len * 128,
                &[
                    self.ptr, self.row, self.val, self.cost, self.y_buf, w_slot, self.rc_lb,
                ],
                &[self.n as u32],
            ));
        }
        self.session.run(&jobs)?;
        let threshold_f32 = -(dual_tol.min(1e-9) as f32);
        let exact_tol = -dual_tol.min(1e-9);
        let rc_lb = self.session.read(self.rc_lb);
        let a = &p.a_matrix;
        for (j, (&lb, &in_use)) in rc_lb.iter().zip(active.iter()).enumerate() {
            if in_use {
                continue;
            }
            if !lb.is_finite() || lb < threshold_f32 || !p.col_lower[j].is_finite() {
                // Exact f64 verification of screened candidate.
                let mut dot = 0.0_f64;
                for k in a.col_ptrs[j]..a.col_ptrs[j + 1] {
                    dot += a.values[k] * y[a.row_indices[k]];
                }
                let rc = p.cost[j] - dot;
                if !rc.is_finite() {
                    return None;
                }
                if rc < exact_tol {
                    entering.push((rc, j));
                }
            }
        }
        Some(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use xepa_core::{CscMatrix, Integrality, ObjSense};

    #[test]
    fn metal_column_pricer_matches_exact_cpu_pricing_on_narrow_and_wide_columns() {
        if !super::super::available() {
            return;
        }
        let m = 600usize;
        let n = 1024usize;
        let mut col_ptrs = Vec::with_capacity(n + 1);
        let mut row_indices = Vec::new();
        let mut values = Vec::new();
        col_ptrs.push(0);
        // Column 0 is wide (600 nonzeros > 512), remaining columns are sparse.
        for i in 0..m {
            row_indices.push(i);
            values.push(if i % 2 == 0 { 1.0 } else { -0.5 });
        }
        col_ptrs.push(row_indices.len());
        for j in 1..n {
            let r1 = j % m;
            let r2 = (j * 7 + 3) % m;
            if r1 < r2 {
                row_indices.push(r1);
                values.push(1.5);
                row_indices.push(r2);
                values.push(-2.0);
            } else if r2 < r1 {
                row_indices.push(r2);
                values.push(-2.0);
                row_indices.push(r1);
                values.push(1.5);
            } else {
                row_indices.push(r1);
                values.push(1.5);
            }
            col_ptrs.push(row_indices.len());
        }
        let cost: Vec<f64> = (0..n).map(|j| ((j % 17) as f64) - 4.0).collect();
        let p = LpProblem {
            name: "sift-test".into(),
            num_rows: m,
            num_cols: n,
            a_matrix: CscMatrix {
                nrows: m,
                ncols: n,
                col_ptrs,
                row_indices,
                values,
            },
            row_lower: vec![0.0; m],
            row_upper: vec![10.0; m],
            col_lower: vec![0.0; n],
            col_upper: vec![10.0; n],
            cost,
            integrality: vec![Integrality::Continuous; n],
            offset: 0.0,
            sense: ObjSense::Minimize,
            col_names: vec![],
            row_names: vec![],
        };
        let y: Vec<f64> = (0..m).map(|i| ((i as f64) * 0.13).sin() * 2.5).collect();
        let active: Vec<bool> = (0..n).map(|j| j % 11 == 0).collect();

        let mut pricer = MetalColumnPricer::new(&p).unwrap();
        let mut gpu_entering = Vec::new();
        pricer
            .price_inactive(&p, &y, &active, 1e-9, &mut gpu_entering)
            .unwrap();

        let mut cpu_entering = Vec::new();
        for j in 0..n {
            if active[j] {
                continue;
            }
            let (rows, vals) = p.a_matrix.col_slice(j);
            let dot: f64 = rows.iter().zip(vals).map(|(&r, &v)| v * y[r]).sum();
            let rc = p.cost[j] - dot;
            if rc < -1e-9 {
                cpu_entering.push((rc, j));
            }
        }
        assert_eq!(gpu_entering.len(), cpu_entering.len());
        for ((grc, gj), (crc, cj)) in gpu_entering.iter().zip(cpu_entering.iter()) {
            assert_eq!(gj, cj);
            assert!((grc - crc).abs() < 1e-12);
        }
    }
}
