//! Private objective feasibility-pump LP. Changing the target touches
//! costs and epigraph right hand sides only. No trial bounds escape.
use super::*;
use xepa_simplex::{SimplexConfig, SimplexStatus, session::LpSession};
pub(super) struct Projection {
    lp: LpSession,
    general: Vec<usize>,
    scale: f64,
}
impl Projection {
    /// Binary L1 projection only changes prices. Preserve all cut logicals
    /// and their basis. General integer targets need epigraph columns.
    pub fn start(p: &LpProblem, b: &[(usize, f64, f64)], solver: &dyn LpSolver) -> Option<Self> {
        if p.sense == ObjSense::Minimize
            && (0..p.num_cols).all(|j| {
                p.integrality[j] == Integrality::Continuous
                    || (p.col_lower[j] >= 0. && p.col_upper[j] <= 1.)
            })
            && let Some(mut lp) = solver.projection_start(p)
        {
            for &(j, l, u) in b {
                if !lp.restrict_col(j, l, u) {
                    return None;
                }
            }
            return Some(Self::with_session(p, lp, vec![]));
        }
        Self::new(p, b)
    }

    pub fn new(p: &LpProblem, b: &[(usize, f64, f64)]) -> Option<Self> {
        let mut q = p.clone();
        for &(j, l, u) in b {
            q.col_lower[j] = q.col_lower[j].max(l);
            q.col_upper[j] = q.col_upper[j].min(u);
            if q.col_lower[j] > q.col_upper[j] {
                return None;
            }
        }
        q.sense = ObjSense::Minimize;
        q.offset = 0.;
        let general: Vec<_> = (0..p.num_cols)
            .filter(|&j| {
                p.integrality[j] != Integrality::Continuous
                    && (p.col_lower[j] < 0. || p.col_upper[j] > 1.)
            })
            .collect();
        let mut row = vec![];
        let mut col = vec![];
        let mut val = vec![];
        for (k, &j) in general.iter().enumerate() {
            let aux = q.num_cols;
            q.num_cols += 1;
            q.a_matrix.ncols += 1;
            q.a_matrix.col_ptrs.push(q.a_matrix.values.len());
            q.col_lower.push(0.);
            q.col_upper.push(f64::INFINITY);
            q.cost.push(1.);
            q.integrality.push(Integrality::Continuous);
            row.extend([2 * k, 2 * k, 2 * k + 1, 2 * k + 1]);
            col.extend([j, aux, j, aux]);
            val.extend([1., -1., -1., -1.]);
        }
        q.col_names.clear();
        q.row_names.clear();
        let mut lp = LpSession::new(q);
        let m = 2 * general.len();
        if m > 0 {
            lp.append_rows(
                &xepa_core::CscMatrix::from_coo(&row, &col, &val, m, lp.model().num_cols),
                &vec![f64::NEG_INFINITY; m],
                &vec![0.; m],
            );
        }
        Some(Self::with_session(p, lp, general))
    }

    fn with_session(p: &LpProblem, lp: LpSession, general: Vec<usize>) -> Self {
        let norm = p.cost.iter().fold(0f64, |a, c| a.hypot(*c));
        let scale = if p.sense == ObjSense::Minimize {
            1.
        } else {
            -1.
        } / norm.max(1.);
        Self { lp, general, scale }
    }
    pub fn project(
        &mut self,
        p: &LpProblem,
        target: &[f64],
        mix: f64,
        end: Option<Instant>,
    ) -> Option<Vec<f64>> {
        for j in 0..p.num_cols {
            let c = if p.integrality[j] != Integrality::Continuous
                && p.col_lower[j] >= 0.
                && p.col_upper[j] <= 1.
            {
                if target[j] < 0.5 { 1. } else { -1. }
            } else {
                0.
            };
            self.lp.set_cost(j, c + self.scale * mix * p.cost[j]);
        }
        for (k, &j) in self.general.iter().enumerate() {
            self.lp
                .set_row_bounds(p.num_rows + 2 * k, f64::NEG_INFINITY, target[j]);
            self.lp
                .set_row_bounds(p.num_rows + 2 * k + 1, f64::NEG_INFINITY, -target[j]);
        }
        let seconds = end.map_or(0.1, |t| {
            t.saturating_duration_since(Instant::now())
                .as_secs_f64()
                .min(0.1)
        });
        if seconds <= 0. {
            return None;
        }
        let mut r = self.lp.solve(SimplexConfig {
            time_limit: seconds,
            max_iterations: 2000,
            ..Default::default()
        });
        if r.status != SimplexStatus::Optimal {
            return None;
        }
        r.x.truncate(p.num_cols);
        Some(r.x)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn unattainable_target_moves_binary_and_general() {
        let p=LpProblem::from_parsed_mps(&xepa_core::mps::parse_mps_str("NAME t\nROWS\n N obj\n G need\nCOLUMNS\n x obj 1 need 2\n y obj 1 need 1\nRHS\n r need 4\nBOUNDS\n BV b x\n UI b y 5\nENDATA\n").unwrap());
        let mut s = Projection::new(&p, &[]).unwrap();
        assert_eq!(s.project(&p, &[0., 0.], 0., None).unwrap(), vec![1., 2.]);
        assert_eq!(s.project(&p, &[0., 5.], 0., None).unwrap(), vec![0., 5.]);
    }
}
