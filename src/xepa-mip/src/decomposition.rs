//! Sparse construction of restricted masters and auxiliary LPs.
use super::{Integrality, LpProblem, ObjSense};
use xepa_core::CscMatrix;

#[derive(Default)]
pub(super) struct Rows {
    pub(super) ii: Vec<usize>,
    pub(super) jj: Vec<usize>,
    pub(super) values: Vec<f64>,
    pub(super) lower: Vec<f64>,
    pub(super) upper: Vec<f64>,
}

impl Rows {
    pub(super) fn add(&mut self, terms: impl IntoIterator<Item = (usize, f64)>, lo: f64, hi: f64) {
        for (j, a) in terms {
            if a != 0. {
                self.ii.push(self.lower.len());
                self.jj.push(j);
                self.values.push(a);
            }
        }
        self.lower.push(lo);
        self.upper.push(hi);
    }

    pub(super) fn model(&self, cost: Vec<f64>, lower: Vec<f64>, upper: Vec<f64>) -> LpProblem {
        let n = cost.len();
        let m = self.lower.len();
        LpProblem {
            name: "decomposition".into(),
            num_cols: n,
            num_rows: m,
            a_matrix: CscMatrix::from_coo(&self.ii, &self.jj, &self.values, m, n),
            col_lower: lower,
            col_upper: upper,
            row_lower: self.lower.clone(),
            row_upper: self.upper.clone(),
            cost,
            offset: 0.,
            sense: ObjSense::Minimize,
            integrality: vec![Integrality::Continuous; n],
            row_names: vec![],
            col_names: vec![],
        }
    }
}
