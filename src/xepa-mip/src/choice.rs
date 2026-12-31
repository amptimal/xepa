//! Disjunctive bound strengthening over at-most-one sets.
//!
//! For each choice b, evaluate short rows with b=1 and all its clique
//! neighbors zero. An impossible choice can be fixed. If a group G implies
//! v <= U_b when b is selected, the whole group implies the single cut
//! v + sum((U-U_b)b for b in G) <= U. The same argument applies to -v.
//! Bounds are computed from original rows, never from local LP prices.

mod support;

use super::*;
use std::collections::BTreeMap;
use xepa_core::{CsrMatrix, execution};

fn binary(p: &LpProblem, j: usize) -> bool {
    matches!(p.integrality[j], Integrality::Integer | Integrality::Binary)
        && p.col_lower[j] == 0.
        && p.col_upper[j] == 1.
}

fn groups(p: &LpProblem, a: &CsrMatrix) -> Vec<Vec<usize>> {
    let mut membership = vec![Vec::new(); p.num_cols];
    for i in 0..p.num_rows {
        let (js, vs) = a.row_slice(i);
        if js.len() < 2 || js.len() > 4096 || js.iter().any(|&j| !binary(p, j)) {
            continue;
        }
        if (p.row_upper[i] == 1. && vs.iter().all(|&v| v == 1.))
            || (p.row_lower[i] == -1. && vs.iter().all(|&v| v == -1.))
        {
            for &j in js {
                if membership[j].len() < 8 && membership[j].last() != Some(&i) {
                    membership[j].push(i);
                }
            }
        }
    }
    membership
}

#[derive(Clone, Copy)]
struct Implication {
    variable: usize,
    sign: f64,
    upper: f64,
}

struct Domains {
    membership: Vec<Vec<usize>>,
    lower: Vec<f64>,
    upper: Vec<f64>,
}

impl Domains {
    fn new(p: &LpProblem, a: &CsrMatrix, membership: Vec<Vec<usize>>) -> Self {
        let mut lower = p.col_lower.clone();
        let mut upper = p.col_upper.clone();
        // Singleton limits are often written as rows instead of bounds.
        for i in 0..p.num_rows {
            if let ([j], [v]) = a.row_slice(i) {
                if !v.is_finite() || *v == 0. {
                    continue;
                }
                let (lo, hi) = if *v > 0. {
                    (p.row_lower[i], p.row_upper[i])
                } else {
                    (p.row_upper[i], p.row_lower[i])
                };
                lower[*j] = lower[*j].max((lo / v).next_down());
                upper[*j] = upper[*j].min((hi / v).next_up());
            }
        }
        Self {
            membership,
            lower,
            upper,
        }
    }

    fn conditional(
        &self,
        p: &LpProblem,
        js: &[usize],
        vs: &[f64],
        b: usize,
        side: f64,
        mut rhs: f64,
        implied: &mut Vec<Implication>,
    ) -> bool {
        // Oriented row <= rhs. Round every operation away from exclusion.
        if !rhs.is_finite() {
            return true;
        }
        let mut terms = [(0usize, 0f64, 0f64); 8];
        let mut n = 0;
        for (&j, &v) in js.iter().zip(vs) {
            let w = side * v;
            if w == 0. {
                continue;
            }
            if j == b {
                rhs = (rhs - w).next_up();
            } else if !self.membership[b]
                .iter()
                .any(|g| self.membership[j].contains(g))
            {
                let x = if w > 0. { self.lower[j] } else { self.upper[j] };
                terms[n] = (j, w, (w * x).next_down());
                n += 1;
            }
        }
        if !rhs.is_finite() {
            return true;
        }
        let mut margin = rhs;
        for &(_, _, low) in &terms[..n] {
            margin = (margin - low).next_up();
        }
        if margin.is_finite() && margin < -1e-7 {
            return false;
        }
        for &(j, w, _) in &terms[..n] {
            if p.integrality[j] != Integrality::Continuous {
                continue;
            }
            let mut residual = rhs;
            for &(k, _, low) in &terms[..n] {
                if j != k {
                    residual = (residual - low).next_up();
                }
            }
            let upper = (residual / w.abs()).next_up();
            let global = if w > 0. {
                self.upper[j]
            } else {
                -self.lower[j]
            };
            if upper.is_finite() && global.is_finite() && upper < global - 1e-7 {
                implied.push(Implication {
                    variable: j,
                    sign: w.signum(),
                    upper,
                });
            }
        }
        true
    }
}

/// Equal witness sets can produce many small rows. Keep them out of
/// the starting basis and separate only those violated by the LP.
pub(super) fn deferred(p: &LpProblem, a: &CsrMatrix, end: Instant) -> Vec<Cut> {
    if p.num_rows > 50000
        || p.num_cols > 50000
        || p.a_matrix.nnz() > 500000
        || Instant::now() >= end
    {
        return Vec::new();
    }
    let membership = groups(p, a);
    if membership.iter().all(Vec::is_empty) {
        return Vec::new();
    }
    support::derive(p, a, &membership, support::Stage::Shared, end)
}

pub(super) fn strengthen(p: &LpProblem, end: Instant) -> Option<LpProblem> {
    if p.num_rows > 50000
        || p.num_cols > 50000
        || p.a_matrix.nnz() > 500000
        || Instant::now() >= end
    {
        return None;
    }
    let a = p.a_matrix.to_csr();
    let mut cuts = capacity_cuts::derive(p, &a, end).unwrap_or_default();
    let membership = groups(p, &a);
    if membership.iter().any(|g| !g.is_empty()) {
        cuts.extend(support::derive(
            p,
            &a,
            &membership,
            support::Stage::Nested,
            end,
        ));
    }
    if p.num_integers() == p.num_cols || membership.iter().all(Vec::is_empty) {
        return (!cuts.is_empty()).then(|| relaxation::augment_problem_with_cuts(p, &cuts));
    }
    let domains = Domains::new(p, &a, membership);
    let mut fixed = vec![false; p.num_cols];
    let mut entries = 0;
    let mut bounds = Bounds::new();
    let mut implied = Vec::new();
    for i in 0..p.num_rows {
        if i % 64 == 0 && (Instant::now() >= end || execution::cancelled()) {
            return None;
        }
        let (js, vs) = a.row_slice(i);
        if !(2..=8).contains(&js.len())
            || !js.windows(2).all(|w| w[0] < w[1])
            || !js
                .iter()
                .any(|&j| p.integrality[j] == Integrality::Continuous)
        {
            continue;
        }
        for &b in js {
            if domains.membership[b].is_empty() || fixed[b] {
                continue;
            }
            implied.clear();
            if !domains.conditional(p, js, vs, b, 1., p.row_upper[i], &mut implied)
                || !domains.conditional(p, js, vs, b, -1., -p.row_lower[i], &mut implied)
            {
                fixed[b] = true;
                continue;
            }
            for &Implication {
                variable,
                sign,
                upper,
            } in &implied
            {
                for &group in &domains.membership[b] {
                    if entries >= 65536 {
                        break;
                    }
                    let values = bounds.entry((variable, sign > 0., group)).or_default();
                    let bound = values.entry(b).or_insert_with(|| {
                        entries += 1;
                        upper
                    });
                    *bound = bound.min(upper);
                }
            }
        }
    }
    let capacity_count = cuts.len();
    cuts.extend(threshold_cliques(&bounds, &fixed, end));
    for ((j, positive, _), values) in bounds {
        if values.len() < 2 {
            continue;
        }
        let rhs = if positive {
            domains.upper[j]
        } else {
            -domains.lower[j]
        };
        let mut indices = vec![j];
        let mut coefficients = vec![if positive { 1. } else { -1. }];
        for (b, v) in values {
            let delta = (rhs - v).next_down();
            if !fixed[b] && (1e-7..1e8).contains(&delta) {
                indices.push(b);
                coefficients.push(delta);
            }
        }
        if indices.len() >= 3 {
            cuts.push(Cut {
                indices,
                coefficients,
                rhs,
                sense: cuts::CutSense::Le,
                efficacy: 0.,
                cut_type: cuts::CutType::MIR,
                age: 0,
            });
        }
        if cuts.len() >= capacity_count + 512 {
            break;
        }
    }
    if !fixed.contains(&true) && cuts.is_empty() {
        return None;
    }
    let mut q = relaxation::augment_problem_with_cuts(p, &cuts);
    for (j, &zero) in fixed.iter().enumerate() {
        if zero {
            q.col_upper[j] = 0.;
        }
    }
    Some(q)
}

type Bounds = BTreeMap<(usize, bool, usize), BTreeMap<usize, f64>>;

/// At any threshold, choices implying v >= threshold cannot coexist
/// with choices implying v < threshold. A pair of disjoint at-most-one
/// groups therefore gives a clique, even across unrelated source rows.
fn threshold_cliques(bounds: &Bounds, fixed: &[bool], end: Instant) -> Vec<Cut> {
    let mut cuts = Vec::new();
    let mut budget = 1_000_000usize;
    let mut work = 0;
    for (&(j, positive, g), low) in bounds {
        if positive || low.len() < 2 {
            continue;
        }
        for (&(_, _, h), high) in bounds.range((j, true, 0)..=(j, true, usize::MAX)) {
            if g == h || high.len() < 2 {
                continue;
            }
            let mut last = usize::MAX;
            let mut levels: Vec<_> = low
                .iter()
                .filter(|(b, _)| !fixed[**b])
                .map(|(_, &v)| -v)
                .collect();
            levels.sort_unstable_by(f64::total_cmp);
            levels.dedup();
            for threshold in levels {
                work += 1;
                budget = budget.saturating_sub(low.len() + high.len());
                if budget == 0
                    || cuts.len() >= 512
                    || (work % 64 == 0 && (Instant::now() >= end || execution::cancelled()))
                {
                    return cuts;
                }
                let mut indices = Vec::new();
                for (&b, &v) in high {
                    if !fixed[b] && v < threshold - 1e-7 {
                        indices.push(b);
                    }
                }
                if indices.is_empty() || indices.len() == last {
                    continue;
                }
                last = indices.len();
                for (&b, &v) in low {
                    if !fixed[b] && -v >= threshold {
                        indices.push(b);
                    }
                }
                indices.sort_unstable();
                indices.dedup();
                if indices.len() > last {
                    cuts.push(Cut {
                        coefficients: vec![1.; indices.len()],
                        indices,
                        rhs: 1.,
                        sense: cuts::CutSense::Le,
                        efficacy: 0.,
                        cut_type: cuts::CutType::Clique,
                        age: 0,
                    });
                }
            }
        }
    }
    cuts
}

#[cfg(test)]
mod tests {
    use super::*;
    use xepa_core::CscMatrix;

    fn model(reverse: bool, cap: f64) -> LpProblem {
        // b0+b1+b2<=1, b3+b4<=1. The first group tightens
        // the upper bound on v and the second group its lower bound.
        // Selecting b2 makes the lower bound impossible even though
        // b1 could have compensated for it outside the clique.
        let rows = [
            vec![(0, 1.), (1, 1.), (2, 1.)],
            vec![(3, 1.), (4, 1.)],
            vec![(5, 1.)],
            vec![(5, -1.)],
            vec![(0, 9.), (5, 1.)],
            vec![(1, 7.), (5, 1.)],
            vec![(1, -20.), (2, 11.), (5, 1.)],
            vec![(3, 8.), (5, -1.)],
            vec![(4, 2.), (5, -1.)],
        ];
        let rhs = [cap, 1., 10., 0., 10., 10., 10., 0., 0.];
        let mut r = vec![];
        let mut c = vec![];
        let mut v = vec![];
        let mut lo = vec![];
        let mut hi = vec![];
        for (i, row) in rows.iter().enumerate() {
            let flip = (i % 2 == 0) == reverse;
            for &(j, a) in row {
                r.push(i);
                c.push(j);
                v.push(if flip { -a } else { a });
            }
            lo.push(if flip { -rhs[i] } else { f64::NEG_INFINITY });
            hi.push(if flip { f64::INFINITY } else { rhs[i] });
        }
        let mut integrality = vec![Integrality::Binary; 6];
        integrality[5] = Integrality::Continuous;
        LpProblem {
            name: String::new(),
            num_cols: 6,
            num_rows: rows.len(),
            a_matrix: CscMatrix::from_coo(&r, &c, &v, rows.len(), 6),
            cost: vec![0.; 6],
            col_lower: vec![0., 0., 0., 0., 0., f64::NEG_INFINITY],
            col_upper: vec![1., 1., 1., 1., 1., f64::INFINITY],
            row_lower: lo,
            row_upper: hi,
            offset: 0.,
            sense: ObjSense::Minimize,
            col_names: vec![],
            row_names: vec![],
            integrality,
        }
    }

    #[test]
    fn all_binary_assignments_and_interval_vertices_survive() {
        for reverse in [false, true] {
            for cap in [1., 2.] {
                let p = model(reverse, cap);
                let q = strengthen(&p, Instant::now() + Duration::from_secs(2)).unwrap();
                assert_eq!(q.col_upper[2], cap - 1.);
                if cap == 1. {
                    assert!(q.num_rows >= p.num_rows + 4);
                }
                for mask in 0..32 {
                    let mut x: Vec<f64> = (0..6).map(|j| ((mask >> j) & 1) as f64).collect();
                    for k in 0..=20 {
                        x[5] = k as f64 / 2.;
                        assert_eq!(
                            is_integer_feasible(&p, &x),
                            is_integer_feasible(&q, &x),
                            "{x:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn incompatible_thresholds_strengthen_the_fractional_relaxation() {
        let p = model(false, 1.);
        let q = strengthen(&p, Instant::now() + Duration::from_secs(2)).unwrap();
        let x = [0.55, 0., 0., 0.55, 0., 5.];
        let a = q.a_matrix.to_csr();
        let mut separated = false;
        for i in 0..q.num_rows {
            let (js, vs) = a.row_slice(i);
            let value = js.iter().zip(vs).map(|(&j, &v)| x[j] * v).sum::<f64>();
            if i < p.num_rows {
                assert!(q.row_lower[i] <= value && value <= q.row_upper[i]);
            } else if !js.contains(&5) && value > q.row_upper[i] {
                separated = true;
            }
        }
        assert!(separated);
        assert!(strengthen(&p, Instant::now()).is_none());
    }
}
