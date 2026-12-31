//! Pool divisible activity across identical activated capacity rows.
//! Switches retain their original costs, bounds and side constraints.
//! Continuous columns may be pooled only if every other row and the
//! objective see the same coefficients in every copy.
//!
//! In a group with z active switches, replace each set of copies by
//! its total t. Summing the capacities gives w't <= C z. Include
//! t_j <= u_j z for finite bounds unless an unchanged row implies it.
//! Conversely, z > 0 allows an equal split t/z among the active copies.
//! For z = 0, strict positivity of every weight forces all totals to zero.

use super::{Integrality, LpProblem};
use std::collections::BTreeMap;
use std::time::Instant;
use xepa_core::{CscMatrix, CsrMatrix, execution};

#[derive(Eq, PartialEq, Ord, PartialOrd)]
struct Load {
    cost: u64,
    weight: u64,
    upper: u64,
    outside: Vec<(usize, u64)>,
}

struct Unit {
    row: usize,
    switch: usize,
    loads: Vec<usize>,
}

pub(super) struct Recovery {
    original: usize,
    groups: Vec<Vec<Unit>>,
}

impl Recovery {
    pub(super) fn lift(&self, x: &mut Vec<f64>) -> bool {
        if x.len() != self.original + self.groups.len() {
            return false;
        }
        for (k, group) in self.groups.iter().enumerate() {
            let count = x[self.original + k];
            if group.iter().any(|u| x[u.switch] != 0. && x[u.switch] != 1.)
                || group.iter().map(|u| x[u.switch]).sum::<f64>() != count
            {
                return false;
            }
            for (i, &j) in group[0].loads.iter().enumerate() {
                let v = if count > 0. { x[j] / count } else { 0. };
                for unit in group {
                    x[unit.loads[i]] = v * x[unit.switch];
                }
            }
        }
        x.truncate(self.original);
        true
    }
}

// A common nonnegative row may already cap the entire load at one
// unit's upper bound. Otherwise add an explicit perspective bound.
fn capped(p: &LpProblem, a: &CsrMatrix, key: &Load, work: &mut usize) -> bool {
    let ub = f64::from_bits(key.upper);
    if ub == f64::INFINITY {
        return true;
    }
    key.outside.iter().any(|&(i, bits)| {
        let v = f64::from_bits(bits);
        let rhs = p.row_upper[i];
        // Strict inequality remains safe when the product rounds up.
        if v <= 0. || !rhs.is_finite() || !(v * ub > rhs || (v == 1. && ub >= rhs)) {
            return false;
        }
        let (ids, vals) = a.row_slice(i);
        let Some(left) = work.checked_sub(ids.len()) else {
            return false;
        };
        *work = left;
        ids.iter()
            .zip(vals)
            .all(|(&j, &c)| p.col_lower[j] >= 0. && c >= 0.)
    })
}

type Classes = BTreeMap<(u64, Vec<Load>), Vec<Unit>>;

fn candidates(p: &LpProblem, a: &CsrMatrix, end: Instant) -> Option<Classes> {
    let mut classes = Classes::new();
    let mut work = 800000usize;
    for i in 0..p.num_rows {
        if i % 64 == 0 && (Instant::now() >= end || execution::cancelled()) {
            return None;
        }
        if p.row_lower[i] != f64::NEG_INFINITY || p.row_upper[i] != 0. {
            continue;
        }
        let (ids, vs) = a.row_slice(i);
        if !(3..=4096).contains(&ids.len()) || !ids.windows(2).all(|w| w[0] < w[1]) {
            continue;
        }
        let Some(s) = vs.iter().position(|&v| v < 0.) else {
            continue;
        };
        let switch = ids[s];
        if !vs[s].is_finite()
            || p.integrality[switch] == Integrality::Continuous
            || p.col_lower[switch] != 0.
            || p.col_upper[switch] != 1.
        {
            continue;
        }
        if ids.iter().zip(vs).any(|(&j, &v)| {
            j != switch
                && (p.integrality[j] != Integrality::Continuous
                    || p.col_lower[j] != 0.
                    || !(p.col_upper[j] > 0.)
                    || v <= 0.
                    || !v.is_finite())
        }) {
            continue;
        }
        let mut loads = Vec::with_capacity(ids.len() - 1);
        for (&j, &v) in ids.iter().zip(vs) {
            if j == switch {
                continue;
            }
            let (rs, cs) = p.a_matrix.col_slice(j);
            work = work.checked_sub(rs.len())?;
            let outside = rs
                .iter()
                .zip(cs)
                .filter_map(|(&r, &c)| (r != i).then_some((r, c.to_bits())))
                .collect();
            loads.push((
                Load {
                    cost: p.cost[j].to_bits(),
                    weight: v.to_bits(),
                    upper: p.col_upper[j].to_bits(),
                    outside,
                },
                j,
            ));
        }
        loads.sort_unstable();
        let (keys, loads) = loads.into_iter().unzip();
        classes
            .entry((vs[s].to_bits(), keys))
            .or_default()
            .push(Unit {
                row: i,
                switch,
                loads,
            });
    }
    classes.retain(|_, units| units.len() > 1);
    (!classes.is_empty()).then_some(classes)
}

pub(super) fn pool(p: &LpProblem, end: Instant) -> Option<(LpProblem, Recovery)> {
    if p.num_cols > 150000
        || p.num_rows > 100000
        || p.a_matrix.nnz() > 800000
        || p.num_cols.saturating_sub(p.num_integers()) < 4
        || Instant::now() >= end
    {
        return None;
    }
    let a = p.a_matrix.to_csr();
    let classes = candidates(p, &a, end)?;
    let mut work = 800000usize;
    let mut groups = Vec::new();
    let mut seen = vec![false; p.num_cols];
    let mut changes = vec![None; p.num_cols];
    let mut extra = Vec::new();
    let mut removed = 0;
    let mut limits = Vec::new();
    for ((cap, keys), units) in classes {
        if Instant::now() >= end || execution::cancelled() {
            return None;
        }
        // No column can participate in two transformations. Shared
        // switches or intersecting load blocks stay in their original form.
        let mut group = Vec::new();
        for u in units {
            if seen[u.switch] || u.loads.iter().any(|&j| seen[j]) {
                continue;
            }
            seen[u.switch] = true;
            for &j in &u.loads {
                seen[j] = true;
            }
            group.push(u);
        }
        if group.len() < 2 {
            continue;
        }
        // Replace each switch entry in its old row by a unit entry
        // in sum(switch) = z. One capacity row carries the new totals.
        let z = p.num_cols + groups.len();
        let row = p.num_rows + limits.len();
        limits.push((0., 0.));
        for (k, unit) in group.iter().enumerate() {
            changes[unit.switch] = Some((unit.row, row));
            if k > 0 {
                removed += unit.loads.len();
            }
        }
        extra.push((row, z, -1.));
        extra.push((group[0].row, z, f64::from_bits(cap)));
        for (&j, key) in group[0].loads.iter().zip(&keys) {
            if !capped(p, &a, key, &mut work) {
                let i = p.num_rows + limits.len();
                limits.push((f64::NEG_INFINITY, 0.));
                extra.push((i, j, 1.));
                extra.push((i, z, -p.col_upper[j]));
            }
        }
        groups.push(group);
    }
    // Keep the smaller original formulation when the prospective
    // column reduction would not pay for the extra count rows.
    if groups.is_empty() || removed * 4 < p.num_cols || Instant::now() >= end {
        return None;
    }
    let mut q = p.clone();
    q.col_names.clear();
    q.row_names.clear();
    for group in &groups {
        q.cost.push(0.);
        q.col_lower.push(0.);
        q.col_upper.push(group.len() as f64);
        q.integrality.push(Integrality::Integer);
        for (k, u) in group.iter().enumerate() {
            for &j in &u.loads {
                q.col_upper[j] = if k == 0 { f64::INFINITY } else { 0. };
            }
        }
    }
    for (l, h) in limits {
        q.row_lower.push(l);
        q.row_upper.push(h);
    }
    q.num_cols = q.cost.len();
    q.num_rows = q.row_lower.len();
    let nnz = p.a_matrix.nnz() + extra.len();
    let (mut rows, mut cols, mut vals) = (
        Vec::with_capacity(nnz),
        Vec::with_capacity(nnz),
        Vec::with_capacity(nnz),
    );
    for (j, change) in changes.iter().enumerate() {
        if j % 4096 == 0 && (execution::cancelled() || Instant::now() >= end) {
            return None;
        }
        let (rs, cs) = p.a_matrix.col_slice(j);
        for (&i, &v) in rs.iter().zip(cs) {
            let (i, v) = match change {
                Some((old, new)) if i == *old => (*new, 1.),
                _ => (i, v),
            };
            rows.push(i);
            cols.push(j);
            vals.push(v);
        }
    }
    for (i, j, v) in extra {
        rows.push(i);
        cols.push(j);
        vals.push(v);
    }
    q.a_matrix = CscMatrix::from_coo(&rows, &cols, &vals, q.num_rows, q.num_cols);
    Some((
        q,
        Recovery {
            original: p.num_cols,
            groups,
        },
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::heuristics::{compute_objective, valid_incumbent};
    use std::time::Duration;
    use xepa_core::ObjSense;

    // Two capacity rows with distinct activation costs and a side row
    // that distinguishes the switches. Load B appears before A in copy 2.
    fn pair() -> LpProblem {
        let inf = f64::INFINITY;
        LpProblem {
            name: "divisible".into(),
            num_cols: 6,
            num_rows: 5,
            a_matrix: CscMatrix::from_coo(
                &[0, 2, 1, 2, 0, 3, 0, 4, 1, 4, 1, 3],
                &[0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5],
                &[-6., 1., -6., -1., 1., 1., 2., 1., 2., 1., 1., 1.],
                5,
                6,
            ),
            cost: vec![7., 3., -2., 1., 1., -2.],
            col_lower: vec![0.; 6],
            col_upper: vec![1., 1., 2., 3., 3., 2.],
            row_lower: vec![-inf, -inf, -1., -inf, -inf],
            row_upper: vec![0., 0., 0., 4., 3.],
            offset: -3.,
            sense: ObjSense::Minimize,
            integrality: vec![
                Integrality::Binary,
                Integrality::Binary,
                Integrality::Continuous,
                Integrality::Continuous,
                Integrality::Continuous,
                Integrality::Continuous,
            ],
            col_names: vec![],
            row_names: vec![],
        }
    }

    #[test]
    fn pooled_totals_preserve_every_feasible_dispatch_and_cost() {
        let p = pair();
        let (q, recover) = pool(&p, Instant::now() + Duration::from_secs(1)).unwrap();
        // Count equality plus a perspective row for A. The last original
        // row caps B even after pooling.
        assert_eq!((q.num_cols, q.num_rows), (7, 7));
        let mut cases = 0;
        for bits in 0..4 {
            let (u, v) = ((bits & 1) as f64, (bits >> 1) as f64);
            for k in 0..144 {
                let a = (k % 3) as f64;
                let b = (k / 3 % 4) as f64;
                let d = (k / 12 % 4) as f64;
                let c = (k / 48) as f64;
                let x = [u, v, a, b, d, c];
                if !valid_incumbent(&p, &x) {
                    continue;
                }
                let mut y = vec![u, v, a + c, b + d, 0., 0., u + v];
                assert!(valid_incumbent(&q, &y));
                let z = compute_objective(&p, &x);
                assert_eq!(compute_objective(&q, &y), z);
                assert!(recover.lift(&mut y));
                assert!(valid_incumbent(&p, &y));
                assert_eq!(compute_objective(&p, &y), z);
                cases += 1;
            }
        }
        assert!(cases > 50);
        assert!(!valid_incumbent(&q, &[0., 1., 3., 0., 0., 0., 1.]));
        assert!(!recover.lift(&mut vec![0., 1., 0., 0., 0., 0., 2.]));
    }

    #[test]
    fn exact_signatures_include_cost_capacity_domain_and_external_rows() {
        let end = Instant::now() + Duration::from_secs(1);
        let mut p = pair();
        p.cost[4] = p.cost[4].next_up();
        assert!(pool(&p, end).is_none());
        let mut p = pair();
        p.a_matrix.values[2] = -5.;
        assert!(pool(&p, end).is_none());
        let mut p = pair();
        p.col_upper[5] = 1.;
        assert!(pool(&p, end).is_none());
        let mut p = pair();
        p.integrality[2] = Integrality::Integer;
        assert!(pool(&p, end).is_none());
        let mut p = pair();
        p.a_matrix.values[11] = -1.;
        assert!(pool(&p, end).is_none());
        assert!(pool(&pair(), Instant::now()).is_none());
    }
}
