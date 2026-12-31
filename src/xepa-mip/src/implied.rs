//! Continuous implied bounds from global at-most-one cliques.
//!
//! Conditioning a row on b=1 also zeros every incompatible literal. Given
//! bounds z <= U_b on a clique, z + sum((U-U_b)b) <= U follows by cases.
//! The same argument applied to -z gives a lower bound. The only arithmetic
//! used to eliminate other terms is directed outwards.
use super::{
    Cut, Instant, Integrality, LpProblem,
    cuts::{CutSense, CutType},
};
use std::collections::BTreeMap;
use xepa_core::CsrMatrix;

fn binary(p: &LpProblem, j: usize) -> bool {
    p.integrality[j] != Integrality::Continuous && p.col_lower[j] >= 0. && p.col_upper[j] <= 1.
}

type Group = BTreeMap<usize, f64>;
type Table = BTreeMap<(usize, bool, usize), Group>;

pub(super) fn derive(
    p: &LpProblem,
    a: &CsrMatrix,
    bounds: &super::root_propagation::Bounds,
    end: Instant,
) -> Vec<Cut> {
    if !p.integrality.iter().any(|&k| k == Integrality::Continuous) {
        return vec![];
    }
    let mut membership = vec![Vec::new(); p.num_cols];
    for i in 0..p.num_rows {
        if i % 512 == 0 && (Instant::now() >= end || xepa_core::execution::cancelled()) {
            return vec![];
        }
        let (js, cs) = a.row_slice(i);
        if js.len() < 2 || !js.iter().all(|&j| binary(p, j)) {
            continue;
        }
        for (sign, rhs) in [(1., p.row_upper[i]), (-1., -p.row_lower[i])] {
            if rhs.is_finite()
                && rhs >= 0.
                && cs
                    .iter()
                    .all(|&c| c * sign > 0. && (2. * c * sign).next_down() > rhs)
            {
                for &j in js {
                    membership[j].push(i);
                }
                break;
            }
        }
    }
    let mut table = Table::new();
    let mut terms = 0usize;
    let mut fixed = vec![false; p.num_cols];
    let mut work = 0usize;
    'rows: for i in 0..p.num_rows {
        if i % 128 == 0 && (Instant::now() >= end || xepa_core::execution::cancelled()) {
            break;
        }
        let (js, cs) = a.row_slice(i);
        if js.len() < 2 || js.windows(2).any(|v| v[0] >= v[1]) {
            continue;
        }
        let targets = js
            .iter()
            .filter(|&&j| p.integrality[j] == Integrality::Continuous)
            .count();
        if targets == 0 || targets == js.len() {
            continue;
        }
        let cost = targets
            .saturating_mul(js.len())
            .saturating_mul(js.len() - targets);
        if cost > 1_000_000 || work.saturating_add(cost) > 4_000_000 {
            continue;
        }
        work += cost;
        for (sign, rhs) in [(1., p.row_upper[i]), (-1., -p.row_lower[i])] {
            if !rhs.is_finite() {
                continue;
            }
            for (&b, &bc) in js.iter().zip(cs) {
                if fixed[b] || !binary(p, b) || p.col_upper[b] < 1. || membership[b].is_empty() {
                    continue;
                }
                for (&j, &jc) in js.iter().zip(cs) {
                    if p.integrality[j] != Integrality::Continuous || jc == 0. {
                        continue;
                    }
                    let neg = sign * jc < 0.;
                    let (lo, up) = if neg {
                        (-bounds.1[j], -bounds.0[j])
                    } else {
                        (bounds.0[j], bounds.1[j])
                    };
                    let mut rest = (rhs - sign * bc).next_up();
                    for (&k, &c) in js.iter().zip(cs) {
                        if k == j
                            || k == b
                            || membership[k]
                                .iter()
                                .any(|g| membership[b].binary_search(g).is_ok())
                        {
                            continue;
                        }
                        let bound = if sign * c > 0. {
                            bounds.0[k]
                        } else {
                            bounds.1[k]
                        };
                        rest = (-sign * c).mul_add(bound, rest).next_up();
                    }
                    let limit = (rest / jc.abs()).next_up();
                    if !limit.is_finite() {
                        continue;
                    }
                    if limit < lo - 1e-7 {
                        fixed[b] = true;
                        continue;
                    }
                    if !up.is_finite() || limit >= up - 1e-7 {
                        continue;
                    }
                    terms = terms.saturating_add(membership[b].len());
                    if terms > p.a_matrix.nnz().clamp(4096, 1_000_000) {
                        break 'rows;
                    }
                    for &g in &membership[b] {
                        let v = table.entry((j, neg, g)).or_default().entry(b).or_insert(up);
                        *v = v.min(limit);
                    }
                }
            }
        }
    }
    let mut cuts = Vec::new();
    for (j, &fix) in fixed.iter().enumerate() {
        if fix {
            cuts.push(row(vec![j], vec![1.], 0.));
        }
    }
    // On opposite sides of a common continuous column, every pair of
    // disjoint conditional intervals is an edge. Sorted threshold sweeps
    // yield whole cliques without materializing the bipartite graph.
    let mut room = p.a_matrix.nnz().clamp(4096, 1_000_000);
    'cliques: for (&(j, neg, _), lo) in &table {
        if !neg || lo.len() < 2 {
            continue;
        }
        let mut order: Vec<_> = lo
            .iter()
            .filter(|(b, _)| !fixed[**b])
            .map(|(&b, &v)| (-v, b))
            .collect();
        order.sort_unstable_by(|l, r| r.0.total_cmp(&l.0));
        for (&(_, _, _), hi) in table.range((j, false, 0)..=(j, false, usize::MAX)) {
            if hi.len() < 2 {
                continue;
            }
            if Instant::now() >= end || xepa_core::execution::cancelled() {
                break 'cliques;
            }
            let mut upper: Vec<_> = hi
                .iter()
                .filter(|(b, _)| !fixed[**b])
                .map(|(&b, &v)| (v, b))
                .collect();
            upper.sort_unstable_by(|l, r| l.0.total_cmp(&r.0));
            let mut previous = 0;
            for (k, &(t, _)) in order.iter().enumerate() {
                if order.get(k + 1).is_some_and(|q| q.0 == t) {
                    continue;
                }
                let right = upper.partition_point(|&(u, _)| u < t - 1e-7);
                if right == 0 {
                    break;
                }
                // Equal prefixes are nested. Keep only the largest.
                if right == previous {
                    cuts.pop();
                }
                if right + k + 1 > room {
                    break 'cliques;
                }
                room -= right + k + 1;
                let mut cols: Vec<_> = order[..=k]
                    .iter()
                    .chain(&upper[..right])
                    .map(|&(_, b)| b)
                    .collect();
                cols.sort_unstable();
                cols.dedup();
                let n = cols.len();
                let mut c = row(cols, vec![1.; n], 1.);
                c.cut_type = CutType::Clique;
                cuts.push(c);
                previous = right;
            }
        }
    }
    for ((j, neg, _), group) in table {
        let rhs = if neg { -bounds.0[j] } else { bounds.1[j] };
        let mut cols = vec![j];
        let mut values = vec![if neg { -1. } else { 1. }];
        for (b, limit) in group {
            let c = (rhs - limit).next_down();
            if !fixed[b] && c.is_finite() && c > 0. {
                cols.push(b);
                values.push(c);
            }
        }
        if cols.len() > 2 {
            cuts.push(row(cols, values, rhs));
        }
    }
    cuts
}

fn row(indices: Vec<usize>, coefficients: Vec<f64>, rhs: f64) -> Cut {
    Cut {
        indices,
        coefficients,
        rhs,
        sense: CutSense::Le,
        cut_type: CutType::MIR,
        age: 0,
        efficacy: 0.,
    }
}

/// Disaggregate mixed rows into two-term implied bounds. For a binary b
/// and signed target z, let U(t) be an upper bound on z at b=t. Then
/// z + (U(0)-U(1)) b <= U(0). Only global row sides and boxes enter
/// this derivation, even if the separating point came from a subtree.
pub(super) fn separate(p: &LpProblem, a: &CsrMatrix, x: &[f64], end: Instant) -> Vec<Cut> {
    let mut cuts = Vec::new();
    let mut work = 0usize;
    for i in 0..p.num_rows {
        if i % 128 == 0 && (Instant::now() >= end || xepa_core::execution::cancelled()) {
            break;
        }
        let (js, cs) = a.row_slice(i);
        if js.len() < 3
            || js.len() > 16384
            || js.windows(2).any(|v| v[0] >= v[1])
            || !js
                .iter()
                .any(|&j| p.integrality[j] == Integrality::Continuous)
        {
            continue;
        }
        for (&b, &bc) in js
            .iter()
            .zip(cs)
            .filter(|&(&b, _)| binary(p, b) && x[b] > 1e-6 && x[b] < 1. - 1e-6)
            .take(8)
        {
            work += js.len();
            if work > 2_000_000 || Instant::now() >= end {
                return cuts;
            }
            for (sign, rhs) in [(1., p.row_upper[i]), (-1., -p.row_lower[i])] {
                if !rhs.is_finite() {
                    continue;
                }
                let min_at = |j: usize, c: f64| {
                    if c > 0. {
                        p.col_lower[j]
                    } else {
                        p.col_upper[j]
                    }
                };
                // Subtract each minimum contribution once. To remove a
                // target later, add back that same exact product with FMA.
                let mut residual = rhs;
                for (&j, &c) in js.iter().zip(cs) {
                    if j != b {
                        residual = (-sign * c).mul_add(min_at(j, sign * c), residual).next_up();
                    }
                }
                if !residual.is_finite() {
                    continue;
                }
                for (&j, &c) in js.iter().zip(cs) {
                    if p.integrality[j] != Integrality::Continuous || c == 0. {
                        continue;
                    }
                    let d = sign * c;
                    let cap = if d > 0. {
                        p.col_upper[j]
                    } else {
                        -p.col_lower[j]
                    };
                    let rest = d.mul_add(min_at(j, d), residual).next_up();
                    let u0 = (rest / d.abs()).next_up().min(cap);
                    let u1 = ((rest - sign * bc).next_up() / d.abs()).next_up().min(cap);
                    if !u0.is_finite()
                        || !u1.is_finite()
                        || u0 == u1
                        || u0.abs().max(u1.abs()) >= 1e12
                        || (u0 != cap && u1 != cap)
                    {
                        continue;
                    }
                    let delta = (u0 - u1).next_down();
                    if d.signum() * x[j] + delta * x[b] > u0 + 1e-6 {
                        let mut cut = row(vec![j, b], vec![d.signum(), delta], u0);
                        cut.efficacy = cut.normalized_efficacy(x);
                        cuts.push(cut);
                        if cuts.len() >= 4096 {
                            return cuts;
                        }
                    }
                }
            }
        }
    }
    cuts
}

/// Work exclusively in the global domain. The propagation box is scratch
/// for proving consequences. It never replaces the requested model bounds.
pub(super) fn tighten(p: &LpProblem, end: Instant, mixed: bool) -> Option<LpProblem> {
    if Instant::now() >= end || p.integrality.iter().all(|&k| k != Integrality::Continuous) {
        return None;
    }
    let a = p.a_matrix.to_csr();
    let mut bounds = (p.col_lower.clone(), p.col_upper.clone());
    use super::root_propagation::{Propagation, propagate};
    if !propagate(
        p,
        &a,
        &vec![1; p.num_cols],
        &mut bounds,
        Propagation::Root,
        Some(end),
    ) || Instant::now() >= end
    {
        return None;
    }
    let mut cuts = if mixed {
        derive(p, &a, &bounds, end)
    } else {
        Vec::new()
    };
    cuts.extend(super::root_propagation::gated_cliques(p, &a, &bounds, end));
    (!cuts.is_empty()).then(|| super::relaxation::augment_problem_with_cuts(p, &cuts))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;
    use xepa_core::{CscMatrix, ObjSense};

    #[test]
    fn long_row_chords_preserve_signed_endpoints_and_enter_the_pool() {
        for sign in [-1., 1.] {
            for flip in [false, true] {
                // z + w <= 4 b, 0<=z,w<=1. z is represented by sign*x.
                let d = if flip { -1. } else { 1. };
                let p = LpProblem {
                    name: String::new(),
                    num_rows: 1,
                    num_cols: 3,
                    a_matrix: CscMatrix::from_coo(
                        &[0, 0, 0],
                        &[0, 1, 2],
                        &[-4. * d, sign * d, d],
                        1,
                        3,
                    ),
                    row_lower: vec![if flip { 0. } else { f64::NEG_INFINITY }],
                    row_upper: vec![if flip { f64::INFINITY } else { 0. }],
                    col_lower: vec![0., if sign > 0. { 0. } else { -1. }, 0.],
                    col_upper: vec![1., if sign > 0. { 1. } else { 0. }, 1.],
                    cost: vec![0.; 3],
                    offset: 0.,
                    sense: ObjSense::Minimize,
                    row_names: vec![],
                    col_names: vec![],
                    integrality: vec![
                        Integrality::Binary,
                        Integrality::Continuous,
                        Integrality::Continuous,
                    ],
                };
                let x = [0.5, sign, 1.];
                let cuts = separate(
                    &p,
                    &p.a_matrix.to_csr(),
                    &x,
                    Instant::now() + Duration::from_secs(1),
                );
                assert_eq!(cuts.len(), 2);
                let mut pool = crate::cuts::CutPool::new(8);
                for c in cuts {
                    assert!(c.violation(&x) > 0.49);
                    for b in [0., 1.] {
                        for z in [0., b] {
                            for w in [0., b] {
                                assert!(c.is_satisfied_by(&[b, z * sign, w]));
                            }
                        }
                    }
                    assert!(pool.add(c, 3));
                }
            }
        }
    }

    #[test]
    fn signed_clique_lifts_preserve_every_conditional_interval_vertex() {
        // a,b and c,d are separate cliques. The first pair tightens a
        // lower side, the second an upper side. Conditional intervals
        // may overlap, touch at a point or be strictly disjoint.
        for seed in 0..256 {
            let mut rows = Vec::new();
            let mut cols = Vec::new();
            let mut vals = Vec::new();
            let mut lower = Vec::new();
            let mut upper = Vec::new();
            let mut add = |terms: &[(usize, f64)], rhs: f64| {
                let i = lower.len();
                let sign = if (seed >> i) & 1 == 1 { -1. } else { 1. };
                for &(j, v) in terms {
                    rows.push(i);
                    cols.push(j);
                    vals.push(sign * v);
                }
                lower.push(if sign < 0. { -rhs } else { f64::NEG_INFINITY });
                upper.push(if sign > 0. { rhs } else { f64::INFINITY });
            };
            add(&[(0, 1.), (1, 1.)], 1.);
            add(&[(2, 1.), (3, 1.)], 1.);
            let endpoints = [3., 5., 4., 6. - (seed % 4) as f64];
            for (b, &endpoint) in endpoints.iter().enumerate() {
                let s = if b < 2 { -1. } else { 1. };
                add(&[(4, s), (b, 12.), (b ^ 1, -2.)], 12. + s * endpoint);
            }
            let p = LpProblem {
                name: String::new(),
                num_rows: 6,
                num_cols: 5,
                a_matrix: CscMatrix::from_coo(&rows, &cols, &vals, 6, 5),
                row_lower: lower,
                row_upper: upper,
                col_lower: vec![0.; 5],
                col_upper: vec![1., 1., 1., 1., 8.],
                cost: vec![0.; 5],
                offset: 0.,
                sense: ObjSense::Minimize,
                row_names: vec![],
                col_names: vec![],
                integrality: vec![
                    Integrality::Integer,
                    Integrality::Integer,
                    Integrality::Integer,
                    Integrality::Integer,
                    Integrality::Continuous,
                ],
            };
            let cuts = derive(
                &p,
                &p.a_matrix.to_csr(),
                &(p.col_lower.clone(), p.col_upper.clone()),
                Instant::now() + Duration::from_secs(1),
            );
            assert!(cuts.iter().any(|c| c.cut_type == CutType::Clique));
            assert!(
                cuts.iter()
                    .any(|c| c.indices.len() == 3 && c.indices[0] == 4)
            );
            for l in [None, Some(0), Some(1)] {
                for u in [None, Some(2), Some(3)] {
                    let lo = l.map_or(0., |j| endpoints[j]);
                    let hi = u.map_or(8., |j| endpoints[j]);
                    if lo > hi {
                        continue;
                    }
                    let mut x = [0.; 5];
                    for j in [l, u].into_iter().flatten() {
                        x[j] = 1.;
                    }
                    for z in [lo, hi] {
                        x[4] = z;
                        assert!(cuts.iter().all(|c| c.is_satisfied_by(&x)), "{seed}: {x:?}");
                    }
                }
            }
        }
    }
}
