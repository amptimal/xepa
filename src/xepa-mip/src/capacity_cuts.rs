//! Project shared capacity inequalities across several balance systems.
//!
//! A load has an assigned row sum(w_j f_j) <= sum(c_k y_k) with nonnegative
//! loads and nonnegative integer capacities. Add a signed subset of balance
//! equations in each connected system. Discard negative load coefficients,
//! then pay for every positive term from its assigned row. We check this
//! coefficient by coefficient, so the graph search is only a proposal.
use super::{Cut, Integrality, LpProblem, cuts};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::time::Instant;
use xepa_core::{CsrMatrix, execution};

type Terms = Vec<(usize, i64)>;
struct Loads {
    row: Vec<Option<(usize, i64)>>,
    capacity: BTreeMap<usize, Terms>,
}

fn exact(v: f64) -> bool {
    v.abs() <= 1_000_000. && v.fract() == 0.
}

impl Loads {
    fn collect(p: &LpProblem, a: &CsrMatrix) -> Self {
        let mut row = vec![None; p.num_cols];
        let mut capacity = BTreeMap::new();
        for i in 0..p.num_rows {
            let sign = if p.row_upper[i] <= 0. {
                1.
            } else if p.row_lower[i] >= 0. {
                -1.
            } else {
                continue;
            };
            let (js, vs) = a.row_slice(i);
            if p.row_lower[i] == p.row_upper[i]
                || !(3..=512).contains(&js.len())
                || js
                    .iter()
                    .any(|&j| !p.col_lower[j].is_finite() || p.col_lower[j] < 0.)
                || !js.windows(2).all(|z| z[0] < z[1])
                || !vs.iter().all(|&v| exact(v) && v != 0.)
            {
                continue;
            }
            let terms: Terms = js
                .iter()
                .zip(vs)
                .filter_map(|(&j, &v)| (sign * v < 0.).then_some((j, (-sign * v) as i64)))
                .collect();
            if terms.is_empty()
                || terms.len() > 8
                || terms.len() + 2 > js.len()
                || terms
                    .iter()
                    .any(|&(j, _)| p.integrality[j] == Integrality::Continuous)
            {
                continue;
            }
            for (&j, &v) in js.iter().zip(vs) {
                if sign * v > 0. {
                    row[j] = Some((i, (v * sign) as i64));
                }
            }
            capacity.insert(i, terms);
        }
        Self { row, capacity }
    }
}

// Exact MIR for a nonnegative integer covering row. For divisor t and
// r = d mod t, replace c by r floor(c/t) + min(r,c mod t). The resulting
// sum is at least r ceil(d/t) by subadditivity of the truncated remainder.
fn rounded(terms: &[(usize, i64)], d: i64, t: i64) -> Option<(Terms, i64)> {
    let r = d % t;
    if r == 0 {
        return None;
    }
    let rhs = (d / t + 1).checked_mul(r)?;
    let mut gcd = rhs;
    let mut row = Vec::new();
    for &(j, c) in terms {
        let v = ((c / t) * r + (c % t).min(r)).min(rhs);
        let mut rem = v;
        while rem != 0 {
            (gcd, rem) = (rem, gcd % rem);
        }
        row.push((j, v));
    }
    if rhs / gcd > 1_000_000 {
        return None;
    }
    for (_, v) in &mut row {
        *v /= gcd;
    }
    Some((row, rhs / gcd))
}

fn root(parent: &mut [usize], mut j: usize) -> usize {
    while j != parent[j] {
        parent[j] = parent[parent[j]];
        j = parent[j];
    }
    j
}

struct System {
    groups: Vec<Vec<usize>>,
    adjacent: Vec<BTreeSet<usize>>,
    block: Vec<usize>,
    weight: Vec<i64>,
}

impl System {
    fn build(p: &LpProblem, a: &CsrMatrix, loads: &Loads) -> Option<Self> {
        // Connect equations sharing a load. Match equations across blocks by
        // their signed incidence on capacity rows. This matching affects only
        // which sums we try, never the subsequent proof of each inequality.
        let mut parent: Vec<_> = (0..p.num_cols).collect();
        let mut groups = BTreeMap::new();
        for i in 0..p.num_rows {
            let (js, vs) = a.row_slice(i);
            if p.row_lower[i] != p.row_upper[i]
                || !exact(p.row_lower[i])
                || js.is_empty()
                || js.len() > 128
                || !vs.iter().all(|v| v.abs() == 1.)
                || !js.iter().all(|&j| loads.row[j].is_some())
            {
                continue;
            }
            let mut signature = Vec::with_capacity(js.len());
            let first = root(&mut parent, js[0]);
            for (&j, &v) in js.iter().zip(vs) {
                let other = root(&mut parent, j);
                parent[other] = first;
                signature.push((loads.row[j]?.0, v as i64));
            }
            signature.sort_unstable();
            groups.entry(signature).or_insert_with(Vec::new).push(i);
        }
        let groups: Vec<_> = groups.into_values().filter(|g| g.len() >= 2).collect();
        if !(2..=256).contains(&groups.len()) {
            return None;
        }
        let mut adjacent = vec![BTreeSet::new(); groups.len()];
        let mut owner = vec![None; p.num_cols];
        let mut block = vec![0; p.num_rows];
        let mut weight = vec![i64::MAX; p.num_cols];
        for (k, g) in groups.iter().enumerate() {
            for &i in g {
                let (js, _) = a.row_slice(i);
                let b = root(&mut parent, js[0]);
                block[i] = b;
                for &j in js {
                    weight[b] = weight[b].min(loads.row[j]?.1);
                    if let Some(previous) = owner[j].replace(k) {
                        adjacent[k].insert(previous);
                        adjacent[previous].insert(k);
                    }
                }
            }
        }
        Some(Self {
            groups,
            adjacent,
            weight,
            block,
        })
    }

    fn project(
        &self,
        p: &LpProblem,
        a: &CsrMatrix,
        loads: &Loads,
        set: &[usize],
        sign: i64,
    ) -> Option<(Terms, i64)> {
        // Sum equations in a common direction within each block. A block
        // with nonpositive net demand contributes no rows. For the rest use
        // the smallest load multiplier to preserve cancellation exactly.
        let mut demand = BTreeMap::<usize, i64>::new();
        let rows = || set.iter().flat_map(|&k| self.groups[k].iter().copied());
        for i in rows() {
            let b = self.block[i];
            *demand.entry(b).or_default() += sign * p.row_lower[i] as i64;
        }
        // At most 50,000 balances, weights and RHS bounded by 10^6.
        let d: i64 = demand
            .iter()
            .map(|(&b, &rhs)| rhs.max(0) * self.weight[b])
            .sum();
        if d == 0 || d > 1_000_000_000 {
            return None;
        }
        let mut lhs = BTreeMap::<usize, i64>::new();
        for i in rows() {
            let b = self.block[i];
            if demand[&b] <= 0 {
                continue;
            }
            let (js, vs) = a.row_slice(i);
            for (&j, &v) in js.iter().zip(vs) {
                *lhs.entry(j).or_default() += sign * (v as i64) * self.weight[b];
            }
        }
        // Include a capacity row at most once. Its load coefficients must
        // dominate every positive term assigned to it, even when an input
        // equation occurs in a cycle or has repeated coordinates.
        let mut used = BTreeSet::new();
        for (j, coef) in lhs {
            if coef <= 0 {
                continue;
            }
            let (i, w) = loads.row[j]?;
            if coef > w {
                return None;
            }
            used.insert(i);
        }
        let mut capacity = BTreeMap::<usize, i64>::new();
        for i in used {
            for &(j, c) in &loads.capacity[&i] {
                *capacity.entry(j).or_default() += c;
            }
        }
        if capacity.is_empty() || capacity.len() > 64 {
            return None;
        }
        Some((capacity.into_iter().collect(), d))
    }
}

pub(super) fn derive(p: &LpProblem, a: &CsrMatrix, end: Instant) -> Option<Vec<Cut>> {
    if p.num_rows > 50000
        || p.num_cols > 50000
        || p.a_matrix.nnz() > 500000
        || execution::cancelled()
        || Instant::now() >= end
    {
        return None;
    }
    let loads = Loads::collect(p, a);
    if loads.capacity.len() < 2 {
        return None;
    }
    let system = System::build(p, a, &loads)?;
    let mut queue: VecDeque<_> = (0..system.groups.len()).map(|j| vec![j]).collect();
    let mut seen = BTreeSet::new();
    let mut projected = BTreeMap::new();
    while let Some(set) = queue.pop_front() {
        // Discard an interrupted search. Installing a timing-dependent prefix
        // makes branching behavior sensitive to unrelated system load.
        if Instant::now() >= end || execution::cancelled() {
            return None;
        }
        if seen.len() >= 4000 || projected.len() >= 8192 {
            break;
        }
        if !seen.insert(set.clone()) {
            continue;
        }
        for sign in [-1, 1] {
            let Some((terms, rhs)) = system.project(p, a, &loads, &set, sign) else {
                continue;
            };
            for t in terms.iter().map(|&(_, c)| c).collect::<BTreeSet<_>>() {
                if let Some((row, r)) = rounded(&terms, rhs, t) {
                    let best = projected.entry(row).or_insert(0);
                    *best = (*best).max(r);
                }
            }
        }
        if set.len() < 5 && queue.len() < 8000 {
            for &i in &set {
                for &j in &system.adjacent[i] {
                    if let Err(k) = set.binary_search(&j) {
                        let mut next = set.clone();
                        next.insert(k, j);
                        queue.push_back(next);
                    }
                }
            }
        }
    }
    if projected.is_empty() {
        return None;
    }
    let mut cuts: Vec<_> = projected
        .into_iter()
        .map(|(row, r)| {
            let (indices, coefficients) = row.into_iter().map(|(j, v)| (j, v as f64)).unzip();
            Cut {
                indices,
                coefficients,
                rhs: r as f64,
                sense: cuts::CutSense::Ge,
                efficacy: 0.,
                cut_type: cuts::CutType::MIR,
                age: 0,
            }
        })
        .collect();
    cuts.sort_by_key(|c| c.indices.len());
    cuts.truncate(512);
    // Install only sparse batches. A dense batch can nearly double the
    // matrix before probing and delay incumbent generation. Taking a
    // smaller prefix still perturbs the original relaxation and search.
    let added: usize = cuts.iter().map(|cut| cut.indices.len()).sum();
    (added <= p.a_matrix.nnz() * 3 / 4).then_some(cuts)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;
    use xepa_core::{CscMatrix, ObjSense};

    // Two independent circulations share capacity in both directions.
    // The cheapest fractional capacity is 5/3, but at least two units
    // are necessary. The return arcs may carry nonzero flow.
    fn model(sign: f64) -> LpProblem {
        let mut rows = vec![];
        let mut cols = vec![];
        let mut vals = vec![];
        for (i, terms) in [
            vec![(0, 1.), (2, -1.)],
            vec![(1, 1.), (3, -1.)],
            vec![(2, 1.), (0, -1.)],
            vec![(3, 1.), (1, -1.)],
            vec![(0, 2.), (1, 3.), (4, -3.)],
            vec![(2, 2.), (3, 3.), (5, -4.)],
        ]
        .into_iter()
        .enumerate()
        {
            for (j, v) in terms {
                rows.push(i);
                cols.push(j);
                vals.push(v * sign);
            }
        }
        let mut row_lower = vec![sign, sign, -sign, -sign, 0., 0.];
        let mut row_upper = row_lower.clone();
        if sign > 0. {
            row_lower[4..].fill(f64::NEG_INFINITY);
        } else {
            row_upper[4..].fill(f64::INFINITY);
        }
        let mut integrality = vec![Integrality::Continuous; 6];
        integrality[4..].fill(Integrality::Integer);
        LpProblem {
            name: "shared".into(),
            sense: ObjSense::Minimize,
            num_rows: 6,
            num_cols: 6,
            a_matrix: CscMatrix::from_coo(&rows, &cols, &vals, 6, 6),
            col_lower: vec![0.; 6],
            col_upper: vec![6.; 6],
            row_lower,
            row_upper,
            integrality,
            offset: 0.,
            cost: vec![0., 0., 0., 0., 1., 1.],
            row_names: vec![],
            col_names: vec![],
        }
    }
    fn derive_for(p: &LpProblem) -> Vec<Cut> {
        derive(
            p,
            &p.a_matrix.to_csr(),
            Instant::now() + Duration::from_secs(1),
        )
        .unwrap_or_default()
    }
    #[test]
    fn both_orientations_strengthen_without_excluding_any_integer_completion() {
        for sign in [1., -1.] {
            let mut p = model(sign);
            for domain in [Integrality::Continuous, Integrality::Integer] {
                p.integrality[..4].fill(domain);
                let cuts = derive_for(&p);
                assert!(
                    cuts.iter()
                        .any(|c| c.indices == [4] && c.coefficients == [1.] && c.rhs == 2.)
                );
                // Every pair of integer capacities with a completion admits
                // zero return flow. Cuts contain capacity variables only.
                for first in 2..=6 {
                    for second in 0..=6 {
                        for cut in &cuts {
                            let activity: f64 = cut
                                .indices
                                .iter()
                                .zip(&cut.coefficients)
                                .map(|(&j, &c)| c * [first, second][j - 4] as f64)
                                .sum();
                            assert!(activity >= cut.rhs);
                        }
                    }
                }
            }
        }
    }
    #[test]
    fn require_exact_nonnegative_loads_and_integer_capacity() {
        let mut p = model(1.);
        p.col_lower[0] = -1.;
        assert!(derive_for(&p).is_empty());
        let mut p = model(-1.);
        p.integrality[4] = Integrality::Continuous;
        assert!(derive_for(&p).is_empty());
        let mut p = model(1.);
        let k = p.a_matrix.col_ptrs[4];
        p.a_matrix.values[k] = (-3f64).next_down();
        assert!(derive_for(&p).is_empty());
        let p = model(1.);
        assert!(derive(&p, &p.a_matrix.to_csr(), Instant::now()).is_none());
    }
    #[test]
    fn mir_rounding_including_saturation_preserves_integer_covers() {
        for a in 1..=15 {
            for b in 1..=15 {
                for d in 1..=42 {
                    for divisor in [a, b, 7] {
                        let Some((row, rhs)) = rounded(&[(0, a), (1, b)], d, divisor) else {
                            continue;
                        };
                        for x in 0..=(d + a - 1) / a {
                            // Minimal second coordinate for x, including x
                            // alone covering d. All larger values are weaker.
                            let y = ((d - a * x).max(0) + b - 1) / b;
                            assert!(x * row[0].1 + y * row[1].1 >= rhs);
                        }
                    }
                }
            }
        }
    }
}
