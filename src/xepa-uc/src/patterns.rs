//! Convexify small blocks of binary-only constraints in the guide.
//! All coupling rows remain in the model. A path is a complete feasible
//! assignment for one connected block, stored in the low bits of a mask.
use super::{CsrMatrix, Instant, LpProblem, Schedule};

#[derive(Clone)]
struct Block {
    cols: Vec<usize>,
    paths: Vec<u32>,
    // Ranking hint only. Never used to discard a path or derive a bound.
    min_output: f64,
}
#[derive(Clone)]
pub(super) struct Patterns {
    blocks: Vec<Block>,
    rows: Vec<usize>,
    // At least one listed block must choose a path missing a state
    // in its mask. Empty denotes an unrestricted product.
    union: Vec<(usize, u32)>,
}

// Every retained row has small, exactly representable integer coefficients.
// Test each such row as soon as its last column has been assigned.
struct Check {
    terms: Vec<(usize, f64)>,
    lower: f64,
    upper: f64,
}
fn enumerate(
    checks: &[Vec<Check>],
    depth: usize,
    bits: u32,
    paths: &mut Vec<u32>,
    budget: &mut usize,
) -> Option<()> {
    *budget = budget.checked_sub(1)?;
    if depth == checks.len() {
        if paths.len() >= 256 {
            return None;
        }
        paths.push(bits);
        return Some(());
    }
    for next in [bits, bits | (1 << depth)] {
        if checks[depth].iter().all(|row| {
            let value = row
                .terms
                .iter()
                .filter(|(j, _)| next & (1 << j) != 0)
                .map(|(_, v)| *v)
                .sum::<f64>();
            value >= row.lower && value <= row.upper
        }) {
            enumerate(checks, depth + 1, next, paths, budget)?;
        }
    }
    Some(())
}
impl Patterns {
    // Each split partitions the complete path set into a continuously
    // online subset and its exact complement. The incumbent only ranks
    // splits. Every side needs its own rigorous support calculation.
    fn candidates(
        &self,
        s: &Schedule,
        x: &[f64],
        incumbent: &[f64],
        widen: bool,
    ) -> Vec<(usize, u32)> {
        let mut splits = vec![];
        let mut reserves = vec![];
        for (idx, b) in self.blocks.iter().enumerate() {
            let mut mask = 0u32;
            let mut least = 1.0f64;
            for (k, &j) in b.cols.iter().enumerate() {
                if s.states[j] {
                    if incumbent[j] < 0.5 {
                        least = 0.;
                        break;
                    }
                    mask |= 1 << k;
                    least = least.min(x[j]);
                }
            }
            if (0.9..1.).contains(&least)
                && b.paths.iter().any(|bits| bits & mask == mask)
                && b.paths.iter().any(|bits| bits & mask != mask)
            {
                if least < 0.9999 {
                    splits.push((idx, mask));
                } else if widen && b.min_output > 0. {
                    // Estimate output variance if this near-integral unit
                    // replaces a fractional unit after the first split.
                    let weight = least * (1. - least) * b.min_output * b.min_output;
                    reserves.push((weight, idx, mask));
                }
            }
        }
        // Only extend an existing split. Look ahead by at most two
        // substitutes per unit without exceeding the original group limit.
        if !splits.is_empty() && splits.len() < 10 {
            let extra = (2 * splits.len()).min(10 - splits.len());
            reserves.sort_by(|x, y| y.0.total_cmp(&x.0));
            splits.extend(
                reserves
                    .into_iter()
                    .take(extra)
                    .map(|(_, idx, mask)| (idx, mask)),
            );
        }
        splits
    }

    pub(super) fn refine(
        mut self,
        s: &Schedule,
        mut x: Vec<f64>,
        incumbent: &[f64],
        goal: f64,
        mut solve: impl FnMut(&Self) -> Option<(Vec<f64>, usize, Option<f64>)>,
    ) -> Option<f64> {
        let mut bound = f64::INFINITY;
        let mut calls = 0;
        loop {
            let list = self.candidates(s, &x, incumbent, calls == 0);
            if list.is_empty() || calls + 2 > 10 || list.len() > 10 {
                return None;
            }
            // Test the union of all alternatives with a single guide.
            // Its complement must satisfy every always-on choice.
            let mut alternative = self.clone();
            if list.len() == 1 {
                let (idx, mask) = list[0];
                alternative.blocks[idx]
                    .paths
                    .retain(|bits| bits & mask != mask);
            } else {
                alternative.union = list.clone();
            }
            let trial = solve(&alternative).and_then(|v| v.2);
            calls += 1;
            if !trial.is_some_and(|v| v.is_finite() && v >= goal) {
                // No restriction has been applied yet. Discard the whole
                // speculative bound and retry just the fractional blocks.
                if calls == 1 && list.len() > self.candidates(s, &x, incumbent, false).len() {
                    continue;
                }
                return None;
            }
            let lower = trial?;
            for (idx, mask) in list {
                self.blocks[idx].paths.retain(|bits| bits & mask == mask);
            }
            bound = bound.min(lower);
            let (next, _, lower) = solve(&self)?;
            calls += 1;
            let lower = lower.filter(|v| v.is_finite())?;
            if lower >= goal {
                return Some(bound.min(lower));
            }
            x = next;
        }
    }

    pub(super) fn build(
        p: &LpProblem,
        a: &CsrMatrix,
        schedule: &Schedule,
        deadline: Instant,
    ) -> Option<Self> {
        let mut pending = vec![false; p.num_rows];
        for &i in &schedule.discrete_rows {
            pending[i] = true;
        }
        let mut seen = vec![false; p.num_cols];
        let mut budget = 2_000_000;
        let mut blocks = Vec::new();
        let mut size = 0;
        for &first in &schedule.discrete_rows {
            if !pending[first] {
                continue;
            }
            if Instant::now() >= deadline {
                return None;
            }
            let mut rows = vec![first];
            pending[first] = false;
            let mut cols = Vec::new();
            let mut at = 0;
            while at < rows.len() {
                let (js, vs) = a.row_slice(rows[at]);
                if js.len() > 24 || vs.iter().any(|v| v.abs() > 1e6 || v.fract() != 0.) {
                    return None;
                }
                for &j in js {
                    if std::mem::replace(&mut seen[j], true) {
                        continue;
                    }
                    if cols.len() >= 20
                        || p.col_lower[j] != 0.
                        || p.col_upper[j] != 1.
                        || !super::int(p, j)
                    {
                        return None;
                    }
                    cols.push(j);
                    for &i in p.a_matrix.col_slice(j).0 {
                        if std::mem::take(&mut pending[i]) {
                            rows.push(i);
                        }
                    }
                }
                at += 1;
            }
            cols.sort_unstable();
            let mut checks: Vec<Vec<Check>> = (0..cols.len()).map(|_| Vec::new()).collect();
            for i in rows {
                if [p.row_lower[i], p.row_upper[i]]
                    .iter()
                    .any(|v| v.is_nan() || (v.is_finite() && v.fract() != 0.))
                {
                    return None;
                }

                let (js, vs) = a.row_slice(i);
                let terms: Vec<_> = js
                    .iter()
                    .zip(vs)
                    .map(|(&j, &v)| (cols.binary_search(&j).unwrap(), v))
                    .collect();
                let last = terms.iter().map(|t| t.0).max()?;
                checks[last].push(Check {
                    terms,
                    lower: p.row_lower[i],
                    upper: p.row_upper[i],
                });
            }
            let mut paths = Vec::new();
            enumerate(&checks, 0, 0, &mut paths, &mut budget)?;
            size += paths.len() * (cols.len() + 1);
            if paths.is_empty() || size > 250_000 {
                return None;
            }
            // A lower-output row is -p + L*u - shortage <= 0. Use
            // the largest such L across periods as the unit's scale.
            let mut min_output = 0.0f64;
            for &j in cols.iter().filter(|&&j| schedule.states[j]) {
                for &i in p.a_matrix.col_slice(j).0 {
                    if let ([g, u, slack], [-1., l, -1.]) = a.row_slice(i)
                        && *u == j
                        && *l > 0.
                        && l.is_finite()
                        && p.row_upper[i] == 0.
                        && !super::int(p, *g)
                        && !super::int(p, *slack)
                    {
                        min_output = min_output.max(*l);
                    }
                }
            }
            blocks.push(Block {
                cols,
                paths,
                min_output,
            });
        }
        (!blocks.is_empty()).then(|| Self {
            blocks,
            union: vec![],
            rows: schedule.discrete_rows.clone(),
        })
    }
    // Append a simplex of path weights and link the old binary coordinates
    // to their convex combination. Only the relaxation sees these columns.
    pub(super) fn extend(&self, p: &mut LpProblem) {
        let mut a = p.a_matrix.to_csr();
        for &i in &self.rows {
            p.row_lower[i] = f64::NEG_INFINITY;
            p.row_upper[i] = f64::INFINITY;
        }
        // Integer members of the union all contribute at least one
        // unit of weight to these paths.
        let mut any = vec![];
        for (idx, b) in self.blocks.iter().enumerate() {
            if let Some(&(_, mask)) = self.union.iter().find(|v| v.0 == idx) {
                for (k, &bits) in b.paths.iter().enumerate() {
                    if bits & mask != mask {
                        any.push(a.ncols + k);
                    }
                }
            }
            let start = a.ncols;
            a.ncols += b.paths.len();
            for k in 0..=b.cols.len() {
                let simplex = k == b.cols.len();
                if !simplex {
                    a.col_indices.push(b.cols[k]);
                    a.values.push(-1.);
                }
                for (h, &bits) in b.paths.iter().enumerate() {
                    if simplex || bits & (1 << k) != 0 {
                        a.col_indices.push(start + h);
                        a.values.push(1.);
                    }
                }
                a.row_ptrs.push(a.values.len());
                a.nrows += 1;
                let rhs = if simplex { 1. } else { 0. };
                p.row_lower.push(rhs);
                p.row_upper.push(rhs);
            }
        }
        if !any.is_empty() {
            for j in any {
                a.col_indices.push(j);
                a.values.push(1.);
            }
            a.row_ptrs.push(a.values.len());
            a.nrows += 1;
            p.row_lower.push(1.);
            p.row_upper.push(f64::INFINITY);
        }
        p.num_rows = a.nrows;
        p.num_cols = a.ncols;
        p.col_lower.resize(a.ncols, 0.);
        p.col_upper.resize(a.ncols, 1.);
        p.cost.resize(a.ncols, 0.);
        p.integrality
            .resize(a.ncols, super::Integrality::Continuous);
        p.col_names.clear();
        p.row_names.clear();
        p.a_matrix = a.to_csc();
    }

    // Minimize the Lagrangian over exact binary paths instead of the box.
    // Remove each covered column's contribution from the box calculation
    // and add its block minimum once. Relaxation-only rows have no prices.
    pub(super) fn bound(
        &self,
        p: &LpProblem,
        prices: &[f64],
        lo: &mut [f64],
        hi: &mut [f64],
    ) -> Option<f64> {
        // For a union the product of independent minima can be too
        // cheap. Add the smallest extra cost to force any one block
        // onto an alternative path. Use the same downward-rounded
        // path scores for both terms so the replaced minimum cancels.
        let mut offset = 0.;
        let mut surcharge = f64::INFINITY;
        // Compute independent generator minima in parallel. Commit in
        // original block order so downward rounding is reproducible.
        let evaluate = |(idx, b): (usize, &Block)| {
            let mask = self.union.iter().find(|v| v.0 == idx).map_or(0, |v| v.1);
            let mut off = f64::INFINITY;
            let mut cost = Vec::with_capacity(b.cols.len());
            for &j in &b.cols {
                let mut v = p.cost[j];
                let (rows, vals) = p.a_matrix.col_slice(j);
                for (&i, &a) in rows.iter().zip(vals) {
                    if prices[i] != 0. {
                        v = (-a).mul_add(prices[i], v).next_down();
                    }
                }
                if !v.is_finite() {
                    return None;
                }
                cost.push(v);
            }
            let mut best = f64::INFINITY;
            for &bits in &b.paths {
                let mut v = 0f64;
                for (k, &c) in cost.iter().enumerate() {
                    if bits & (1 << k) != 0 {
                        v = (v + c).next_down();
                    }
                }
                if !v.is_finite() {
                    return None;
                }
                if bits & mask != mask {
                    off = off.min(v);
                }
                best = best.min(v);
            }
            Some((best, off))
        };
        let scores: Vec<_> = if self.blocks.len() >= 32 && rayon::current_num_threads() > 1 {
            use rayon::prelude::*;
            self.blocks.par_iter().enumerate().map(evaluate).collect()
        } else {
            self.blocks.iter().enumerate().map(evaluate).collect()
        };
        for (b, score) in self.blocks.iter().zip(scores) {
            let (best, off) = score?;
            for &j in &b.cols {
                lo[j] = 0.;
                hi[j] = 0.;
            }
            surcharge = surcharge.min((off - best).next_down());
            offset = (offset + best).next_down();
        }
        let base = xepa_mip::relaxation::enclosed_bound(p, prices, lo, hi)?;
        if !self.union.is_empty() {
            if !surcharge.is_finite() {
                return None;
            }
            offset = (offset + surcharge).next_down();
        }
        let value = (base + offset).next_down();
        value.is_finite().then_some(value)
    }

    pub(super) fn project(&self, x: &mut [f64]) {
        let closest = |b: &Block| {
            let score = |bits: u32| {
                b.cols
                    .iter()
                    .enumerate()
                    .map(|(k, &j)| {
                        if bits & (1 << k) != 0 {
                            1. - x[j]
                        } else {
                            x[j]
                        }
                    })
                    .sum::<f64>()
            };
            *b.paths
                .iter()
                .min_by(|&&a, &&b| score(a).total_cmp(&score(b)))
                .unwrap()
        };
        let choices: Vec<_> = if self.blocks.len() >= 32 && rayon::current_num_threads() > 1 {
            use rayon::prelude::*;
            self.blocks.par_iter().map(closest).collect()
        } else {
            self.blocks.iter().map(closest).collect()
        };
        for (b, best) in self.blocks.iter().zip(choices) {
            for (k, &j) in b.cols.iter().enumerate() {
                x[j] = ((best >> k) & 1) as f64;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn build(p: &LpProblem) -> Option<Patterns> {
        let a = p.a_matrix.to_csr();
        let s = Schedule::recognize(p, &a)?;
        Patterns::build(p, &a, &s, Instant::now() + Duration::from_secs(1))
    }

    #[test]
    fn wider_split_ranks_substitutes_and_retries_the_unrestricted_product() {
        let blocks = [1., 0.1, 3., 2.]
            .into_iter()
            .enumerate()
            .map(|(j, min_output)| Block {
                cols: vec![j],
                paths: vec![0, 1],
                min_output,
            })
            .collect();
        let patterns = Patterns {
            blocks,
            rows: vec![],
            union: vec![],
        };
        let s = Schedule {
            events: vec![],
            states: vec![true; 4],
            terminal: vec![],
            discrete_rows: vec![],
        };
        let x = vec![0.96, 0.99999, 0.999999, 0.999999];
        let incumbent = [1.; 4];
        assert_eq!(
            patterns.candidates(&s, &x, &incumbent, true),
            vec![(0, 1), (2, 1), (3, 1)]
        );
        assert!(
            patterns
                .candidates(&s, &[0.99999; 4], &incumbent, true)
                .is_empty()
        );
        for miss in [None, Some(-1.), Some(f64::NAN)] {
            let mut calls = 0;
            let result = patterns
                .clone()
                .refine(&s, x.clone(), &incumbent, 0., |branch| {
                    calls += 1;
                    if calls == 1 {
                        assert_eq!(branch.union.len(), 3);
                        return Some((vec![], 0, miss));
                    }
                    assert!(branch.union.is_empty());
                    assert_eq!(branch.blocks[0].paths, vec![if calls == 2 { 0 } else { 1 }]);
                    assert!(branch.blocks[1..].iter().all(|b| b.paths == [0, 1]));
                    Some((vec![], 0, Some(calls as f64)))
                });
            assert_eq!(calls, 3);
            assert_eq!(result, Some(2.));
        }
    }

    #[test]
    fn union_of_shutdowns_matches_binary_enumeration() {
        use xepa_core::CscMatrix;
        let mut p = crate::tests::periods(0.);
        p.num_cols = 4;
        p.num_rows = 3;
        p.col_lower = vec![0.; 4];
        p.col_upper = vec![1.; 4];
        p.integrality.truncate(4);
        p.cost = vec![-3., 2., -2., 0.5];
        p.offset = 1.;
        p.row_lower = vec![1., 1., f64::NEG_INFINITY];
        p.row_upper = vec![1., 1., 1.5];
        p.a_matrix = CscMatrix::from_coo(&[0, 0, 1, 1, 2, 2], &[0, 1, 2, 3, 0, 2], &[1.; 6], 3, 4);
        let s = Schedule {
            events: vec![],
            states: vec![true, false, true, false],
            terminal: vec![],
            discrete_rows: vec![0, 1],
        };
        let patterns = Patterns::build(
            &p,
            &p.a_matrix.to_csr(),
            &s,
            Instant::now() + Duration::from_secs(2),
        )
        .unwrap();
        let mut calls = 0;
        let proof = patterns.refine(
            &s,
            vec![0.95, 0.05, 0.96, 0.04],
            &[1., 0., 1., 0.],
            -10.,
            |branch| {
                calls += 1;
                let mut q = p.clone();
                branch.extend(&mut q);
                let a = q.a_matrix.to_csr();
                if calls == 1 {
                    assert_eq!(branch.union.len(), 2);
                    let (js, vs) = a.row_slice(q.num_rows - 1);
                    assert_eq!(js.len(), 2);
                    assert_eq!(vs, &[1., 1.]);
                    assert_eq!(q.row_lower[q.num_rows - 1], 1.);
                }
                let mut best = 0.;
                for price in [0., -0.1, -3.] {
                    let bound = branch
                        .bound(&p, &[0., 0., price], &mut [0.; 4], &mut [1.; 4])
                        .unwrap();
                    let mut exact = f64::INFINITY;
                    for x in [0., 1.] {
                        for y in [0., 1.] {
                            if (x * y == 0.) == (calls == 1) {
                                exact = exact.min(
                                    1. - 3. * x + 2. * (1. - x) - 2. * y
                                        + 0.5 * (1. - y)
                                        + price * (1.5 - x - y),
                                );
                            }
                        }
                    }
                    assert!(bound <= exact && exact - bound < 1e-10);
                    if price == 0. {
                        best = bound;
                    }
                }
                Some((vec![1.; 4], 1, Some(best)))
            },
        );
        assert_eq!(calls, 2);
        assert!((proof.unwrap() + 4.).abs() < 1e-10);
    }

    #[test]
    fn paths_and_dual_support_match_exhaustive_search() {
        for initial in [0., 1.] {
            let mut p = crate::tests::periods(initial);
            p.cost = vec![-2., 4., -1., 1., 3., -1.];
            p.offset = 5.;
            let patterns = build(&p).unwrap();
            let mut exact = vec![];
            let mut optimum = f64::INFINITY;
            let a = p.a_matrix.to_csr();
            for bits in 0..64u32 {
                let x: Vec<_> = (0..6).map(|k| ((bits >> k) & 1) as f64).collect();
                if (0..4).all(|i| {
                    let (j, v) = a.row_slice(i);
                    let y = j.iter().zip(v).map(|(&k, &w)| x[k] * w).sum::<f64>();
                    p.row_lower[i] <= y && y <= p.row_upper[i]
                }) {
                    optimum = optimum
                        .min(p.offset + x.iter().zip(&p.cost).map(|(u, v)| u * v).sum::<f64>());
                    exact.push(bits);
                }
            }
            assert_eq!(patterns.blocks.len(), 1);
            let mut paths = patterns.blocks[0].paths.clone();
            paths.sort_unstable();
            assert_eq!(paths, exact);
            let mut q = p.clone();
            patterns.extend(&mut q);
            assert_eq!(q.num_cols, 6 + exact.len());
            let a = q.a_matrix.to_csr();
            for (h, &bits) in patterns.blocks[0].paths.iter().enumerate() {
                let mut x = vec![0.; q.num_cols];
                for k in 0..6 {
                    x[k] = ((bits >> k) & 1) as f64;
                }
                x[6 + h] = 1.;
                for i in 4..q.num_rows {
                    let (j, v) = a.row_slice(i);
                    assert_eq!(
                        j.iter().zip(v).map(|(&k, &w)| x[k] * w).sum::<f64>(),
                        q.row_lower[i]
                    );
                }
                let mut z = x.clone();
                patterns.project(&mut z);
                assert_eq!(x, z);
            }
            for prices in [[0.; 4], [0.1, 1., -0.3, -2.], [-1., 0., 0., 1.]] {
                let bound = patterns
                    .bound(
                        &p,
                        &prices,
                        &mut p.col_lower.clone(),
                        &mut p.col_upper.clone(),
                    )
                    .unwrap();
                assert!(bound <= optimum);
                if prices == [0.; 4] {
                    assert!((bound - optimum).abs() < 1e-10);
                }
            }
        }
    }

    #[test]
    fn refinement_needs_a_certificate_on_every_side() {
        let p = crate::tests::periods(0.);
        let a = p.a_matrix.to_csr();
        let s = Schedule::recognize(&p, &a).unwrap();
        let patterns = build(&p).unwrap();
        let root = vec![0.96; 6];
        let incumbent = vec![1.; 6];
        let mut seen = vec![];
        let mut side = 0;
        let proof = patterns
            .clone()
            .refine(&s, root.clone(), &incumbent, 0., |part| {
                seen.extend(part.blocks[0].paths.iter().copied());
                side += 1;
                Some((vec![1.; 6], 1, Some(if side == 1 { 2. } else { 3. })))
            });
        assert_eq!(side, 2);
        assert_eq!(proof, Some(2.));
        seen.sort_unstable();
        let mut paths = patterns.blocks[0].paths.clone();
        paths.sort_unstable();
        assert_eq!(seen, paths);
        for missing in 0..2 {
            let mut i = 0;
            let proof = patterns
                .clone()
                .refine(&s, root.clone(), &incumbent, 0., |_| {
                    let b = (i != missing).then_some(1.);
                    i += 1;
                    Some((vec![1.; 6], 1, b))
                });
            assert_eq!(proof, None);
        }
    }

    #[test]
    fn partial_enumerations_never_form_a_bound() {
        let mut p = crate::tests::periods(1.);
        p.row_upper[2] = 1.99999999;
        assert!(build(&p).is_none());
        let checks: Vec<Vec<Check>> = (0..9).map(|_| vec![]).collect();
        assert!(enumerate(&checks, 0, 0, &mut vec![], &mut 1_000_000).is_none());
        assert!(enumerate(&checks, 0, 0, &mut vec![], &mut 5).is_none());
    }
}
