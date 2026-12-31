//! Directed interval propagation and paired binary probes on the root model.
//! Branches share scratch space but never share uncommitted bound changes.
use super::{Cut, cuts, structure::ReductionStats};
use std::{collections::VecDeque, time::Instant};
use xepa_core::{CsrMatrix, LpProblem, lp::Integrality};

pub(super) type Bounds = (Vec<f64>, Vec<f64>);

fn snap(v: f64, step: i64, lower: bool) -> f64 {
    if !v.is_finite() || v.abs() > 1e12 {
        return v;
    }
    if step == 1 {
        return if lower { v.ceil() } else { v.floor() };
    }
    let s = step as f64;
    if lower {
        (v / s).next_down().ceil() * s
    } else {
        (v / s).next_up().floor() * s
    }
}

#[derive(Clone, Copy)]
pub(super) enum Propagation {
    Root,
    Probe(usize),
}

/// Queue changed rows only. Partial propagation on budget exhaustion is safe.
pub(super) fn propagate(
    p: &LpProblem,
    a: &CsrMatrix,
    steps: &[i64],
    bounds: &mut Bounds,
    seed: Propagation,
    deadline: Option<Instant>,
) -> bool {
    Queue::new(p.num_rows).run(p, a, steps, bounds, seed, deadline)
}

/// A single row queue serves both sides of every probe. A conflict or
/// work limit may leave pending rows. Clear only the flags still enqueued.
struct Queue {
    rows: VecDeque<usize>,
    queued: Vec<bool>,
    terms: Vec<f64>,
    changed: Vec<usize>,
}

impl Queue {
    fn new(m: usize) -> Self {
        Self {
            rows: VecDeque::new(),
            queued: vec![false; m],
            terms: Vec::new(),
            changed: Vec::new(),
        }
    }

    fn run(
        &mut self,
        p: &LpProblem,
        a: &CsrMatrix,
        steps: &[i64],
        bounds: &mut Bounds,
        seed: Propagation,
        deadline: Option<Instant>,
    ) -> bool {
        let (lo, hi) = bounds;
        let Self {
            rows: q,
            queued,
            terms,
            changed: touched,
        } = self;
        for i in q.drain(..) {
            queued[i] = false;
        }
        let changed = match seed {
            Propagation::Root => None,
            Propagation::Probe(j) => Some(j),
        };
        if let Some(j) = changed {
            for &i in p.a_matrix.col_slice(j).0 {
                q.push_back(i);
                queued[i] = true
            }
        } else {
            for j in 0..p.num_cols {
                if p.integrality[j] != Integrality::Continuous {
                    lo[j] = snap(lo[j], steps[j], true);
                    hi[j] = snap(hi[j], steps[j], false)
                }
                if lo[j] > hi[j] {
                    return false;
                }
            }
            q.extend(0..p.num_rows);
            queued.fill(true)
        }

        let mut work = 0;
        let budget = if matches!(seed, Propagation::Probe(_)) {
            20000
        } else {
            12 * p.a_matrix.values.len() + p.num_rows
        };
        while let Some(i) = q.pop_front() {
            queued[i] = false;
            let (js, vs) = a.row_slice(i);
            work += js.len() + 1;
            if work > budget || deadline.is_some_and(|d| Instant::now() >= d) {
                break;
            }
            for (sign, rhs) in [(1., p.row_upper[i]), (-1., -p.row_lower[i])] {
                if !rhs.is_finite() {
                    continue;
                }
                // With all extrema exactly zero, a homogeneous tight
                // inequality fixes each nonzero term at its own extremum.
                // Comparing bounds directly avoids both subnormal rounding
                // artifacts and accidental zeros from underflow.
                let mut zero = rhs == 0.;
                let mut sum = 0.;
                let mut inf = 0;
                terms.clear();
                for (&j, &v) in js.iter().zip(vs) {
                    let c = sign * v;
                    if c == 0. {
                        terms.push(0.);
                        continue;
                    }
                    let x = if c > 0. { lo[j] } else { hi[j] };
                    zero &= x == 0.;
                    let z = (c * x).next_down();
                    terms.push(z);
                    if z.is_finite() {
                        sum = (sum + z).next_down()
                    } else {
                        inf += 1
                    }
                }
                if !sum.is_finite() || inf > 1 {
                    continue;
                }
                if inf == 0 && sum > rhs.next_up() {
                    return false;
                }
                for ((&j, &v), &z) in js.iter().zip(vs).zip(terms.iter()) {
                    let c = sign * v;
                    if c == 0. || (inf == 1 && z.is_finite()) {
                        continue;
                    }
                    let rest = if inf == 1 { sum } else { (sum - z).next_down() };
                    let t = (rhs - rest).next_up() / c;
                    let mut bound = if c > 0. { t.next_up() } else { t.next_down() };
                    if !bound.is_finite() {
                        continue;
                    }
                    if zero {
                        bound = 0.;
                    } else if p.integrality[j] != Integrality::Continuous {
                        bound = snap(bound, steps[j], c < 0.)
                    }
                    let old = if c > 0. { hi[j] } else { lo[j] };
                    if (c > 0. && bound >= old) || (c < 0. && bound <= old) {
                        continue;
                    }
                    if matches!(seed, Propagation::Probe(_)) {
                        touched.push(j);
                    }
                    if c > 0. {
                        hi[j] = bound
                    } else {
                        lo[j] = bound
                    }
                    if lo[j] > hi[j] {
                        return false;
                    }
                    if zero || (old - bound).abs() > 1e-10 {
                        for &r in p.a_matrix.col_slice(j).0 {
                            if !queued[r] {
                                queued[r] = true;
                                q.push_back(r)
                            }
                        }
                    }
                }
            }
        }
        true
    }
}

/// Probe the highest-degree binaries in stable column order. Each trial
/// visits at most 20,000 row entries and only changed bounds are merged.
pub(super) fn probe(
    p: &LpProblem,
    a: &CsrMatrix,
    steps: &[i64],
    bounds: &mut Bounds,
    stats: &mut ReductionStats,
    implications: &mut Vec<Cut>,
    deadline: Option<Instant>,
) -> bool {
    // Keep the original budget on small models. On larger ones restrict
    // discovery to the same matrix sizes as the persistent clique table.
    if (p.num_cols > 2048 && (p.num_cols > 65536 || p.a_matrix.nnz() > 1_000_000))
        || deadline.is_some_and(|end| Instant::now() >= end)
    {
        return true;
    }
    let mut vars: Vec<_> = (0..p.num_cols)
        .filter(|&j| {
            p.integrality[j] != Integrality::Continuous && bounds.0[j] == 0. && bounds.1[j] == 1.
        })
        .collect();
    if vars.is_empty() {
        return true;
    }
    let order = |&j: &usize| (std::cmp::Reverse(p.a_matrix.col_slice(j).0.len()), j);
    if vars.len() > 64 {
        vars.select_nth_unstable_by_key(64, order);
        vars.truncate(64);
    }
    vars.sort_unstable_by_key(order);
    let mut queue = Queue::new(p.num_rows);
    let (mut l, mut r) = (bounds.clone(), bounds.clone());
    for j in vars {
        if deadline.is_some_and(|d| Instant::now() >= d) {
            break;
        }
        if bounds.0[j] == bounds.1[j] {
            continue;
        }
        queue.changed.clear();
        queue.changed.push(j);
        l.1[j] = 0.;
        r.0[j] = 1.;
        let left = queue.run(p, a, steps, &mut l, Propagation::Probe(j), deadline);
        let right = queue.run(p, a, steps, &mut r, Propagation::Probe(j), deadline);
        stats.probes += 2;
        stats.conflicts += usize::from(!left) + usize::from(!right);
        if !left && !right {
            return false;
        }
        // The union includes the branch itself and every write, even on
        // an aborted side. Sorted order makes the implication cap stable.
        queue.changed.sort_unstable();
        queue.changed.dedup();
        for &k in &queue.changed {
            let (lo, hi) = if left && right {
                // Endpoints are upper enclosures of +/- x for each
                // binary assignment. Round the LHS coefficient down.
                if j != k {
                    for (sign, v0, v1) in [(1., l.1[k], r.1[k]), (-1., -l.0[k], -r.0[k])] {
                        let delta = (v0 - v1).next_down();
                        if implications.len() < 4096
                            && delta.is_finite()
                            && delta.abs() > 1e-6
                            && delta.abs() < 1e7
                            && v0.is_finite()
                            && v1.is_finite()
                        {
                            implications.push(Cut {
                                indices: vec![k, j],
                                coefficients: vec![sign, delta],
                                rhs: v0,
                                sense: cuts::CutSense::Le,
                                efficacy: 0.,
                                cut_type: cuts::CutType::MIR,
                                age: 0,
                            });
                        }
                    }
                }
                (l.0[k].min(r.0[k]), l.1[k].max(r.1[k]))
            } else if left {
                (l.0[k], l.1[k])
            } else {
                (r.0[k], r.1[k])
            };
            for side in [&mut *bounds, &mut l, &mut r] {
                side.0[k] = lo;
                side.1[k] = hi;
            }
        }
    }
    true
}

/// For a global at-most-one set C, prove x_j <= b for its members.
/// The resulting sum of the proved members <= b is stronger than
/// individual implications at fractional values of the switch.
pub(super) fn gated_cliques(p: &LpProblem, a: &CsrMatrix, root: &Bounds, end: Instant) -> Vec<Cut> {
    let binary = |j: usize| {
        p.integrality[j] != Integrality::Continuous && root.0[j] == 0. && root.1[j] == 1.
    };
    let mut cliques = vec![Vec::new(); p.num_cols];
    let mut gates = vec![0usize; p.num_cols];
    for i in 0..p.num_rows {
        if i % 512 == 0 && (Instant::now() >= end || xepa_core::execution::cancelled()) {
            return vec![];
        }
        let (js, vs) = a.row_slice(i);
        if js.len() < 2 || js.windows(2).any(|w| w[0] >= w[1]) {
            continue;
        }
        for (sign, rhs) in [(1., p.row_upper[i]), (-1., -p.row_lower[i])] {
            if rhs == 1.
                && js.len() <= 32
                && vs.iter().all(|&c| sign * c == 1.)
                && js.iter().all(|&j| binary(j))
            {
                for &j in js {
                    cliques[j].push(i);
                }
            } else if rhs == 0. && js.len() >= 3 && js.iter().all(|&j| root.0[j] >= 0.) {
                let mut neg = js.iter().zip(vs).filter(|&(_, &c)| sign * c < 0.);
                if let Some((&j, _)) = neg.next()
                    && binary(j)
                    && neg.next().is_none()
                {
                    gates[j] += 1;
                }
            }
        }
    }
    if cliques.iter().all(Vec::is_empty) {
        return vec![];
    }
    let mut order: Vec<_> = (0..p.num_cols).filter(|&j| gates[j] > 0).collect();
    order.sort_unstable_by_key(|&j| (std::cmp::Reverse(gates[j]), j));
    let steps = vec![1; p.num_cols];
    let mut queue = Queue::new(p.num_rows);
    let mut off = root.clone();
    let mut trial = root.clone();
    let mut out = Vec::new();
    let mut probes = 0;
    for b in order.into_iter().take(128) {
        if Instant::now() >= end || xepa_core::execution::cancelled() {
            break;
        }
        off.clone_from(root);
        off.1[b] = 0.;
        queue.changed.clear();
        if !queue.run(p, a, &steps, &mut off, Propagation::Probe(b), Some(end)) {
            out.push(Cut {
                indices: vec![b],
                coefficients: vec![-1.],
                rhs: -1.,
                sense: cuts::CutSense::Le,
                efficacy: 0.,
                cut_type: cuts::CutType::Clique,
                age: 0,
            });
            continue;
        }
        // Visit only cliques with at least one member already disabled.
        let mut rows = Vec::new();
        for &j in &queue.changed {
            if off.1[j] == 0. {
                rows.extend_from_slice(&cliques[j]);
            }
        }
        if rows.is_empty() {
            continue;
        }
        rows.sort_unstable();
        rows.dedup();
        trial.clone_from(&off);
        for i in rows {
            if probes >= 4096
                || out.len() >= 2048
                || Instant::now() >= end
                || xepa_core::execution::cancelled()
            {
                return out;
            }
            let (js, _) = a.row_slice(i);
            if js.contains(&b) {
                continue;
            }
            let mut indices = Vec::new();
            for &j in js {
                if off.1[j] != 0. {
                    // Check the remaining member with b=0, restoring every
                    // touched endpoint even on a conflict or interrupted run.
                    if probes >= 4096 || Instant::now() >= end {
                        return out;
                    }
                    probes += 1;
                    queue.changed.clear();
                    queue.changed.push(j);
                    trial.0[j] = 1.;
                    let possible =
                        queue.run(p, a, &steps, &mut trial, Propagation::Probe(j), Some(end));
                    for &k in &queue.changed {
                        trial.0[k] = off.0[k];
                        trial.1[k] = off.1[k];
                    }
                    if possible {
                        continue;
                    }
                }
                indices.push(j);
            }
            if indices.len() >= 2 {
                let mut coefficients = vec![1.; indices.len()];
                indices.push(b);
                coefficients.push(-1.);
                out.push(Cut {
                    indices,
                    coefficients,
                    rhs: 0.,
                    sense: cuts::CutSense::Le,
                    efficacy: 0.,
                    cut_type: cuts::CutType::Clique,
                    age: 0,
                });
            }
        }
    }
    out
}

/// Apply only completed deductions. If propagation reports a contradiction,
/// leave the proof to the ordinary solver on the untouched model.
pub(super) fn prepare(tree: &mut super::MipSolver, end: Instant) {
    let p = &tree.problem;
    if !tree.config.conflict_enabled
        || !p.is_mip()
        || p.num_cols > 65_536
        || p.num_rows > 500_000
        || p.a_matrix.nnz() > 1_000_000
        || Instant::now() >= end
        || xepa_core::execution::cancelled()
        || !(0..p.num_cols).any(|j| {
            p.integrality[j] != Integrality::Continuous
                && p.col_lower[j] == 0.
                && p.col_upper[j] == 1.
        })
    {
        return;
    }
    let a = p.a_matrix.to_csr();
    let steps = vec![1; p.num_cols];
    let mut bounds = (p.col_lower.clone(), p.col_upper.clone());
    let mut stats = ReductionStats::default();
    let mut cuts = Vec::new();
    if !propagate(p, &a, &steps, &mut bounds, Propagation::Root, Some(end))
        || !probe(p, &a, &steps, &mut bounds, &mut stats, &mut cuts, Some(end))
    {
        return;
    }
    // An earlier heuristic may have accepted a point within tolerance.
    // Keep its original domain if an endpoint would now exclude it.
    if tree.best_solution.as_ref().is_some_and(|s| {
        s.x.iter()
            .enumerate()
            .any(|(j, &v)| v < bounds.0[j] || v > bounds.1[j])
    }) {
        return;
    }
    tree.stats.root_probes = stats.probes;
    tree.stats.root_implications = cuts.len();
    tree.stats.root_tightenings = (0..p.num_cols)
        .filter(|&j| p.col_lower[j] != bounds.0[j] || p.col_upper[j] != bounds.1[j])
        .count();
    let problem = std::sync::Arc::make_mut(&mut tree.problem);
    (problem.col_lower, problem.col_upper) = bounds;
    tree.implications = cuts;
}

#[cfg(test)]
mod tests {
    use super::*;
    use xepa_core::{CscMatrix, ObjSense};

    fn model(n: usize, rhs: Vec<f64>, entries: &[(usize, usize, f64)]) -> LpProblem {
        let m = rhs.len();
        let mut rows = Vec::new();
        let mut cols = Vec::new();
        let mut values = Vec::new();
        for &(i, j, v) in entries {
            rows.push(i);
            cols.push(j);
            values.push(v);
        }
        LpProblem {
            name: "probes".into(),
            num_cols: n,
            num_rows: m,
            cost: vec![0.; n],
            row_lower: vec![f64::NEG_INFINITY; m],
            row_upper: rhs,
            col_lower: vec![0.; n],
            col_upper: vec![1.; n],
            integrality: vec![Integrality::Binary; n],
            offset: 0.,
            sense: ObjSense::Minimize,
            row_names: vec![],
            col_names: vec![],
            a_matrix: CscMatrix::from_coo(&rows, &cols, &values, m, n),
        }
    }

    #[test]
    fn gated_cliques_require_a_proof_for_each_lifted_member() {
        // x+y+z<=1. Closing b forces x and t to zero. With y=1 the
        // next two rows force both u and v to zero, contradicting u+v>=1.
        // z remains possible, including after a failed y probe.
        let p = model(
            7,
            vec![1., 0., 1., 1., -1.],
            &[
                (0, 1, 1.),
                (0, 2, 1.),
                (0, 3, 1.),
                (1, 0, -2.),
                (1, 1, 1.),
                (1, 4, 1.),
                (2, 2, 1.),
                (2, 5, 1.),
                (2, 4, -1.),
                (3, 2, 1.),
                (3, 6, 1.),
                (3, 4, -1.),
                (4, 5, -1.),
                (4, 6, -1.),
            ],
        );
        let a = p.a_matrix.to_csr();
        let root = (p.col_lower.clone(), p.col_upper.clone());
        let end = Instant::now() + std::time::Duration::from_secs(2);
        let cuts = gated_cliques(&p, &a, &root, end);
        assert!(
            cuts.iter()
                .any(|c| c.indices == [1, 2, 0] && c.coefficients == [1., 1., -1.])
        );
        let mut witnesses = 0;
        for mask in 0..128 {
            let x: Vec<_> = (0..7).map(|j| ((mask >> j) & 1) as f64).collect();
            if !super::super::heuristics::valid_incumbent(&p, &x) {
                continue;
            }
            witnesses += 1;
            for cut in &cuts {
                let lhs = cut
                    .indices
                    .iter()
                    .zip(&cut.coefficients)
                    .map(|(&j, &v)| v * x[j])
                    .sum::<f64>();
                assert!(lhs <= cut.rhs);
            }
        }
        assert!(witnesses > 0);
        assert!(gated_cliques(&p, &a, &root, Instant::now()).is_empty());
        assert_eq!(root, (p.col_lower, p.col_upper));
    }

    #[test]
    fn gated_clique_fixes_only_proven_impossible_switch_sides() {
        let p = model(
            3,
            vec![0., -1., 1.],
            &[
                (0, 0, -2.),
                (0, 1, 1.),
                (0, 2, 1.),
                (1, 1, -1.),
                (1, 2, -1.),
                (2, 1, 1.),
                (2, 2, 1.),
            ],
        );
        let bounds = (p.col_lower.clone(), p.col_upper.clone());
        let cuts = gated_cliques(
            &p,
            &p.a_matrix.to_csr(),
            &bounds,
            Instant::now() + std::time::Duration::from_secs(2),
        );
        assert!(
            cuts.iter()
                .any(|c| c.indices == [0] && c.coefficients == [-1.] && c.rhs == -1.)
        );
    }

    fn paired(p: &LpProblem) -> (bool, Bounds, ReductionStats, Vec<Cut>) {
        let mut stats = ReductionStats::default();
        let mut cuts = Vec::new();
        let mut b = (p.col_lower.clone(), p.col_upper.clone());
        let a = p.a_matrix.to_csr();
        let steps = vec![1; p.num_cols];
        let ok = propagate(p, &a, &steps, &mut b, Propagation::Root, None)
            && probe(p, &a, &steps, &mut b, &mut stats, &mut cuts, None);
        (ok, b, stats, cuts)
    }

    #[test]
    fn failed_side_commits_only_the_surviving_domain_on_wide_models() {
        // x=1 forces both y=1 and y=0. A subsequent unrelated probe
        // must still see z+w<=1 even if the first branch exited early.
        let p = model(
            8192,
            vec![0., 1., 1.],
            &[
                (0, 0, 1.),
                (0, 1, -1.),
                (1, 0, 1.),
                (1, 1, 1.),
                (2, 2, 1.),
                (2, 3, 1.),
            ],
        );
        let (ok, b, stats, cuts) = paired(&p);
        assert!(ok);
        assert_eq!(stats.conflicts, 1);
        assert_eq!(b.1[0], 0.);
        assert!(b.1[1..].iter().all(|&x| x == 1.));
        assert!(b.0.iter().all(|&x| x == 0.));
        assert!(cuts.iter().any(|c| c.indices == [3, 2]));
    }

    #[test]
    fn branch_envelope_tightens_continuous_bounds_without_excluding_endpoints() {
        // y <= 2 + 5x and y <= 10 - 4x give global upper bound 6.
        let mut p = model(
            2,
            vec![2., 10.],
            &[(0, 0, -5.), (0, 1, 1.), (1, 0, 4.), (1, 1, 1.)],
        );
        p.integrality[1] = Integrality::Continuous;
        p.col_upper[1] = 100.;
        let (ok, b, stats, cuts) = paired(&p);
        assert!(ok && (6.0..6.000000001).contains(&b.1[1]));
        assert_eq!(stats.probes, 2);
        assert_eq!(cuts.len(), 1);
        let cut = &cuts[0];
        assert_eq!(cut.indices, [1, 0]);
        assert_eq!(cut.coefficients[0], 1.);
        assert!(2. <= cut.rhs && 6. + cut.coefficients[1] <= cut.rhs);
        assert!(4. > cut.rhs);
    }

    #[test]
    fn every_surviving_binary_assignment_obeys_the_learned_rows() {
        let mut seed = 7u64;
        let mut draw = |n: u64| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (seed >> 32) % n
        };
        let mut conflicts = 0;
        let mut learned = 0;
        for _ in 0..512 {
            let mut rows = Vec::new();
            let mut rhs = Vec::new();
            for i in 0..8 {
                for j in 0..7 {
                    let v = draw(7) as f64 - 3.;
                    if v != 0. && draw(3) != 0 {
                        rows.push((i, j, v));
                    }
                }
                rhs.push(draw(7) as f64 - 2.);
            }
            let p = model(7, rhs, &rows);
            let (ok, b, stats, cuts) = paired(&p);
            conflicts += stats.conflicts;
            learned += cuts.len();
            for mask in 0..128usize {
                let x = |j: usize| ((mask >> j) & 1) as f64;
                let mut sums = [0.; 8];
                for &(i, j, v) in &rows {
                    sums[i] += v * x(j);
                }
                if sums.iter().zip(&p.row_upper).any(|(v, r)| v > r) {
                    continue;
                }
                assert!(ok);
                for j in 0..7 {
                    assert!(b.0[j] <= x(j) && x(j) <= b.1[j]);
                }
                for c in &cuts {
                    assert_eq!(c.sense, cuts::CutSense::Le);
                    let lhs = c
                        .indices
                        .iter()
                        .zip(&c.coefficients)
                        .map(|(&j, &v)| v * x(j))
                        .sum::<f64>();
                    assert!(lhs <= c.rhs);
                }
            }
        }
        assert!(conflicts > 0 && learned > 0);
    }

    #[test]
    fn ordinary_solver_feeds_the_tree_without_the_structure_option() {
        // A cycle of set packing rows. Each variable occurs twice and no
        // columns are parallel. A positive literal implies both neighbors off.
        let n = 41;
        let entries: Vec<_> = (0..n)
            .flat_map(|j| [(j, j, 1.), (j, (j + 1) % n, 1.)])
            .collect();
        let mut p = model(n, vec![1.; n], &entries);
        p.offset = 7.;
        p.cost.fill(-1.);
        let mut solver = crate::MipSolver::new(p.clone());
        solver.config.heuristics_enabled = false;
        let result = solver.solve();
        assert!(result.stats.root_probes > 0 && result.stats.root_implications > 0);
        assert_eq!(result.status, crate::MipStatus::Optimal);
        assert_eq!(result.solution.unwrap().objective, -13.);
        let mut control = crate::MipSolver::new(p);
        control.config.conflict_enabled = false;
        let result = control.solve();
        assert_eq!(result.stats.root_probes, 0);
        assert_eq!(result.status, crate::MipStatus::Optimal);
        assert_eq!(result.solution.unwrap().objective, -13.);
    }
}
