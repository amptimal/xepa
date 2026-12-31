//! Integer aggregation for exchangeable components.
//!
//! Removing a few linking rows can disconnect the matrix into small finite
//! subproblems. Enumerate each component's projection onto the links, keeping
//! the cheapest witness per image. Two components are interchangeable exactly
//! when their sorted tables of (image, cost) match, even if their local
//! variables and constraints differ. An integer count per image then replaces
//! all copies. Every count vector lifts by assigning witnesses bijectively.
use super::*;
use std::collections::BTreeMap;
use xepa_core::{CscMatrix, execution};

type Image = Vec<i64>;
type Table = Vec<(Image, i64)>;

struct Component {
    columns: Vec<usize>,
    witnesses: Vec<Vec<i8>>,
}

struct Aggregate {
    problem: LpProblem,
    copies: Vec<Vec<Component>>,
}

fn stopped(end: Instant) -> bool {
    execution::cancelled() || Instant::now() >= end
}

fn aggregate(p: &LpProblem, end: Instant) -> Option<Aggregate> {
    // The largest dot product here is at most 10^6 * 64 * 10^7.
    // It fits exactly in i64 and binary64, including partial sums.
    let exact = |v: &f64| v.abs() <= 1e7 && v.fract() == 0.;
    if p.num_cols > 200_000
        || p.num_rows > 200_000
        || p.a_matrix.nnz() > 1_000_000
        || p.sense != ObjSense::Minimize
        || !exact(&p.offset)
        || p.integrality.contains(&Integrality::Continuous)
        || !p.cost.iter().chain(&p.a_matrix.values).all(exact)
        || !p
            .col_lower
            .iter()
            .chain(&p.col_upper)
            .all(|v| v.abs() <= 64. && v.fract() == 0.)
        || stopped(end)
    {
        return None;
    }
    let a = p.a_matrix.to_csr();
    let mut links = Vec::new();
    let mut map = vec![usize::MAX; p.num_rows];
    for (i, slot) in map.iter_mut().enumerate() {
        let degree = a.row_slice(i).0.len();
        if degree == 0 {
            return None;
        }
        if degree >= 16 {
            *slot = links.len();
            links.push(i);
            if links.len() > 32 {
                return None;
            }
        }
    }
    if links.is_empty() {
        return None;
    }
    let projection = Projection {
        p,
        a: &a,
        map: &map,
        width: links.len(),
        end,
    };
    let mut seen = vec![false; p.num_cols];
    let mut used = vec![false; p.num_rows];
    let mut x = vec![0i8; p.num_cols];
    let mut groups = BTreeMap::<Table, Vec<Component>>::new();
    let mut remaining = 1_000_000usize;
    let mut count = 0;
    for seed in 0..p.num_cols {
        if seen[seed] {
            continue;
        }
        if stopped(end) {
            return None;
        }
        seen[seed] = true;
        let mut columns = vec![seed];
        let mut local = Vec::new();
        let mut cursor = 0;
        let mut states = 1usize;
        while cursor < columns.len() {
            let j = columns[cursor];
            cursor += 1;
            states = states.checked_mul((p.col_upper[j] - p.col_lower[j] + 1.) as usize)?;
            if !(1..=4096).contains(&states) {
                return None;
            }
            for &i in p.a_matrix.col_slice(j).0 {
                if map[i] != usize::MAX || std::mem::replace(&mut used[i], true) {
                    continue;
                }
                local.push(i);
                for &k in a.row_slice(i).0 {
                    if !std::mem::replace(&mut seen[k], true) {
                        columns.push(k);
                        if columns.len() > 12 {
                            return None;
                        }
                    }
                }
            }
        }
        remaining = remaining.checked_sub(states)?;
        let (table, witnesses) = projection.enumerate(&columns, &local, states, &mut x)?;
        let width = table.len();
        let copies = groups.entry(table).or_default();
        if copies.is_empty() {
            count += width;
            if count > p.num_cols / 3 || count > 4096 {
                return None;
            }
        }
        copies.push(Component { columns, witnesses });
    }
    if groups.values().all(|v| v.len() == 1) {
        return None;
    }
    Some(assemble(p, &links, groups, count))
}

struct Projection<'a> {
    p: &'a LpProblem,
    a: &'a xepa_core::CsrMatrix,
    map: &'a [usize],
    width: usize,
    end: Instant,
}

impl Projection<'_> {
    fn enumerate(
        &self,
        columns: &[usize],
        local: &[usize],
        states: usize,
        x: &mut [i8],
    ) -> Option<(Table, Vec<Vec<i8>>)> {
        let Self {
            p,
            a,
            map,
            width,
            end,
        } = *self;
        let mut choices = BTreeMap::<Image, (i64, Vec<i8>)>::new();
        'state: for mut ordinal in 0..states {
            if ordinal % 64 == 0 && stopped(end) {
                return None;
            }
            for &j in columns {
                let radix = (p.col_upper[j] - p.col_lower[j] + 1.) as usize;
                x[j] = (p.col_lower[j] as i64 + (ordinal % radix) as i64) as i8;
                ordinal /= radix;
            }
            for &i in local {
                let (ids, vals) = a.row_slice(i);
                let value = ids
                    .iter()
                    .zip(vals)
                    .map(|(&j, &v)| x[j] as i64 * v as i64)
                    .sum::<i64>() as f64;
                if !(p.row_lower[i] <= value && value <= p.row_upper[i]) {
                    continue 'state;
                }
            }
            let mut image = vec![0i64; width];
            let mut cost = 0i64;
            for &j in columns {
                cost += x[j] as i64 * p.cost[j] as i64;
                let (ids, vals) = p.a_matrix.col_slice(j);
                for (&i, &v) in ids.iter().zip(vals) {
                    if map[i] != usize::MAX {
                        image[map[i]] += x[j] as i64 * v as i64;
                    }
                }
            }
            if choices.get(&image).is_none_or(|(c, _)| *c > cost) {
                choices.insert(image, (cost, columns.iter().map(|&j| x[j]).collect()));
            }
        }
        if choices.is_empty() {
            return None;
        }
        let (table, witnesses): (Table, Vec<_>) = choices
            .into_iter()
            .map(|(image, (cost, w))| ((image, cost), w))
            .unzip();
        Some((table, witnesses))
    }
}

fn assemble(
    p: &LpProblem,
    links: &[usize],
    groups: BTreeMap<Table, Vec<Component>>,
    count: usize,
) -> Aggregate {
    let mut lo: Vec<_> = links.iter().map(|&i| p.row_lower[i]).collect();
    let mut hi: Vec<_> = links.iter().map(|&i| p.row_upper[i]).collect();
    let (mut cost, mut upper, mut copies) = (Vec::new(), Vec::new(), Vec::new());
    let (mut rows, mut cols, mut values) = (Vec::new(), Vec::new(), Vec::new());
    for (table, group) in groups {
        let size = group.len() as f64;
        let index = lo.len();
        lo.push(size);
        hi.push(size);
        for (image, c) in table {
            let j = cost.len();
            cost.push(c as f64);
            upper.push(size);
            for (i, v) in image.into_iter().enumerate().chain([(index, 1)]) {
                if v != 0 {
                    rows.push(i);
                    cols.push(j);
                    values.push(v as f64);
                }
            }
        }
        copies.push(group);
    }
    Aggregate {
        problem: LpProblem {
            name: String::new(),
            num_rows: lo.len(),
            num_cols: count,
            a_matrix: CscMatrix::from_coo(&rows, &cols, &values, lo.len(), count),
            cost,
            col_lower: vec![0.; count],
            col_upper: upper,
            row_lower: lo,
            row_upper: hi,
            sense: p.sense,
            offset: p.offset,
            integrality: vec![Integrality::Integer; count],
            col_names: vec![],
            row_names: vec![],
        },
        copies,
    }
}

fn lift(p: &LpProblem, groups: &[Vec<Component>], counts: &[f64]) -> Option<Vec<f64>> {
    let mut x = vec![0.; p.num_cols];
    let mut it = counts.iter();
    for group in groups {
        let mut copies = group.iter();
        for k in 0..group.first()?.witnesses.len() {
            let v = *it.next()?;
            if v.fract() != 0. || v < 0. || v > copies.len() as f64 {
                return None;
            }
            for block in copies.by_ref().take(v as usize) {
                for (&j, &value) in block.columns.iter().zip(&block.witnesses[k]) {
                    x[j] = f64::from(value);
                }
            }
        }
        if copies.len() != 0 {
            return None;
        }
    }
    (it.next().is_none() && heuristics::valid_incumbent(p, &x)).then_some(x)
}

pub(super) fn solve(solver: &mut MipSolver, start: Instant, budget: Duration) -> Option<MipResult> {
    let Aggregate { problem, copies } = aggregate(&solver.problem, start.checked_add(budget)?)?;
    let mut cfg = solver.config.clone();
    cfg.time_limit = cfg.time_limit.checked_sub(start.elapsed())?;
    let result = MipSolver::with_config(problem, cfg).solve_without_presolve();
    // Never restart the original tree with a fresh node allowance after
    // reaching a limit in the equivalent count model.
    if result.solution.is_none()
        && matches!(result.status, MipStatus::NodeLimit | MipStatus::TimeLimit)
    {
        solver.stats = result.stats;
        solver.global_lower_bound = result.lower_bound;
        solver.stats.time_elapsed = start.elapsed();
        return Some(solver.build_result(result.status));
    }
    let sol = result.solution?;
    let x = lift(&solver.problem, &copies, &sol.x)?;
    let cost = compute_objective(&solver.problem, &x);
    if cost != sol.objective
        || result.lower_bound > cost
        || !matches!(
            result.status,
            MipStatus::Optimal | MipStatus::TimeLimit | MipStatus::NodeLimit
        )
    {
        return None;
    }
    solver.stats = result.stats;
    solver.global_lower_bound = result.lower_bound;
    solver.update_incumbent(x, cost, &start);
    solver.stats.time_elapsed = start.elapsed();
    Some(solver.build_result(result.status))
}

#[cfg(test)]
mod tests {
    use super::*;

    // Each pair contributes its cheaper variable to the shared equality.
    // Reverse the local column order in alternating copies and permute all
    // rows. The available images per copy are still zero and one.
    fn assignment(copies: usize, required: usize, maximize: bool) -> LpProblem {
        let n = 2 * copies;
        let (mut r, mut c, mut v) = (vec![], vec![], vec![]);
        let mut cost = vec![0.; n];
        for i in 0..copies {
            for t in 0..2 {
                let j = i + copies * (t ^ (i % 2));
                let side = if i % 3 == 0 { -1. } else { 1. };
                r.extend([copies - i - 1, copies]);
                c.extend([j, j]);
                v.extend([side, 1.]);
                cost[j] = (1 + t) as f64;
            }
        }
        let mut lo = vec![f64::NEG_INFINITY; copies];
        let mut hi = vec![1.; copies];
        for i in (0..copies).step_by(3) {
            lo[copies - i - 1] = -1.;
            hi[copies - i - 1] = f64::INFINITY;
        }
        lo.push(required as f64);
        hi.push(required as f64);
        LpProblem {
            name: String::new(),
            num_cols: n,
            num_rows: copies + 1,
            a_matrix: CscMatrix::from_coo(&r, &c, &v, copies + 1, n),
            cost,
            col_lower: vec![0.; n],
            col_upper: vec![1.; n],
            row_lower: lo,
            row_upper: hi,
            offset: -3.,
            sense: if maximize {
                ObjSense::Maximize
            } else {
                ObjSense::Minimize
            },
            col_names: vec![],
            row_names: vec![],
            integrality: vec![Integrality::Binary; n],
        }
    }

    #[test]
    fn all_count_vectors_match_exhaustive_binary_minima() {
        let p = assignment(8, 0, false);
        let agg = aggregate(&p, Instant::now() + Duration::from_secs(2)).unwrap();
        assert_eq!(agg.problem.num_cols, 2);
        let mut best = [f64::INFINITY; 9];
        let mut q = p.clone();
        q.row_upper[8] = 8.;
        for mask in 0..1u32 << 16 {
            if mask & (mask >> 8) != 0 {
                continue;
            }
            let x: Vec<_> = (0..16).map(|j| ((mask >> j) & 1) as f64).collect();
            assert!(heuristics::valid_incumbent(&q, &x));
            let k = mask.count_ones() as usize;
            best[k] = best[k].min(compute_objective(&p, &x));
        }
        for (i, &value) in best.iter().enumerate() {
            let counts = [(8 - i) as f64, i as f64];
            let x = lift(&assignment(8, i, false), &agg.copies, &counts).unwrap();
            assert_eq!(compute_objective(&p, &x), value);
            assert_eq!(compute_objective(&agg.problem, &counts), value);
        }
        for invalid in [&[0.5, 7.5][..], &[7.], &[8., 0., 0.], &[7., 0.], &[9., -1.]] {
            assert!(lift(&p, &agg.copies, invalid).is_none());
        }
    }

    #[test]
    fn end_to_end_lift_handles_both_objective_senses() {
        for maximize in [true, false] {
            let p = assignment(64, 21, maximize);
            let r = MipSolver::new(p.clone()).solve();
            assert_eq!(r.status, MipStatus::Optimal);
            let sol = r.solution.unwrap();
            assert_eq!(sol.objective, if maximize { 39. } else { 18. });
            assert_eq!(r.lower_bound, sol.objective);
            assert_eq!(r.upper_bound, sol.objective);
            assert!(heuristics::valid_incumbent(&p, &sol.x));
        }
    }

    #[test]
    fn changes_that_affect_cost_or_domain_cannot_share_a_table() {
        let mut p = assignment(16, 12, false);
        let end = Instant::now() + Duration::from_secs(2);
        p.cost[0] = 0.;
        let a = aggregate(&p, end).unwrap();
        assert_eq!(a.copies.len(), 2);
        p.col_upper[2] = 0.;
        p.col_upper[18] = 0.;
        assert_eq!(aggregate(&p, end).unwrap().copies.len(), 3);
        assert!(aggregate(&p, Instant::now()).is_none());
        p.a_matrix.values[0] = 1.000000001;
        assert!(aggregate(&p, end).is_none());
        p.a_matrix.values[0] = 1.;
        p.integrality[2] = Integrality::Continuous;
        assert!(aggregate(&p, end).is_none());
    }
}
