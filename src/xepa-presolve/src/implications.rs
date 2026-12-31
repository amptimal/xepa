//! Equivalent literals from two-term exclusions and saturated equalities.
//! This is an integer reduction. The LP relaxation need not be preserved.

use crate::{FEAS_TOL, Integrality, PostsolveStep, PresolveError, PresolveProblem};

// Iterative Kosaraju avoids a deep stack for long precedence chains.
fn components(graph: &[Vec<usize>], p: &PresolveProblem) -> Result<Vec<usize>, PresolveError> {
    let n = graph.len();
    let mut seen = vec![false; n];
    let mut order = Vec::with_capacity(n);
    let mut stack = vec![];
    let mut visits = 0;
    for i in 0..n {
        p.check_time(i)?;
        if seen[i] {
            continue;
        }
        stack.push((i, false));
        while let Some((v, done)) = stack.pop() {
            visits += 1;
            p.check_time(visits)?;
            if done {
                order.push(v);
            } else if !seen[v] {
                seen[v] = true;
                stack.push((v, true));
                for &w in &graph[v] {
                    if !seen[w] {
                        stack.push((w, false));
                    }
                }
            }
        }
    }
    let mut id = vec![usize::MAX; n];
    let mut todo = vec![];
    for &i in order.iter().rev() {
        if id[i] != usize::MAX {
            continue;
        }
        id[i] = i;
        todo.push(i);
        while let Some(v) = todo.pop() {
            visits += 1;
            p.check_time(visits)?;
            // Every implication has its contrapositive. Thus incoming
            // neighbors of v are complements of outgoing neighbors of !v.
            for &w in &graph[v ^ 1] {
                if id[w ^ 1] == usize::MAX {
                    id[w ^ 1] = i;
                    todo.push(w ^ 1);
                }
            }
        }
    }
    Ok(id)
}

// Error-free addition test (TwoSum). A rounded translation of a row,
// objective or coefficient can change the feasible set. Decline that
// substitution only. No global coefficient grid is required.
fn exact_add(a: f64, b: f64) -> Option<f64> {
    let s = a + b;
    let d = s - a;
    (s.is_finite() && (a - (s - d)) + (b - d) == 0.).then_some(s)
}

fn shift(bound: f64, delta: f64) -> Option<f64> {
    if bound.is_infinite() {
        Some(bound)
    } else {
        exact_add(bound, -delta)
    }
}

struct Edit {
    row: usize,
    entry: Option<usize>,
    value: f64,
    lower: f64,
    upper: f64,
}

/// Stage the entire substitution before editing either sparse index.
/// Duplicate entries in an affected column are conservatively skipped.
fn substitute(
    p: &mut PresolveProblem,
    col: usize,
    rep: usize,
    complement: bool,
    edits: &mut Vec<Edit>,
    seen: &mut [usize],
    index: &mut [Option<usize>],
) -> Option<()> {
    let sign = if complement { -1. } else { 1. };
    let cost = exact_add(p.cost[rep], sign * p.cost[col])?;
    let offset = if complement {
        exact_add(p.obj_offset, p.cost[col])?
    } else {
        p.obj_offset
    };
    edits.clear();
    for &k in &p.col_entries[col] {
        let e = p.entries[k];
        let i = e.row;
        if p.row_deleted[i] || e.val == 0. {
            continue;
        }
        if seen[i] == col || e.val.abs() < FEAS_TOL {
            return None;
        }
        seen[i] = col;
        let entry = index[i];
        let a = entry.map_or(0., |k| p.entries[k].val);
        let value = exact_add(a, sign * e.val)?;
        if value != 0. && value.abs() < FEAS_TOL {
            return None;
        }
        let delta = if complement { e.val } else { 0. };
        edits.push(Edit {
            row: i,
            entry,
            value,
            lower: shift(p.row_lower[i], delta)?,
            upper: shift(p.row_upper[i], delta)?,
        });
    }
    p.cost[rep] = cost;
    p.obj_offset = offset;
    for e in edits.drain(..) {
        p.row_lower[e.row] = e.lower;
        p.row_upper[e.row] = e.upper;
        if let Some(k) = e.entry {
            p.update_entry_val(k, e.value);
        } else {
            index[e.row] = Some(p.add_entry(e.row, rep, e.value));
        }
    }
    p.delete_col(col);
    Some(())
}

// In a unit box, if the two endpoints of a binary pivot require
// opposite extreme activities of the remaining terms, every term
// is a literal of that pivot. This includes continuous terms.
// For example, x + 2y - 3z = 0 with binary z implies x = y = z.
fn saturated(p: &PresolveProblem, i: usize) -> Option<(usize, f64)> {
    let rhs = p.row_lower[i];
    if rhs != p.row_upper[i] || !rhs.is_finite() || !(2..=1024).contains(&p.row_nnz(i)) {
        return None;
    }
    let mut pivot = None;
    let mut largest = 0.;
    for (j, a) in p.row_iter(i) {
        if p.col_lower[j] != 0. || p.col_upper[j] != 1. || !a.is_finite() || a.abs() < FEAS_TOL {
            return None;
        }
        if p.integrality[j] != Integrality::Continuous && a.abs() > largest {
            largest = a.abs();
            pivot = Some((j, a));
        }
    }
    let (col, a) = pivot?;
    let (mut lo, mut hi) = (0., 0.);
    let mut found = false;
    for (j, b) in p.row_iter(i) {
        if j == col {
            if found {
                return None;
            }
            found = true;
        } else if b > 0. {
            hi = exact_add(hi, b)?;
        } else {
            lo = exact_add(lo, b)?;
        }
    }
    let other = exact_add(rhs, -a)?;
    ((rhs == lo && other == hi) || (rhs == hi && other == lo)).then_some((col, a))
}

#[derive(Default)]
struct Literals {
    vertices: Vec<usize>,
    edges: Vec<Vec<usize>>,
    columns: Vec<usize>,
}

impl Literals {
    fn vertex(&mut self, j: usize) -> usize {
        if self.vertices[j] == usize::MAX {
            self.vertices[j] = self.edges.len();
            self.columns.push(j);
            self.edges.extend([vec![], vec![]]);
        }
        self.vertices[j]
    }

    fn imply(&mut self, x: usize, y: usize) {
        self.edges[x].push(y);
        self.edges[y ^ 1].push(x ^ 1);
    }
}

/// Contract equal or opposite literals proved by two directed paths.
/// Every forbidden assignment (v,w) gives v -> !w and w -> !v.
pub fn collapse(
    p: &mut PresolveProblem,
    steps: &mut Vec<PostsolveStep>,
) -> Result<usize, PresolveError> {
    p.check_time(0)?;
    let binary = |j: usize| {
        p.integrality[j] != Integrality::Continuous && p.col_lower[j] == 0. && p.col_upper[j] == 1.
    };
    let mut graph = Literals {
        vertices: vec![usize::MAX; p.ncols],
        ..Default::default()
    };
    for i in 0..p.nrows {
        p.check_time(i)?;
        if let Some((pivot, scale)) = saturated(p, i) {
            let x = graph.vertex(pivot);
            for (j, a) in p.row_iter(i) {
                if j != pivot {
                    let y = graph.vertex(j)
                        + usize::from(a.is_sign_positive() == scale.is_sign_positive());
                    graph.imply(x, y);
                    graph.imply(y, x);
                }
            }
            continue;
        }
        if p.row_deleted[i] || p.row_nnz(i) != 2 {
            continue;
        }
        let mut row = p.row_entries[i]
            .iter()
            .map(|&k| p.entries[k])
            .filter(|e| !p.col_deleted[e.col] && e.val != 0.);
        let (Some(a), Some(b)) = (row.next(), row.next()) else {
            continue;
        };
        if row.next().is_some() || a.col == b.col || !binary(a.col) || !binary(b.col) {
            continue;
        }
        for (v, w) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
            let value = a.val * v as f64 + b.val * w as f64;
            if !value.is_finite()
                || (value.next_up() >= p.row_lower[i] && value.next_down() <= p.row_upper[i])
            {
                continue;
            }
            let x = graph.vertex(a.col) + v;
            let y = graph.vertex(b.col) + w;
            graph.imply(x, y ^ 1);
        }
    }
    let Literals {
        vertices,
        edges,
        mut columns,
    } = graph;
    if columns.is_empty() {
        return Ok(0);
    }
    let id = components(&edges, p)?;
    // Keep a declared integer column even if a continuous literal was
    // discovered earlier. Every continuous vertex is tied to such a pivot.
    columns.sort_by_key(|&j| p.integrality[j] == Integrality::Continuous);
    let mut representatives = vec![None; id.len()];
    let mut pending = Vec::new();
    for j in columns {
        let v = vertices[j];
        let (no, yes) = (id[v], id[v + 1]);
        if no == yes {
            return Err(PresolveError::Infeasible);
        }
        if let Some((rep, complement)) = representatives[yes] {
            pending.push((j, rep, complement));
        } else {
            representatives[yes] = Some((j, false));
            representatives[no] = Some((j, true));
        }
    }
    if pending.is_empty() {
        return Ok(0);
    }
    let mut edits = Vec::new();
    let mut seen = vec![usize::MAX; p.nrows];
    // Build a scatter index once per representative. Repeatedly
    // searching an adjacent dense row would take quadratic time.
    pending.sort_unstable_by_key(|&(j, rep, _)| (rep, j));
    let mut index = vec![None; p.nrows];
    let mut count = 0;
    let mut visits = 0;
    for group in pending.chunk_by(|a, b| a.1 == b.1) {
        let representative = group[0].1;
        let mut duplicate = false;
        for &k in &p.col_entries[representative] {
            let i = p.entries[k].row;
            duplicate |= index[i].replace(k).is_some();
        }
        if !duplicate {
            for &(col, _, complement) in group {
                p.check_time(visits)?;
                visits += 1;
                if substitute(
                    p,
                    col,
                    representative,
                    complement,
                    &mut edits,
                    &mut seen,
                    &mut index,
                )
                .is_some()
                {
                    steps.push(PostsolveStep::BinaryLiteral {
                        col,
                        representative,
                        complement,
                    });
                    count += 1;
                }
            }
        }
        for &k in &p.col_entries[representative] {
            index[p.entries[k].row] = None;
        }
    }
    Ok(count)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Presolver, tests::make_lp};
    #[test]
    fn saturated_signed_boxes_contract_continuous_literals_into_the_integer_pivot() {
        // Check all signs, costs and the two endpoints independently.
        for signs in 0..16 {
            let coeff = |j: usize| if signs & (1 << j) != 0 { -1. } else { 1. };
            let a = [coeff(0), 2. * coeff(1), 4. * coeff(2), 7. * coeff(3)];
            let rhs = if a[3] > 0. {
                a[..3].iter().filter(|&&x| x > 0.).sum()
            } else {
                a[..3].iter().filter(|&&x| x < 0.).sum()
            };
            let mut lp = make_lp(
                2,
                4,
                &[
                    (0, 0, a[0]),
                    (0, 1, a[1]),
                    (0, 2, a[2]),
                    (0, 3, a[3]),
                    (1, 0, 3.),
                    (1, 1, -2.),
                    (1, 3, 4.),
                ],
                vec![1., -2., 4., 3.],
                vec![0.; 4],
                vec![1.; 4],
                vec![rhs, -4.],
                vec![rhs, 10.],
            );
            lp.integrality[3] = Integrality::Binary;
            let mut pp = PresolveProblem::from_lp(&lp);
            let mut steps = vec![];
            assert_eq!(collapse(&mut pp, &mut steps).unwrap(), 3);
            let q = pp.to_lp();
            assert_eq!(q.integrality, [Integrality::Binary]);
            for v in [0., 1.] {
                let x = a.map(|b| {
                    if b.signum() == a[3].signum() {
                        1. - v
                    } else {
                        v
                    }
                });
                let point = [x[0], x[1], x[2], v];
                let mut activity = [0.; 2];
                lp.a_matrix.matvec(&point, &mut activity);
                assert_eq!(activity[0], rhs);
                let cost: f64 = point.iter().zip(&lp.cost).map(|(v, c)| v * c).sum();
                assert_eq!(cost, q.cost[0] * v + q.offset);
                let mut y = [0.; 2];
                q.a_matrix.matvec(&[v], &mut y);
                assert_eq!(q.row_upper[1] - y[1], lp.row_upper[1] - activity[1]);
                assert_eq!(q.row_lower[1] - y[1], lp.row_lower[1] - activity[1]);
            }
            let result = Presolver::default().presolve(&lp);
            let x = result.postsolve(&vec![0.; result.reduced.num_cols]);
            for j in 0..3 {
                assert_eq!(
                    x[j],
                    if a[j].signum() == a[3].signum() {
                        1. - x[3]
                    } else {
                        x[3]
                    }
                );
            }
        }
    }

    #[test]
    fn nearly_saturated_rows_and_continuous_pivots_stay_in_the_model() {
        for scale in [3., 3f64.next_down(), 3f64.next_up()] {
            let mut lp = make_lp(
                1,
                3,
                &[(0, 0, 1.), (0, 1, 2.), (0, 2, -scale)],
                vec![0.; 3],
                vec![0.; 3],
                vec![1.; 3],
                vec![0.],
                vec![0.],
            );
            if scale != 3. {
                lp.integrality[2] = Integrality::Integer;
            }
            let mut pp = PresolveProblem::from_lp(&lp);
            assert_eq!(collapse(&mut pp, &mut vec![]).unwrap(), 0);
        }
    }

    #[test]
    fn linked_saturations_retain_an_integer_representative() {
        let mut lp = make_lp(
            2,
            5,
            &[
                (0, 0, 1.),
                (0, 1, 1.),
                (0, 3, -2.),
                (1, 1, -1.),
                (1, 2, 1.),
                (1, 4, -2.),
            ],
            vec![0.; 5],
            vec![0.; 5],
            vec![1.; 5],
            vec![0., -1.],
            vec![0., -1.],
        );
        lp.integrality[3..].fill(Integrality::Integer);
        let mut pp = PresolveProblem::from_lp(&lp);
        let mut steps = vec![];
        assert_eq!(collapse(&mut pp, &mut steps).unwrap(), 4);
        assert_eq!(pp.to_lp().integrality, [Integrality::Integer]);
    }

    #[test]
    fn priced_complements_and_decimal_implications_survive_postsolve() {
        // The first two inequalities imply x0 = x1. The third row
        // implies x2 = 1-x1. Both assignments satisfy the side row.
        let inf = f64::INFINITY;
        let mut p = make_lp(
            4,
            4,
            &[
                (0, 0, 0.3),
                (0, 1, -0.3),
                (1, 0, -0.7),
                (1, 1, 0.7),
                (2, 1, 1.),
                (2, 2, 1.),
                (3, 2, 2.),
                (3, 3, 0.125),
            ],
            vec![2., -5., 7., 1.],
            vec![0.; 4],
            vec![1.; 4],
            vec![-inf, -inf, 1., 0.],
            vec![0., 0., 1., 3.],
        );
        p.integrality[..3].fill(Integrality::Binary);
        let mut pp = PresolveProblem::from_lp(&p);
        let mut steps = vec![];
        assert_eq!(collapse(&mut pp, &mut steps).unwrap(), 2);
        let q = pp.to_lp();
        assert_eq!(q.cost, [-10., 1.]);
        assert_eq!(q.offset, 7.);
        assert_eq!(q.row_lower[3], -2.);
        assert_eq!(q.row_upper[3], 1.);
        let result = Presolver::default().presolve(&p);
        assert_eq!(result.stats.binary_substitutions, 2);
        assert_eq!(
            result.postsolve(&vec![0.; result.reduced.num_cols]),
            [1., 1., 0., 0.]
        );
    }

    #[test]
    fn lossy_translation_declines_without_partial_edits() {
        let mut p = make_lp(
            2,
            2,
            &[(0, 0, 1.), (0, 1, 1.), (1, 1, 1.)],
            vec![1., 2.],
            vec![0.; 2],
            vec![1.; 2],
            vec![1., 0.],
            vec![1., 1e18],
        );
        p.integrality.fill(Integrality::Binary);
        let mut pp = PresolveProblem::from_lp(&p);
        let mut steps = vec![];
        assert_eq!(collapse(&mut pp, &mut steps).unwrap(), 0);
        assert!(steps.is_empty());
        assert_eq!(pp.cost, p.cost);
        assert_eq!(pp.row_lower, p.row_lower);
        assert_eq!(pp.to_lp().a_matrix.values, p.a_matrix.values);
    }
}
