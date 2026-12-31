//! Lower bounds on binary row activity from packing constraints.
//! Work on the input matrix, before floating-point substitutions.
use crate::{Integrality, PostsolveStep, PresolveError, PresolveProblem};

#[derive(Clone, Copy)]
struct Term {
    // Even literals denote x, odd literals denote 1-x.
    lit: usize,
    weight: i64,
    paired: i64,
}

// Write one side as sum(weight * literal) <= capacity. Even after
// complementation the RHS and all activity sums fit in 48 signed bits.
fn normalize(p: &PresolveProblem, i: usize, sign: f64, terms: &mut Vec<Term>) -> Option<i64> {
    let rhs = if sign > 0. {
        p.row_upper[i]
    } else {
        -p.row_lower[i]
    };
    let limit = (1u64 << 40) as f64;
    if !(rhs.abs() <= limit && rhs.fract() == 0.) {
        return None;
    }
    terms.clear();
    let mut cap = rhs as i64;
    for (j, a) in p.row_iter(i) {
        if p.integrality[j] == Integrality::Continuous
            || p.col_lower[j] < 0.
            || p.col_upper[j] > 1.
            || a.abs() > limit
            || a.fract() != 0.
        {
            return None;
        }
        let neg = sign * a < 0.;
        let weight = a.abs() as i64;
        if neg {
            cap += weight;
        }
        terms.push(Term {
            lit: 2 * j + usize::from(neg),
            weight,
            paired: 0,
        });
    }
    Some(cap)
}

// Clique ids are appended in order. The shorter membership list is
// bounded so a high-degree pair cannot dominate the presolve budget.
fn intersect(a: &[usize], b: &[usize]) -> bool {
    let (small, large) = if a.len() <= b.len() { (a, b) } else { (b, a) };
    !large.is_empty()
        && small
            .iter()
            .take(32)
            .any(|id| large.binary_search(id).is_ok())
}

pub(super) fn propagate(
    p: &mut PresolveProblem,
    stack: &mut Vec<PostsolveStep>,
) -> Result<usize, PresolveError> {
    if p.ncols > 200_000 || p.entries.len() > 2_000_000 {
        return Ok(0);
    }
    let mut groups = vec![Vec::new(); 2 * p.ncols];
    let mut terms = Vec::with_capacity(64);
    let mut count = 0;
    for i in 0..p.nrows {
        p.check_time(i)?;
        if p.row_deleted[i] || !(2..=64).contains(&p.row_nnz(i)) {
            continue;
        }
        for sign in [1., -1.] {
            let Some(cap) = normalize(p, i, sign, &mut terms) else {
                continue;
            };
            let mut first = i64::MAX;
            let mut second = i64::MAX;
            for t in &terms {
                second = second.min(first.max(t.weight));
                first = first.min(t.weight);
            }
            if terms.len() >= 2 && first + second > cap {
                for t in &terms {
                    groups[t.lit].push(count);
                }
                count += 1;
            }
        }
    }
    if count == 0 {
        return Ok(0);
    }

    let mut changes = 0;
    let mut remaining = 2_000_000usize;
    for i in 0..p.nrows {
        p.check_time(i)?;
        if p.row_deleted[i] || !(3..=16).contains(&p.row_nnz(i)) {
            continue;
        }
        for sign in [1., -1.] {
            let Some(cap) = normalize(p, i, sign, &mut terms) else {
                continue;
            };
            // Two literals whose complements share a clique cannot both
            // be false. Charge disjoint pairs so no term is counted twice.
            let mut minimum = 0;
            for k in 0..terms.len() {
                let t = terms[k];
                let a = &groups[t.lit ^ 1];
                if t.paired > 0 || a.is_empty() {
                    continue;
                }
                for u in &mut terms[k + 1..] {
                    if remaining == 0 {
                        return Ok(changes);
                    }
                    remaining -= 1;
                    if u.paired == 0 && intersect(a, &groups[u.lit ^ 1]) {
                        u.paired = t.weight.min(u.weight);
                        minimum += u.paired;
                        terms[k].paired = u.paired;
                        break;
                    }
                }
            }
            if minimum == 0 {
                continue;
            }
            if minimum > cap {
                return Err(PresolveError::Infeasible);
            }
            for t in &terms {
                // Assuming t true already pays for its own pair.
                if minimum - t.paired + t.weight <= cap {
                    continue;
                }
                let j = t.lit / 2;
                let value = (t.lit & 1) as f64;
                let (lo, hi) = (p.col_lower[j], p.col_upper[j]);
                if value < lo || value > hi {
                    return Err(PresolveError::Infeasible);
                }
                if lo != hi {
                    stack.push(PostsolveStep::CliqueFix {
                        col: j,
                        row: i,
                        old_lower: lo,
                        old_upper: hi,
                    });
                    p.col_lower[j] = value;
                    p.col_upper[j] = value;
                    p.bounds_changed(j);
                    changes += 1;
                }
            }
        }
    }
    Ok(changes)
}

// An edge is a complete replacement for the source row only when
// precisely one of the four assignments violates the inequality.
fn exclusion(p: &PresolveProblem, i: usize, terms: &mut Vec<Term>) -> Option<(usize, usize)> {
    if p.row_nnz(i) != 2 {
        return None;
    }
    let sign = if p.row_lower[i] == f64::NEG_INFINITY {
        1.
    } else if p.row_upper[i] == f64::INFINITY {
        -1.
    } else {
        return None;
    };
    let cap = normalize(p, i, sign, terms)?;
    let [u, v] = terms.as_slice() else {
        return None;
    };
    (u.lit / 2 != v.lit / 2 && u.weight.max(v.weight) <= cap && u.weight + v.weight > cap)
        .then_some((u.lit, v.lit))
}

type Neighbors = Vec<(usize, usize)>;

fn edge(adj: &[Neighbors], a: usize, b: usize) -> Option<usize> {
    let links = &adj[a];
    links
        .binary_search_by_key(&b, |&(v, _)| v)
        .ok()
        .map(|k| links[k].1)
}

/// Form a clique by intersecting neighborhoods. Edges covered by a
/// previous clique remain valid witnesses but must never be removed
/// twice. No non-edge can enter an inequality, even on early exit.
pub(super) fn merge(
    p: &mut PresolveProblem,
    stack: &mut Vec<PostsolveStep>,
) -> Result<usize, PresolveError> {
    if p.ncols > 200_000 || p.entries.len() > 2_500_000 || p.nrows < 3 {
        return Ok(0);
    }
    let mut terms = Vec::with_capacity(2);
    let mut edges = Vec::new();
    for i in 0..p.nrows {
        p.check_time(i)?;
        if let Some((u, v)) = exclusion(p, i, &mut terms) {
            edges.push((u, v, i));
        }
    }
    if edges.len() < 3 || edges.len() * 20 < p.nrows {
        return Ok(0);
    }
    let mut adj = vec![Vec::new(); 2 * p.ncols];
    for &(u, v, i) in &edges {
        adj[u].push((v, i));
        adj[v].push((u, i));
    }
    for (j, links) in adj.iter_mut().enumerate() {
        p.check_time(j)?;
        links.sort_unstable();
        links.dedup_by_key(|x| x.0);
    }
    let mut covered = vec![false; p.nrows];
    let mut clique = Vec::with_capacity(32);
    let mut consumed = Vec::new();
    let mut work = 8_000_000usize;
    let mut count = 0;
    let mut visits = 0;
    for (k, (u, v, i)) in edges.into_iter().enumerate() {
        p.check_time(k)?;
        if covered[i] || edge(&adj, u, v) != Some(i) {
            continue;
        }
        let (a, b) = if adj[u].len() <= adj[v].len() {
            (u, v)
        } else {
            (v, u)
        };
        if adj[a].len() < 2 {
            continue;
        }
        clique.clear();
        clique.extend([a, b]);
        consumed.clear();
        for &(c, ac) in &adj[a] {
            visits += 1;
            p.check_time(visits)?;
            if c / 2 == b / 2 || covered[ac] {
                continue;
            }
            if work < clique.len() {
                return Ok(count);
            }
            work -= clique.len();
            let before = consumed.len();
            for &other in &clique[1..] {
                let Some(row) = edge(&adj, other, c) else {
                    break;
                };
                consumed.push(row);
            }
            if consumed.len() - before < clique.len() - 1 {
                consumed.truncate(before);
                continue;
            }
            consumed.push(ac);
            clique.push(c);
            if clique.len() == 32 {
                break;
            }
        }
        if clique.len() < 3 {
            continue;
        }
        consumed.retain(|&row| !covered[row]);
        if 2 * (consumed.len() + 1) <= clique.len() {
            continue;
        }
        let mut rhs = 1.;
        for &lit in &clique {
            let val = if lit % 2 == 0 {
                1.
            } else {
                rhs -= 1.;
                -1.
            };
            if let Some(&e) = p.row_entries[i]
                .iter()
                .filter(|&&e| p.entries[e].col == lit / 2)
                .max_by_key(|&&e| p.entries[e].val != 0.)
            {
                p.update_entry_val(e, val);
            } else {
                p.add_entry(i, lit / 2, val);
            }
        }
        p.row_lower[i] = f64::NEG_INFINITY;
        p.row_upper[i] = rhs;
        covered[i] = true;
        for &row in &consumed {
            p.delete_row(row);
            covered[row] = true;
        }
        count += consumed.len();
        stack.push(PostsolveStep::CliqueMerge {
            row: i,
            removed: consumed.clone(),
        });
    }
    Ok(count)
}

#[cfg(test)]
mod tests {
    use super::*;
    use xepa_core::{CscMatrix, LpProblem, ObjSense};

    fn model(rows: &[([i32; 7], i32)]) -> LpProblem {
        let mut i = vec![];
        let mut j = vec![];
        let mut v = vec![];
        for (r, (a, _)) in rows.iter().enumerate() {
            for (c, &val) in a.iter().enumerate() {
                if val != 0 {
                    i.push(r);
                    j.push(c);
                    v.push(val as f64);
                }
            }
        }
        LpProblem {
            name: "signed packing".into(),
            num_rows: rows.len(),
            num_cols: 7,
            a_matrix: CscMatrix::from_coo(&i, &j, &v, rows.len(), 7),
            row_lower: vec![f64::NEG_INFINITY; rows.len()],
            row_upper: rows.iter().map(|r| r.1 as f64).collect(),
            col_lower: vec![0.; 7],
            col_upper: vec![1.; 7],
            cost: vec![0.; 7],
            integrality: vec![Integrality::Integer; 7],
            sense: ObjSense::Minimize,
            offset: 0.,
            row_names: vec![],
            col_names: vec![],
        }
    }

    #[test]
    fn overlapping_signed_cliques_preserve_every_binary_assignment() {
        let mut accepted = 0;
        let mut state = 817u64;
        let mut pick = |n: i32| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((state >> 32) % n as u64) as i32
        };
        for _ in 0..2048 {
            let mut rows = Vec::new();
            for group in [[0, 1, 2, 3], [2, 3, 4, 5], [0, 4, 5, 6]] {
                let sign: [i32; 7] = std::array::from_fn(|_| 2 * pick(2) - 1);
                for (k, &u) in group.iter().enumerate() {
                    for &v in &group[k + 1..] {
                        let mut a = [0; 7];
                        a[u] = sign[u] * (1 + pick(10));
                        a[v] = sign[v] * (1 + pick(10));
                        let rhs = a[u].abs().max(a[v].abs()) + a[u].min(0) + a[v].min(0);
                        rows.push((a, rhs));
                    }
                }
            }
            // Include duplicate edges, stronger restrictions and ranged rows.
            rows.push(rows[0]);
            rows.push(([2, 0, 1, 0, 0, 0, 0], 1));
            rows.push(([1, 0, 1, 0, 0, 0, 0], 1));
            let mut lp = model(&rows);
            lp.row_lower[20] = 1.;
            for (i, (_, rhs)) in rows.iter().enumerate().take(18) {
                if pick(2) == 0 {
                    lp.row_lower[i] = -(*rhs as f64);
                    lp.row_upper[i] = f64::INFINITY;
                    for (r, v) in lp.a_matrix.row_indices.iter().zip(&mut lp.a_matrix.values) {
                        if *r as usize == i {
                            *v = -*v;
                        }
                    }
                }
            }
            let mut p = PresolveProblem::from_lp(&lp);
            let mut stack = vec![];
            let n = merge(&mut p, &mut stack).unwrap();
            assert!(n >= 5);
            assert_eq!(p.active_rows() + n, rows.len());
            let small = p.to_lp();
            assert!(small.a_matrix.nnz() < lp.a_matrix.nnz());
            let mut activity = vec![0.; small.num_rows];
            for mask in 0..128 {
                let x: [f64; 7] = std::array::from_fn(|j| ((mask >> j) & 1) as f64);
                let original = rows.iter().enumerate().all(|(i, (a, rhs))| {
                    let sum = a.iter().zip(x).map(|(&w, v)| w * v as i32).sum::<i32>();
                    sum <= *rhs && (i != 20 || sum == 1)
                });
                small.a_matrix.matvec(&x, &mut activity);
                let reduced = activity
                    .iter()
                    .enumerate()
                    .all(|(r, &v)| v >= small.row_lower[r] && v <= small.row_upper[r]);
                assert_eq!(original, reduced);
                accepted += usize::from(reduced);
            }
        }
        assert!(accepted > 500);
    }

    #[test]
    fn disjoint_pairs_add_and_a_shared_literal_is_charged_once() {
        let mut lp = model(&[
            ([1, 1, 0, 0, 0, 0, 0], 1),
            ([0, 1, 1, 0, 0, 0, 0], 1),
            ([0, 0, 1, 1, 0, 0, 0], 1),
            ([-1, -1, -1, -1, 3, 0, 0], 0),
            ([-1, -1, -1, 0, 0, 2, 0], 0),
        ]);
        // Exercise both lower and upper row sides.
        for (i, val) in lp.a_matrix.row_indices.iter().zip(&mut lp.a_matrix.values) {
            if *i == 3 {
                *val = -*val;
            }
        }
        lp.row_lower[3] = 0.;
        lp.row_upper[3] = f64::INFINITY;
        let mut p = PresolveProblem::from_lp(&lp);
        let mut stack = vec![];
        assert_eq!(propagate(&mut p, &mut stack).unwrap(), 1);
        assert_eq!(p.col_upper[4], 0.);
        assert_eq!(p.col_upper[5], 1.);
        assert_eq!(stack.len(), 1);
        assert!(
            stack[0]
                .restore_row_price(&mut [0.; 5], ObjSense::Minimize)
                .is_none()
        );
        let ps = crate::Presolver::new().presolve(&lp);
        assert_eq!(ps.stats.clique_fixings, 1);
        assert_eq!(ps.postsolve(&vec![0.; ps.reduced.num_cols])[4], 0.);
        lp.integrality[4] = Integrality::Continuous;
        let mut q = PresolveProblem::from_lp(&lp);
        assert_eq!(propagate(&mut q, &mut vec![]).unwrap(), 0);
    }

    #[test]
    fn signed_knapsacks_preserve_all_feasible_assignments() {
        let mut state = 750u64;
        let mut pick = |n: i32| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((state >> 32) % n as u64) as i32
        };
        let mut hits = 0;
        let mut feasible = 0;
        for _ in 0..2048 {
            let mut rows = vec![];
            for _ in 0..3 {
                let j = pick(7) as usize;
                let k = (j + 1 + pick(6) as usize) % 7;
                let mut a = [0; 7];
                a[j] = 2 * pick(2) - 1;
                a[k] = 2 * pick(2) - 1;
                rows.push((a, (a[j] + a[k]) / 2));
            }
            for _ in 0..3 {
                rows.push((std::array::from_fn(|_| pick(7) - 3), pick(9) - 3));
            }
            let lp = model(&rows);
            let mut p = PresolveProblem::from_lp(&lp);
            let result = propagate(&mut p, &mut vec![]);
            for mask in 0..128 {
                let bit = |j: usize| (mask >> j) & 1i32;
                if rows.iter().all(|(a, rhs)| {
                    a.iter().enumerate().map(|(j, v)| v * bit(j)).sum::<i32>() <= *rhs
                }) {
                    feasible += 1;
                    hits += usize::from(*result.as_ref().unwrap() > 0);
                    for j in 0..7 {
                        assert!((p.col_lower[j]..=p.col_upper[j]).contains(&(bit(j) as f64)));
                    }
                }
            }
        }
        assert!(feasible > 1000 && hits > 100);
    }
}
