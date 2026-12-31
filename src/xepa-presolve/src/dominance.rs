//! Exchange dominance for nonnegative integer choices.
//!
//! If x is positive, delete all copies of x and set y to at least one.
//! This can only improve cost when 0 <= cost(y) <= cost(x) in minimization
//! units. It must also preserve every row when y is already positive.
use crate::{Integrality, PostsolveStep, PresolveError, PresolveProblem};

#[derive(Clone, Copy)]
enum Row {
    // Every term is nonnegative after orientation. One whole unit of
    // any participating column meets the requirement on its own.
    Cover,
    // Transform an upper or lower side into a resource upper bound.
    Capacity(f64),
    Other,
}

fn classify(p: &PresolveProblem, i: usize) -> Row {
    let (lo, hi) = (p.row_lower[i], p.row_upper[i]);
    let (sign, rhs) = if hi == f64::INFINITY {
        (1., lo)
    } else if lo == f64::NEG_INFINITY {
        (-1., -hi)
    } else {
        return Row::Other;
    };
    if rhs > 0.
        && p.row_iter(i)
            .all(|(j, a)| p.col_lower[j] >= 0. && sign * a >= rhs)
    {
        Row::Cover
    } else {
        Row::Capacity(-sign)
    }
}

pub(super) fn reduce(
    p: &mut PresolveProblem,
    stack: &mut Vec<PostsolveStep>,
) -> Result<usize, PresolveError> {
    if p.ncols < 2 {
        return Ok(0);
    }
    let direction = if p.obj_sense == xepa_core::ObjSense::Minimize {
        1.
    } else {
        -1.
    };
    let mut side = vec![Row::Other; p.nrows];
    let mut covers = false;
    for (i, row) in side.iter_mut().enumerate() {
        p.check_time(i)?;
        if !p.row_deleted[i] {
            *row = classify(p, i);
            covers |= matches!(row, Row::Cover);
        }
    }
    if !covers {
        return reduce_general_columns(p, direction, stack);
    }

    // All possible substitutes must occur in the rarest requirement of
    // the choice being removed. Reuse its candidate list across queries.
    let mut mask = vec![0u64; p.ncols];
    let mut queries = Vec::new();
    let mut seen = vec![usize::MAX; p.nrows];
    'column: for (j, key) in mask.iter_mut().enumerate() {
        p.check_time(j)?;
        if p.col_deleted[j]
            || p.integrality[j] == Integrality::Continuous
            || p.col_lower[j] != 0.
            || p.col_upper[j] < 1.
            || direction * p.cost[j] < 0.
            || p.col_nnz(j) > 64
        {
            continue;
        }
        let mut rare = None;
        let mut bits = 0;
        for (i, v) in p.col_iter(j) {
            if seen[i] == j {
                continue 'column;
            }
            seen[i] = j;
            match side[i] {
                Row::Cover => {
                    bits |= 1u64 << (i % 64);
                    if rare.is_none_or(|r| p.row_nnz(i) < p.row_nnz(r)) {
                        rare = Some(i);
                    }
                }
                Row::Capacity(sign) if sign * v > 0. => (),
                _ => continue 'column,
            }
        }
        if let Some(i) = rare {
            *key = bits;
            queries.push((i, j));
        }
    }
    drop(seen);
    if queries.len() < 2 {
        return reduce_general_columns(p, direction, stack);
    }
    queries.sort_unstable();
    let mut scratch = vec![0.; p.nrows];
    let mut candidates = Vec::new();
    let mut removed = 0;
    let mut budget = p.entries.len().saturating_mul(512).min(200_000_000);
    for group in queries.chunk_by(|a, b| a.0 == b.0) {
        p.check_time(0)?;
        candidates.clear();
        candidates
            .extend(p.row_iter(group[0].0).filter_map(|(k, _)| {
                (mask[k] != 0).then_some((k, mask[k], direction * p.cost[k]))
            }));
        for &(_, j) in group {
            if budget < candidates.len() {
                return Ok(removed);
            }
            budget -= candidates.len();
            let mut need = 0;
            for (r, v) in p.col_iter(j) {
                scratch[r] = v;
                need += usize::from(matches!(side[r], Row::Cover));
            }
            let mut dominated = false;
            let cost_j = direction * p.cost[j];
            for (visit, &(k, bits, cost)) in candidates.iter().enumerate() {
                if visit % 16384 == 0 {
                    p.check_time(0)?;
                }
                if bits & mask[j] != mask[j] || k == j || cost > cost_j || p.col_deleted[k] {
                    continue;
                }
                // A mask match is necessary but insufficient. Check all
                // cover rows exactly, including collisions modulo 64.
                let mut covered = 0;
                let fits = p.col_iter(k).all(|(r, v)| match side[r] {
                    Row::Cover => {
                        covered += usize::from(scratch[r] != 0.);
                        true
                    }
                    Row::Capacity(sign) => sign * v <= sign * scratch[r],
                    Row::Other => false,
                });
                if fits && covered == need {
                    dominated = true;
                    break;
                }
            }
            for (r, _) in p.col_iter(j) {
                scratch[r] = 0.;
            }
            if dominated {
                stack.push(PostsolveStep::DominatedColumn { col: j, value: 0. });
                p.delete_col(j);
                removed += 1;
            }
        }
    }
    removed += reduce_general_columns(p, direction, stack)?;
    Ok(removed)
}

/// Generalized continuous/mixed pairwise column dominance (Achterberg `DomCol`):
/// If column `k` has `col_upper[k] == +inf`, `col_lower[k]` finite, same row
/// support as `j`, `direction * cost[k] <= direction * cost[j]`, no stricter
/// integrality than `j`, and `k` weakly dominates `j` on every incident row
/// (`a_ik <= a_ij` on `<=`, `a_ik >= a_ij` on `>=`, `a_ik == a_ij` on `==`),
/// then any feasible solution can shift `delta = x_j - col_lower[j]` onto `x_k`
/// without losing feasibility or worsening cost; fix `x_j = col_lower[j]`.
fn reduce_general_columns(
    p: &mut PresolveProblem,
    direction: f64,
    stack: &mut Vec<PostsolveStep>,
) -> Result<usize, PresolveError> {
    use std::collections::HashMap;
    use std::hash::{Hash, Hasher};

    let mut buckets: HashMap<u64, Vec<usize>> = HashMap::new();
    let mut rows_buf: Vec<usize> = Vec::with_capacity(32);
    for j in 0..p.ncols {
        p.check_time(j)?;
        if p.col_deleted[j]
            || !p.col_lower[j].is_finite()
            || p.col_lower[j] >= p.col_upper[j]
            || p.col_nnz(j) == 0
            || p.col_nnz(j) > 32
        {
            continue;
        }
        rows_buf.clear();
        for (i, _) in p.col_iter(j) {
            rows_buf.push(i);
        }
        rows_buf.sort_unstable();
        if rows_buf.windows(2).any(|w| w[0] == w[1]) {
            continue;
        }
        let mut h = std::collections::hash_map::DefaultHasher::new();
        rows_buf.hash(&mut h);
        buckets.entry(h.finish()).or_default().push(j);
    }

    let mut scratch = vec![0.0_f64; p.nrows];
    let mut mark = vec![0u32; p.nrows];
    let mut stamp = 0u32;
    let mut removed = 0usize;

    for (_hash, group) in buckets {
        if group.len() < 2 || group.len() > 64 {
            continue;
        }
        p.check_time(removed)?;
        // Candidate dominators must have infinite upper bound (so arbitrary positive shift fits).
        for &j in &group {
            if p.col_deleted[j] || !p.col_lower[j].is_finite() {
                continue;
            }
            stamp = stamp.wrapping_add(1);
            if stamp == 0 {
                mark.fill(0);
                stamp = 1;
            }
            let mut nnz_j = 0usize;
            for (i, v) in p.col_iter(j) {
                scratch[i] = v;
                mark[i] = stamp;
                nnz_j += 1;
            }
            let cost_j = direction * p.cost[j];
            let j_int = p.integrality[j] != Integrality::Continuous;
            let mut dominated = false;
            for &k in &group {
                if k == j || p.col_deleted[k] || p.col_upper[k].is_finite() {
                    continue;
                }
                let k_int = p.integrality[k] != Integrality::Continuous;
                // Continuous k can always absorb continuous or integer delta;
                // integer k can only absorb integer delta.
                if k_int && !j_int {
                    continue;
                }
                let cost_k = direction * p.cost[k];
                if cost_k > cost_j || (cost_k == cost_j && k > j) {
                    continue;
                }
                let mut nnz_k = 0usize;
                let mut ok = true;
                for (i, a_k) in p.col_iter(k) {
                    if mark[i] != stamp {
                        ok = false;
                        break;
                    }
                    nnz_k += 1;
                    let a_j = scratch[i];
                    let lo_fin = p.row_lower[i].is_finite();
                    let hi_fin = p.row_upper[i].is_finite();
                    if lo_fin && hi_fin {
                        if a_k != a_j {
                            ok = false;
                            break;
                        }
                    } else if hi_fin {
                        if a_k > a_j {
                            ok = false;
                            break;
                        }
                    } else if lo_fin {
                        if a_k < a_j {
                            ok = false;
                            break;
                        }
                    }
                }
                if ok && nnz_k == nnz_j {
                    dominated = true;
                    break;
                }
            }
            if dominated {
                let lb = p.col_lower[j];
                if let Some(new_offset) = crate::exact::exact_axpy(p.obj_offset, p.cost[j], lb) {
                    let mut edits = Vec::new();
                    let mut exact_ok = true;
                    if lb != 0.0 {
                        for (i, a) in p.col_iter(j) {
                            let new_lo = if p.row_lower[i].is_infinite() {
                                Some(p.row_lower[i])
                            } else {
                                crate::exact::exact_axpy(p.row_lower[i], -a, lb)
                            };
                            let new_hi = if p.row_upper[i].is_infinite() {
                                Some(p.row_upper[i])
                            } else {
                                crate::exact::exact_axpy(p.row_upper[i], -a, lb)
                            };
                            match (new_lo, new_hi) {
                                (Some(l), Some(u)) => edits.push((i, l, u)),
                                _ => {
                                    exact_ok = false;
                                    break;
                                }
                            }
                        }
                    }
                    if exact_ok {
                        p.obj_offset = new_offset;
                        for (i, l, u) in edits {
                            p.row_lower[i] = l;
                            p.row_upper[i] = u;
                        }
                        p.delete_col(j);
                        stack.push(PostsolveStep::DominatedColumn { col: j, value: lb });
                        removed += 1;
                    }
                }
            }
        }
    }
    Ok(removed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::make_lp;
    use xepa_core::ObjSense;
    const INF: f64 = f64::INFINITY;

    #[test]
    fn fingerprints_do_not_replace_support_or_capacity_checks() {
        let mut lower = vec![1.; 66];
        let mut upper = vec![INF; 66];
        lower[65] = -INF;
        upper[65] = 3.;
        let mut lp = make_lp(
            66,
            4,
            &[
                (0, 0, 1.),
                (1, 0, 1.),
                (65, 0, 1.),
                (0, 1, 1.),
                (1, 1, 1.),
                (65, 1, 2.),
                (64, 2, 1.),
                (1, 2, 1.),
                (65, 2, 1.),
                (0, 3, 1.),
                (1, 3, 1.),
                (65, 3, 3.),
            ],
            vec![2., 1., 1., 4.],
            vec![0.; 4],
            vec![1.; 4],
            lower,
            upper,
        );
        lp.integrality.fill(Integrality::Binary);
        let mut p = PresolveProblem::from_lp(&lp);
        assert_eq!(reduce(&mut p, &mut vec![]).unwrap(), 1);
        assert_eq!(p.col_deleted, [false, false, false, true]);
    }

    #[test]
    fn two_copies_may_be_necessary_for_an_unsaturated_requirement() {
        let mut lp = make_lp(
            1,
            2,
            &[(0, 0, 1.), (0, 1, 1.)],
            vec![1., 1.],
            vec![0.; 2],
            vec![1.; 2],
            vec![2.],
            vec![INF],
        );
        lp.integrality.fill(Integrality::Binary);
        let mut p = PresolveProblem::from_lp(&lp);
        assert_eq!(reduce(&mut p, &mut vec![]).unwrap(), 0);
        lp.row_lower[0] = 1.;
        lp.integrality[0] = Integrality::Continuous;
        assert_eq!(
            reduce(&mut PresolveProblem::from_lp(&lp), &mut vec![]).unwrap(),
            0
        );
        lp.integrality[0] = Integrality::Binary;
        lp.row_upper[0] = 1.;
        assert_eq!(
            reduce(&mut PresolveProblem::from_lp(&lp), &mut vec![]).unwrap(),
            0
        );
    }

    #[test]
    fn preserve_optimum_under_bounded_counts_cost_ties_and_row_reversal() {
        let mut state = 2027_u64;
        let mut next = |n| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            (state >> 32) % n
        };
        let mut removed = 0;
        for case in 0..2000 {
            let mut entries = Vec::new();
            let mut lower = vec![-INF; 5];
            let mut upper = vec![INF; 5];
            for i in 0..5 {
                let sign = if next(2) == 0 { 1. } else { -1. };
                let b = if i < 3 { 1. } else { -(next(6) as f64) };
                if sign > 0. {
                    lower[i] = b;
                } else {
                    upper[i] = -b;
                }
                for j in 0..5 {
                    let a = if i < 3 {
                        next(3) as f64
                    } else {
                        -(next(3) as f64)
                    };
                    if a != 0. {
                        entries.push((i, j, sign * a));
                    }
                }
            }
            let costs = (0..5).map(|_| next(5) as f64 - 1.).collect();
            let mut lp = make_lp(
                5,
                5,
                &entries,
                costs,
                vec![0.; 5],
                vec![2.; 5],
                lower,
                upper,
            );
            lp.integrality.fill(Integrality::Integer);
            let factor = if case % 2 == 0 {
                1.
            } else {
                lp.sense = ObjSense::Maximize;
                -1.
            };
            let mut p = PresolveProblem::from_lp(&lp);
            let count = reduce(&mut p, &mut vec![]).unwrap();
            if count == 0 {
                continue;
            }
            removed += count;
            let mut original = INF;
            let mut reduced = INF;
            for mut code in 0..243 {
                let mut x = [0.; 5];
                for v in &mut x {
                    *v = (code % 3) as f64;
                    code /= 3;
                }
                let mut lhs = [0.; 5];
                lp.a_matrix.matvec(&x, &mut lhs);
                if (0..5).any(|i| lhs[i] < lp.row_lower[i] || lhs[i] > lp.row_upper[i]) {
                    continue;
                }
                let cost = factor * x.iter().zip(&lp.cost).map(|(v, c)| v * c).sum::<f64>();
                original = original.min(cost);
                if (0..5).all(|j| !p.col_deleted[j] || x[j] == 0.) {
                    reduced = reduced.min(cost);
                }
            }
            assert_eq!(original, reduced, "case {case}");
        }
        assert!(removed > 200);
    }

    #[test]
    fn general_continuous_and_mixed_column_dominance_fixes_dominated_col() {
        // min 2*x0 + 5*x1
        // s.t. 3*x0 + 2*x1 >= 6  (>= row: x0 has larger coeff 3 >= 2)
        //      1*x0 + 2*x1 <= 10 (<= row: x0 has smaller coeff 1 <= 2)
        //      x0 >= 0 (unbounded above, continuous), 1 <= x1 <= 4 (integer)
        // x0 strictly dominates x1 -> x1 must be fixed to lower bound 1.0.
        let mut lp = make_lp(
            2,
            2,
            &[(0, 0, 3.0), (0, 1, 2.0), (1, 0, 1.0), (1, 1, 2.0)],
            vec![2.0, 5.0],
            vec![0.0, 1.0],
            vec![INF, 4.0],
            vec![6.0, -INF],
            vec![INF, 10.0],
        );
        lp.integrality[1] = Integrality::Integer;
        let mut p = PresolveProblem::from_lp(&lp);
        let mut stack = Vec::new();
        assert_eq!(reduce(&mut p, &mut stack).unwrap(), 1);
        assert!(p.col_deleted[1]);
        assert!(!p.col_deleted[0]);
    }
}
