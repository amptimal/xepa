//! Exact reductions using small integers or checked binary64 operations.
use crate::{PostsolveStep, PresolveError, PresolveProblem as Model, PresolveStats};
use std::collections::HashMap;
use xepa_core::{Integrality, ObjSense};

fn small(v: f64) -> bool {
    v.abs() <= 1e9 && v.fract() == 0.
}

// The remaining continuous columns in an integral equality form a
// dependency count. Identifying one unit pivot can enable many others.
// Keep the declared type so the tree need not branch on an implied integer.
pub(super) fn implied_bounds(
    q: &mut Model,
    stats: &mut PresolveStats,
    stack: &mut Vec<PostsolveStep>,
) -> Result<(), PresolveError> {
    if !q.integrality.contains(&Integrality::Continuous) {
        return Ok(());
    }
    let mut integral: Vec<_> = q
        .integrality
        .iter()
        .map(|&k| k != Integrality::Continuous)
        .collect();
    let mut missing = vec![0usize; q.nrows];
    let mut ready = Vec::new();
    for (i, degree) in missing.iter_mut().enumerate() {
        q.check_time(i)?;
        if q.row_lower[i] != q.row_upper[i] || !small(q.row_lower[i]) || q.row_nnz(i) < 2 {
            continue;
        }
        let mut count = 0;
        if q.row_iter(i).all(|(j, a)| {
            count += usize::from(!integral[j]);
            small(a)
        }) {
            *degree = count;
            if count == 1 {
                ready.push(i);
            }
        }
    }
    let mut visits = 0;
    while let Some(i) = ready.pop() {
        let Some((j, a)) = q.row_iter(i).find(|&(j, _)| !integral[j]) else {
            continue;
        };
        if a.abs() != 1. {
            continue;
        }
        integral[j] = true;
        let (lo, hi) = (q.col_lower[j], q.col_upper[j]);
        let lb = (lo - crate::BOUND_TOL).ceil().max(lo);
        let ub = (hi + crate::BOUND_TOL).floor().min(hi);
        if lb > ub {
            return Err(PresolveError::Infeasible);
        }
        if lb > lo || ub < hi {
            stack.push(PostsolveStep::BoundTightened {
                row: i,
                col: j,
                old_lower: lo,
                old_upper: hi,
            });
            q.col_lower[j] = lb;
            q.col_upper[j] = ub;
            q.bounds_changed(j);
            stats.implied_integer_bounds += 1;
            stats.bounds_tightened += 1;
        }
        for (row, _) in q.col_iter(j) {
            visits += 1;
            q.check_time(visits)?;
            if missing[row] > 0 {
                missing[row] -= 1;
                if missing[row] == 1 {
                    ready.push(row);
                }
            }
        }
    }
    Ok(())
}

fn gcd(mut a: i64, mut b: i64) -> i64 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

// Divide both sides by the exact lattice spacing. Euclidean division
// gives the correct floor for negative right hand sides.
fn lattice(q: &mut Model, i: usize) -> Result<bool, PresolveError> {
    let (l, u) = (q.row_lower[i], q.row_upper[i]);
    if !(l == f64::NEG_INFINITY || small(l)) || !(u == f64::INFINITY || small(u)) {
        return Ok(false);
    }
    let mut g = 0;
    for (j, a) in q.row_iter(i) {
        if q.integrality[j] == Integrality::Continuous || !small(a) {
            return Ok(false);
        }
        g = gcd(g, a.abs() as i64);
        if g == 1 {
            return Ok(false);
        }
    }
    if g <= 1 {
        return Ok(false);
    }
    let lower = if l.is_finite() {
        -(((-l) as i64).div_euclid(g) as f64)
    } else {
        l
    };
    let upper = if u.is_finite() {
        (u as i64).div_euclid(g) as f64
    } else {
        u
    };
    if lower > upper {
        return Err(PresolveError::Infeasible);
    }
    for k in 0..q.row_entries[i].len() {
        let index = q.row_entries[i][k];
        let e = q.entries[index];
        if !q.col_deleted[e.col] && e.val != 0. {
            q.update_entry_val(index, e.val / g as f64);
        }
    }
    q.row_lower[i] = lower;
    q.row_upper[i] = upper;
    Ok(true)
}

// Orient the row as sum(a*x) >= b and subtract its minimum activity.
// Each departure from its minimizing endpoint contributes nonnegatively.
// A nonzero integer departure contributes at least |a|, so a coefficient
// above the shortfall can be capped without excluding any integer point.
fn strengthen(q: &mut Model, i: usize, edits: &mut Vec<(usize, f64)>) -> Option<()> {
    let (sign, b) = if q.row_upper[i] == f64::INFINITY {
        (1., q.row_lower[i])
    } else if q.row_lower[i] == f64::NEG_INFINITY {
        (-1., -q.row_upper[i])
    } else {
        return None;
    };
    let mut need = b;
    let mut largest = 0f64;
    for (j, a) in q.row_iter(i) {
        let endpoint = if sign * a > 0. {
            q.col_lower[j]
        } else {
            q.col_upper[j]
        };
        if !endpoint.is_finite() || !(1e-8..=1e9).contains(&a.abs()) {
            return None;
        }
        if q.integrality[j] != Integrality::Continuous && endpoint.fract() == 0. {
            largest = largest.max(a.abs());
        }
        need = exact_axpy(need, -sign * a, endpoint)?;
    }
    if need < 1e-7 || need >= largest {
        return None;
    }
    edits.clear();
    let mut rhs = b;
    for &k in &q.row_entries[i] {
        let e = q.entries[k];
        let j = e.col;
        if q.col_deleted[j] || q.integrality[j] == Integrality::Continuous || e.val.abs() <= need {
            continue;
        }
        let a = sign * e.val;
        let endpoint = if a > 0. {
            q.col_lower[j]
        } else {
            q.col_upper[j]
        };
        if endpoint.fract() != 0. {
            continue;
        }
        let new = need.copysign(a);
        // Check both products and additions before changing any coefficient.
        rhs = exact_axpy(exact_axpy(rhs, -a, endpoint)?, new, endpoint)?;
        edits.push((k, sign * new));
    }
    for &(k, a) in edits.iter() {
        q.update_entry_val(k, a);
    }
    if sign > 0. {
        q.row_lower[i] = rhs;
    } else {
        q.row_upper[i] = -rhs;
    }
    Some(())
}

pub(super) fn integer_rows(
    q: &mut Model,
    stats: &mut PresolveStats,
    stack: &mut Vec<PostsolveStep>,
) -> Result<(), PresolveError> {
    let mut edits = Vec::new();
    for i in 0..q.nrows {
        q.check_time(i)?;
        if let Some(flag) = q.dirty.as_mut().and_then(|d| d.integer.get_mut(i))
            && !std::mem::take(flag)
        {
            continue;
        }
        if !(2..=1024).contains(&q.row_nnz(i)) {
            continue;
        }
        let mut modified = false;
        if lattice(q, i)? {
            stats.lattice_rows += 1;
            modified = true;
        }
        if strengthen(q, i, &mut edits).is_some() {
            stats.strengthened_rows += 1;
            modified = true;
        }
        if modified {
            stack.push(PostsolveStep::IntegerRowModified { row: i });
        }
    }
    Ok(())
}

// Keep products well away from gradual underflow so that a nonzero
// residual in a binary64 product cannot disappear in the fused operation.
pub(super) fn exact_product(scale: f64, x: f64, expected: f64) -> bool {
    if x == 0. || scale == 0. {
        return expected == 0. && x.is_finite() && scale.is_finite();
    }
    expected.abs() >= 1e-270 && expected.is_finite() && scale.mul_add(x, -expected) == 0.
}

pub(super) fn exact_axpy(x: f64, a: f64, y: f64) -> Option<f64> {
    let offset = a * y;
    let sum = x + offset;
    // TwoSum exposes the rounding error of the addition.
    let v = sum - x;
    let error = (x - (sum - v)) + (offset - v);
    (sum.is_finite() && error == 0. && exact_product(a, y, offset)).then_some(sum)
}

/// Identical columns admit a cost-improving exchange when one can absorb
/// the other's entire excess above its lower bound. A continuous absorber
/// accepts either domain. An integer absorber needs an integral transfer.
pub(super) fn parallel_columns(
    q: &mut Model,
    stack: &mut Vec<PostsolveStep>,
) -> Result<usize, PresolveError> {
    use std::hash::{DefaultHasher, Hasher};
    let mut best = HashMap::new();
    let direction = if q.obj_sense == ObjSense::Minimize {
        1.
    } else {
        -1.
    };
    let key = |q: &Model, j| {
        let mut hash = DefaultHasher::new();
        for (i, v) in q.col_iter(j) {
            hash.write_usize(i);
            hash.write_u64(v.to_bits());
        }
        hash.finish()
    };
    for j in 0..q.ncols {
        q.check_time(j)?;
        if q.col_upper[j] != f64::INFINITY || q.col_nnz(j) == 0 {
            continue;
        }
        let k = best.entry(key(q, j)).or_insert(j);
        if q.cost[j] * direction < q.cost[*k] * direction {
            *k = j;
        }
    }
    if best.is_empty() {
        return Ok(0);
    }
    let mut count = 0;
    for j in 0..q.ncols {
        q.check_time(j)?;
        let lo = q.col_lower[j];
        if q.col_nnz(j) == 0
            || !lo.is_finite()
            || (q.integrality[j] != Integrality::Continuous && lo.fract() != 0.)
        {
            continue;
        }
        let Some(&k) = best.get(&key(q, j)) else {
            continue;
        };
        if j == k
            || q.col_deleted[k]
            || q.cost[k] * direction > q.cost[j] * direction
            || (q.integrality[k] != Integrality::Continuous
                && q.integrality[j] == Integrality::Continuous)
            || !q.col_iter(j).eq(q.col_iter(k))
        {
            continue;
        }
        stack.push(PostsolveStep::DominatedColumn { col: j, value: lo });
        for (i, a) in q.active_col_entries(j) {
            q.row_lower[i] -= a * lo;
            q.row_upper[i] -= a * lo;
        }
        q.obj_offset += q.cost[j] * lo;
        q.delete_col(j);
        count += 1;
    }
    Ok(count)
}

/// A continuous nonnegative, unbounded singleton with unit coefficient
/// bounds the cost of restoring a row after decreasing another column.
/// Use that price bound to certify a nonnegative reduced cost. This also
/// works at integer points because only the continuous substitutes move.
pub(super) fn price_fixings(
    q: &mut Model,
    stack: &mut Vec<PostsolveStep>,
) -> Result<usize, PresolveError> {
    let sign = if q.obj_sense == ObjSense::Minimize {
        1.
    } else {
        -1.
    };
    let mut prices = HashMap::<(usize, bool), f64>::new();
    for j in 0..q.ncols {
        q.check_time(j)?;
        let cost = sign * q.cost[j];
        if q.col_nnz(j) != 1
            || q.integrality[j] != Integrality::Continuous
            || q.col_upper[j] != f64::INFINITY
            || cost < 0.
            || !small(cost)
        {
            continue;
        }
        let (i, a) = q.col_iter(j).next().unwrap();
        if a.abs() != 1. {
            continue;
        }
        let price = prices.entry((i, a > 0.)).or_insert(cost);
        *price = price.min(cost);
    }
    if prices.is_empty() {
        return Ok(0);
    }
    let mut n = 0;
    for j in 0..q.ncols {
        q.check_time(j)?;
        let cost = sign * q.cost[j];
        if q.col_nnz(j) < 2 || q.col_lower[j] != 0. || !small(cost) || cost <= 0. {
            continue;
        }
        let mut remaining = cost;
        let mut used = false;
        let safe = q.col_iter(j).all(|(i, a)| {
            if (a > 0. && q.row_lower[i] == f64::NEG_INFINITY)
                || (a < 0. && q.row_upper[i] == f64::INFINITY)
            {
                return true;
            }
            let Some(&price) = prices.get(&(i, a > 0.)) else {
                return false;
            };
            if !small(a) {
                return false;
            }
            // Products larger than 1e9 already exceed the allowable cost.
            remaining -= price * a.abs();
            used = true;
            remaining >= 0.
        });
        if used && safe {
            stack.push(PostsolveStep::DominatedColumn { col: j, value: 0. });
            q.delete_col(j);
            n += 1;
        }
    }
    Ok(n)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::make_lp;

    #[test]
    fn an_underflowed_product_cannot_certify_a_substitution() {
        assert!(!super::exact_product(1e-200, 1e-200, 0.));
        assert!(super::exact_axpy(1., 1e-200, 1e-200).is_none());
        assert!(super::exact_product(0., 1e-200, 0.));
    }

    #[test]
    fn signed_lattice_rounding_encloses_exactly_the_reachable_activities() {
        let mut lp = make_lp(
            1,
            2,
            &[(0, 0, -6.), (0, 1, 4.)],
            vec![0.; 2],
            vec![-3.; 2],
            vec![3.; 2],
            vec![0.],
            vec![0.],
        );
        lp.integrality.fill(Integrality::Integer);
        for lo in -12..=12 {
            for hi in lo..=12 {
                lp.row_lower[0] = lo as f64;
                lp.row_upper[0] = hi as f64;
                let mut q = Model::from_lp(&lp);
                let feasible = lattice(&mut q, 0);
                if lo == hi && lo % 2 != 0 {
                    assert!(matches!(feasible, Err(PresolveError::Infeasible)));
                    continue;
                }
                assert!(feasible.unwrap());
                assert_eq!(q.active_row_entries(0), vec![(0, -3.), (1, 2.)]);
                for x in -3..=3 {
                    for y in -3..=3 {
                        let a = -3 * x + 2 * y;
                        assert_eq!(
                            (lo..=hi).contains(&(2 * a)),
                            (q.row_lower[0]..=q.row_upper[0]).contains(&(a as f64))
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn mixed_strengthening_preserves_each_point_in_shifted_boxes() {
        let mut count = 0;
        for a in [-11., -4., 1., 9.] {
            for b in [-3., 0.5, 7.] {
                for sign in [1., -1.] {
                    for rhs in -45..=20 {
                        let mut lp = make_lp(
                            1,
                            3,
                            &[(0, 0, a), (0, 1, b), (0, 2, -1.25)],
                            vec![0.; 3],
                            vec![-2., 1., -0.25],
                            vec![3., 4., 1.5],
                            vec![f64::NEG_INFINITY],
                            vec![f64::INFINITY],
                        );
                        if sign > 0. {
                            lp.row_lower[0] = rhs as f64;
                        } else {
                            lp.row_upper[0] = rhs as f64;
                        }
                        lp.integrality[0] = Integrality::Integer;
                        lp.integrality[1] = Integrality::Integer;
                        let mut q = Model::from_lp(&lp);
                        let mut stats = PresolveStats::default();
                        let mut stack = Vec::new();
                        integer_rows(&mut q, &mut stats, &mut stack).unwrap();
                        if stats.strengthened_rows > 0 || stats.lattice_rows > 0 {
                            assert!(!stack.is_empty());
                        }
                        count += stats.strengthened_rows;
                        let reduced = q.to_lp();
                        assert_eq!(reduced.a_matrix.values[2], -1.25);
                        for x in -2..=3 {
                            for y in 1..=4 {
                                for z in -1..=6 {
                                    let point = [x as f64, y as f64, z as f64 / 4.];
                                    let feasible = |p: &xepa_core::LpProblem| {
                                        let mut act = [0.];
                                        p.a_matrix.matvec(&point, &mut act);
                                        (p.row_lower[0]..=p.row_upper[0]).contains(&act[0])
                                    };
                                    assert_eq!(feasible(&lp), feasible(&reduced));
                                }
                            }
                        }
                        let mut again = PresolveStats::default();
                        integer_rows(&mut q, &mut again, &mut stack).unwrap();
                        assert_eq!(again.strengthened_rows, 0);
                    }
                }
            }
        }
        assert!(count > 100);
    }

    #[test]
    fn implied_integer_chain_only_follows_integral_unit_equations() {
        let mut lp = make_lp(
            4,
            5,
            &[
                (0, 2, -1.),
                (0, 3, 1.),
                (1, 1, 2.),
                (1, 2, 1.),
                (2, 0, -1.),
                (2, 1, 1.),
                (3, 3, 1.),
                (3, 4, 2.),
            ],
            vec![0.; 5],
            vec![-1.8; 5],
            vec![2.75; 5],
            vec![0.; 4],
            vec![0.; 4],
        );
        lp.integrality[0] = Integrality::Integer;
        let mut q = Model::from_lp(&lp);
        let mut stats = PresolveStats::default();
        let mut trail = vec![];
        implied_bounds(&mut q, &mut stats, &mut trail).unwrap();
        assert_eq!(stats.implied_integer_bounds, 3);
        assert_eq!(trail.len(), 3);
        assert_eq!(q.col_upper, [2.75, 2., 2., 2., 2.75]);
        assert_eq!(q.col_lower, [-1.8, -1., -1., -1., -1.8]);
        assert_eq!(q.integrality, lp.integrality);
    }
}
