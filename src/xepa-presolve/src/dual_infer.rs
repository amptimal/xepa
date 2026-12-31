//! Constructive price bounds from continuous columns with a free direction.
//!
//! In minimization units, price[i][0] bounds y_i from above and
//! price[i][1] bounds -y_i. Equivalently, a finite value pays for a
//! unit change of that sign in row i without worsening any other row.
//! Each update uses only earlier witnesses. Thus the fixing proof applies
//! with integer variables held fixed and does not assume a bounded LP.

use crate::{
    Integrality, PostsolveStep, PresolveError, PresolveProblem as Model, exact::exact_axpy,
};
use xepa_core::ObjSense;

type Price = [f64; 2];

fn add_cost(sum: f64, amount: f64, price: f64) -> f64 {
    if !price.is_finite() {
        return f64::INFINITY;
    }
    // One outward step encloses both multiplication and addition.
    let v = amount.mul_add(price, sum);
    if v.is_finite() {
        v.next_up()
    } else {
        f64::INFINITY
    }
}

fn propagate(entries: &[(usize, f64)], direction: f64, cost: f64, prices: &mut [Price]) -> bool {
    let mut changed = false;
    for (k, &(i, a)) in entries.iter().enumerate() {
        // Move the unbounded column, paying to cancel every side effect
        // except its contribution in row i. Never subtract rounded totals.
        let mut upper = cost * direction;
        for (pos, &(r, b)) in entries.iter().enumerate() {
            if pos == k {
                continue;
            }
            upper = add_cost(upper, b.abs(), prices[r][usize::from(direction * b > 0.)]);
            if !upper.is_finite() {
                break;
            }
        }
        let next = (upper / a.abs()).next_up();
        let old = &mut prices[i][usize::from(direction * a < 0.)];
        if next.is_finite() && next < *old {
            *old = next;
            changed = true;
        }
    }
    changed
}

fn eliminate(
    p: &mut Model,
    j: usize,
    value: f64,
    edits: &mut Vec<(usize, f64, f64)>,
    stack: &mut Vec<PostsolveStep>,
) -> Option<()> {
    if p.integrality[j] != Integrality::Continuous && value.fract() != 0. {
        return None;
    }
    let offset = if value == 0. {
        p.obj_offset
    } else {
        exact_axpy(p.obj_offset, p.cost[j], value)?
    };
    edits.clear();
    if value != 0. {
        for (i, a) in p.col_iter(j) {
            if edits.iter().any(|&(r, _, _)| i == r) {
                return None;
            }
            let shift = |x: f64| {
                if x.is_infinite() {
                    Some(x)
                } else {
                    exact_axpy(x, -a, value)
                }
            };
            edits.push((i, shift(p.row_lower[i])?, shift(p.row_upper[i])?));
        }
    }
    p.obj_offset = offset;
    for &(i, l, u) in edits.iter() {
        p.row_lower[i] = l;
        p.row_upper[i] = u;
    }
    p.delete_col(j);
    stack.push(PostsolveStep::DominatedColumn { col: j, value });
    Some(())
}

const UP: u8 = 1;
const DOWN: u8 = 2;

// A row proves that one variable bound is implied. Only count endpoints
// that are still present. Dropping another bound later is safe because
// each removal leaves the entire current feasible set unchanged.
fn directions(p: &Model) -> Result<Vec<u8>, PresolveError> {
    let mut free = vec![0; p.ncols];
    for (j, mask) in free.iter_mut().enumerate() {
        p.check_time(j)?;
        if p.col_upper[j] == f64::INFINITY {
            *mask |= UP;
        }
        if p.col_lower[j] == f64::NEG_INFINITY {
            *mask |= DOWN;
        }
    }
    let mut row = Vec::with_capacity(8);
    for i in 0..p.nrows {
        p.check_time(i)?;
        if !(2..=8).contains(&p.row_nnz(i)) {
            continue;
        }
        row.clear();
        row.extend(p.row_iter(i));
        for (sign, side) in [(1., p.row_upper[i]), (-1., -p.row_lower[i])] {
            if !side.is_finite() {
                continue;
            }
            'candidate: for &(j, a) in &row {
                let a = a * sign;
                let dir = if a > 0. { UP } else { DOWN };
                if free[j] & dir != 0
                    || p.col_nnz(j) > 12
                    || p.integrality[j] != Integrality::Continuous
                {
                    continue;
                }
                let endpoint = if a > 0. {
                    p.col_upper[j]
                } else {
                    p.col_lower[j]
                };
                let Some(mut residual) = exact_axpy(side, -a, endpoint) else {
                    continue;
                };
                let mut seen = false;
                for &(k, b) in &row {
                    if k == j {
                        if seen {
                            continue 'candidate;
                        }
                        seen = true;
                        continue;
                    }
                    let b = b * sign;
                    let (mask, bound) = if b > 0. {
                        (DOWN, p.col_lower[k])
                    } else {
                        (UP, p.col_upper[k])
                    };
                    if free[k] & mask != 0 {
                        continue 'candidate;
                    }
                    let Some(next) = exact_axpy(residual, -b, bound) else {
                        continue 'candidate;
                    };
                    residual = next;
                }
                if residual <= 0. {
                    free[j] |= dir;
                }
            }
        }
    }
    Ok(free)
}

pub(super) fn reduce(
    p: &mut Model,
    stack: &mut Vec<PostsolveStep>,
) -> Result<usize, PresolveError> {
    let sign = if p.obj_sense == ObjSense::Minimize {
        1.
    } else {
        -1.
    };
    if !p.integrality.contains(&Integrality::Continuous) {
        return Ok(0);
    }
    let free = directions(p)?;
    let mut sources = Vec::new();
    for j in 0..p.ncols {
        p.check_time(j)?;
        if p.integrality[j] == Integrality::Continuous
            && (1..=12).contains(&p.col_nnz(j))
            && free[j] != 0
        {
            sources.push(j);
        }
    }
    if sources.is_empty() {
        return Ok(0);
    }
    let mut prices: Vec<Price> = p
        .row_lower
        .iter()
        .zip(&p.row_upper)
        .map(|(&l, &u)| {
            [
                if l == f64::NEG_INFINITY {
                    0.
                } else {
                    f64::INFINITY
                },
                if u == f64::INFINITY {
                    0.
                } else {
                    f64::INFINITY
                },
            ]
        })
        .collect();
    let mut entries = Vec::with_capacity(12);
    let mut work = p.entries.len().saturating_mul(16).clamp(4096, 16_000_000);
    'rounds: for _ in 0..6 {
        let mut changed = false;
        for (k, &j) in sources.iter().enumerate() {
            p.check_time(k)?;
            entries.clear();
            entries.extend(p.col_iter(j));
            let Some(left) = work.checked_sub(entries.len() * entries.len()) else {
                break 'rounds;
            };
            work = left;
            if free[j] & UP != 0 {
                changed |= propagate(&entries, 1., sign * p.cost[j], &mut prices);
            }
            if free[j] & DOWN != 0 {
                changed |= propagate(&entries, -1., sign * p.cost[j], &mut prices);
            }
        }
        if !changed {
            break;
        }
    }

    let mut edits = Vec::new();
    let mut count = 0;
    for j in 0..p.ncols {
        p.check_time(j)?;
        let (l, u) = (p.col_lower[j], p.col_upper[j]);
        // Keep all the continuous witnesses. Targeting only bounded
        // columns avoids circular substitutions, including on unbounded LPs.
        if free[j] != 0
            || !l.is_finite()
            || !u.is_finite()
            || l >= u
            || !(1..=32).contains(&p.col_nnz(j))
        {
            continue;
        }
        let cost = sign * p.cost[j];
        let (mut lower, mut upper) = (-cost, cost);
        for (i, a) in p.col_iter(j) {
            lower = add_cost(lower, a.abs(), prices[i][usize::from(a < 0.)]);
            upper = add_cost(upper, a.abs(), prices[i][usize::from(a > 0.)]);
            if !lower.is_finite() && !upper.is_finite() {
                break;
            }
        }
        let endpoint = if lower < -1e-10 {
            l
        } else if upper < -1e-10 {
            u
        } else {
            continue;
        };
        count += usize::from(eliminate(p, j, endpoint, &mut edits, stack).is_some());
    }
    Ok(count)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::make_lp;

    #[test]
    fn a_two_column_continuous_repair_proves_either_integer_endpoint() {
        for sign in [1., -1.] {
            for sense in [ObjSense::Minimize, ObjSense::Maximize] {
                for capacity in [0.5, f64::INFINITY] {
                    let scale = if sense == ObjSense::Minimize { 1. } else { -1. };
                    let mut p = make_lp(
                        2,
                        3,
                        &[(0, 0, sign), (0, 1, 1.), (1, 1, -1.), (1, 2, 1.)],
                        vec![sign * 4. * scale, 2. * scale, scale],
                        vec![0.; 3],
                        vec![1., f64::INFINITY, capacity],
                        vec![if sign > 0. { 1. } else { 0. }, 0.],
                        vec![f64::INFINITY; 2],
                    );
                    p.sense = sense;
                    p.integrality[0] = Integrality::Integer;
                    let mut q = Model::from_lp(&p);
                    let mut trail = Vec::new();
                    let count = reduce(&mut q, &mut trail).unwrap();
                    if capacity.is_finite() {
                        assert_eq!(count, 0);
                        assert!(trail.is_empty());
                    } else {
                        assert_eq!(count, 1);
                        assert!(q.col_deleted[0]);
                        assert_eq!(q.row_lower[0], 1.);
                        assert_eq!(q.obj_offset, if sign > 0. { 0. } else { -4. * scale });
                        p.cost[0] = sign * 3. * scale;
                        let mut tie = Model::from_lp(&p);
                        assert_eq!(reduce(&mut tie, &mut vec![]).unwrap(), 0);
                    }
                }
            }
        }
    }

    #[test]
    fn redundant_bounds_cannot_justify_each_other() {
        let p = make_lp(
            1,
            2,
            &[(0, 0, 1.), (0, 1, -1.)],
            vec![1., -1.],
            vec![0.; 2],
            vec![1.; 2],
            vec![0.],
            vec![0.],
        );
        let q = Model::from_lp(&p);
        let d = directions(&q).unwrap();
        assert_eq!(d.iter().filter(|&&v| v & UP != 0).count(), 1);
        assert_eq!(d.iter().filter(|&&v| v & DOWN != 0).count(), 1);
    }

    #[test]
    fn randomized_path_prices_preserve_optimum_with_implied_finite_bounds() {
        // Difference constraints and integer boxes have integral vertices.
        // Enumerating all points of the 3^5 grid gives the exact minimum.
        let mut seed = 319u64;
        let mut pick = |n: u64| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (seed >> 32) % n
        };
        let mut hits = 0;
        let mut feasible = 0;
        for _ in 0..2048 {
            let mut terms = vec![];
            let mut upper = vec![];
            for i in 0..6 {
                let u = pick(5) as usize;
                let v = (u + 1 + pick(4) as usize) % 5;
                terms.extend([(i, u, 1.), (i, v, -1.)]);
                upper.push(pick(4) as f64 - 1.);
            }
            let mut lp = make_lp(
                6,
                5,
                &terms,
                (0..5).map(|_| pick(11) as f64 - 5.).collect(),
                vec![0.; 5],
                vec![2.; 5],
                vec![f64::NEG_INFINITY; 6],
                upper,
            );
            lp.integrality[0] = Integrality::Integer;
            lp.integrality[1] = Integrality::Integer;
            let mut q = Model::from_lp(&lp);
            let mut trail = vec![];
            let n = reduce(&mut q, &mut trail).unwrap();
            let reduced = q.to_lp();
            let mut best = f64::INFINITY;
            let mut fixed = f64::INFINITY;
            for mut code in 0..243 {
                let x: [f64; 5] = std::array::from_fn(|_| {
                    let v = code % 3;
                    code /= 3;
                    v as f64
                });
                let mut y = [0.; 6];
                lp.a_matrix.matvec(&x, &mut y);
                if y.iter().zip(&lp.row_upper).any(|(a, u)| a > u) {
                    continue;
                }
                let cost = x.iter().zip(&lp.cost).map(|(v, c)| v * c).sum::<f64>();
                best = best.min(cost);
                let matches = trail.iter().all(|s| match *s {
                    PostsolveStep::DominatedColumn { col, value } => x[col] == value,
                    _ => unreachable!(),
                });
                if matches {
                    let kept = x
                        .iter()
                        .enumerate()
                        .filter_map(|(j, &v)| (!q.col_deleted[j]).then_some(v))
                        .collect::<Vec<_>>();
                    assert_eq!(
                        reduced.offset
                            + kept
                                .iter()
                                .zip(&reduced.cost)
                                .map(|(v, c)| v * c)
                                .sum::<f64>(),
                        cost
                    );
                    fixed = fixed.min(cost);
                }
            }
            assert_eq!(best, fixed);
            if best.is_finite() {
                feasible += 1;
                hits += usize::from(n > 0);
            }
        }
        assert!(
            feasible > 500 && hits > 50,
            "{feasible} feasible {hits} reduced"
        );
    }
}
