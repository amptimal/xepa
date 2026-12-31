//! Snapshot rounds. Workers produce conservative row consequences only.
//! The serial merge owns the domain, dirty list, and reverse-postsolve log.
use super::*;
use rayon::prelude::*;
#[derive(Clone, Copy, Default)]
struct Sum {
    lo: f64,
    hi: f64,
    neg: usize,
    pos: usize,
}
fn exact_product(a: f64, x: f64) -> bool {
    a.abs() == 1. || x == 0. || x.abs() == 1.
}

fn products(a: f64, l: f64, u: f64) -> (f64, f64) {
    let l = if l.abs() >= INF_BOUND {
        f64::NEG_INFINITY
    } else {
        l
    };
    let u = if u.abs() >= INF_BOUND {
        f64::INFINITY
    } else {
        u
    };
    if a > 0. {
        (a * l, a * u)
    } else {
        (a * u, a * l)
    }
}
/// TwoSum recovers the sign of the rounding error for finite sums.
/// Exact additions (notably packing rows) must remain exact to detect
/// forcing and redundancy. Nonfinite totals disable the affected test.
#[inline]
fn add_outward<const LOWER: bool>(x: f64, y: f64) -> f64 {
    let sum = x + y;
    let v = sum - x;
    let error = (x - (sum - v)) + (y - v);
    if LOWER && error < 0. {
        sum.next_down()
    } else if !LOWER && error > 0. {
        sum.next_up()
    } else {
        sum
    }
}

impl Sum {
    fn add(mut self, pp: &PresolveProblem, j: usize, a: f64) -> Self {
        let (l, u) = products(a, pp.col_lower[j], pp.col_upper[j]);
        // Preserve exact zero contributions and integral unit bounds. These
        // are common in linking rows, where one ulp can hide a redundancy.
        let (lb, ub) = if a > 0. {
            (pp.col_lower[j], pp.col_upper[j])
        } else {
            (pp.col_upper[j], pp.col_lower[j])
        };
        if !l.is_finite() {
            self.neg += 1
        } else if lb != 0. {
            self.lo = add_outward::<true>(
                self.lo,
                if exact_product(a, lb) {
                    l
                } else {
                    l.next_down()
                },
            );
        }
        if !u.is_finite() {
            self.pos += 1
        } else if ub != 0. {
            self.hi =
                add_outward::<false>(self.hi, if exact_product(a, ub) { u } else { u.next_up() });
        }
        self
    }
    fn merge(self, b: Self) -> Self {
        Self {
            lo: add_outward::<true>(self.lo, b.lo),
            hi: add_outward::<false>(self.hi, b.hi),
            neg: self.neg + b.neg,
            pos: self.pos + b.pos,
        }
    }
}
#[derive(Debug, PartialEq)]
struct Proposal {
    col: usize,
    row: usize,
    lower: bool,
    value: f64,
}
fn accumulate(pp: &PresolveProblem, i: usize) -> Sum {
    let entries = &pp.row_entries[i];
    let sums = |indices: &[usize]| {
        indices.iter().fold(Sum::default(), |s, &k| {
            let e = pp.entries[k];
            if pp.col_deleted[e.col] || e.val == 0. {
                s
            } else {
                s.add(pp, e.col, e.val)
            }
        })
    };
    // Collect in logical order. A scheduler-dependent floating reduction
    // would make near ties vary with the number of available cores.
    if enabled(pp) && entries.len() >= 8192 {
        entries
            .par_chunks(2048)
            .map(sums)
            .collect::<Vec<_>>()
            .into_iter()
            .fold(Sum::default(), Sum::merge)
    } else {
        sums(entries)
    }
}
pub(super) fn activity(pp: &PresolveProblem, i: usize) -> (f64, f64) {
    let sum = accumulate(pp, i);
    (
        if sum.neg > 0 || !sum.lo.is_finite() {
            f64::NEG_INFINITY
        } else {
            sum.lo
        },
        if sum.pos > 0 || !sum.hi.is_finite() {
            f64::INFINITY
        } else {
            sum.hi
        },
    )
}

fn inspect(
    pp: &PresolveProblem,
    i: usize,
    tight: bool,
    out: &mut Vec<Proposal>,
    activities: &mut Vec<(usize, f64, f64)>,
) -> Result<(), PresolveError> {
    if pp.row_deleted[i] || pp.row_nnz(i) == 0 {
        return Ok(());
    }
    let sum = accumulate(pp, i);
    if !sum.lo.is_finite() || !sum.hi.is_finite() {
        return Ok(());
    }
    let (rl, ru) = (pp.row_lower[i], pp.row_upper[i]);
    if (sum.neg == 0 && sum.lo > ru + BOUND_TOL) || (sum.pos == 0 && sum.hi < rl - BOUND_TOL) {
        return Err(PresolveError::Infeasible);
    }
    if !tight {
        let lo = if sum.neg > 0 {
            f64::NEG_INFINITY
        } else {
            sum.lo
        };
        let hi = if sum.pos > 0 { f64::INFINITY } else { sum.hi };
        activities.push((i, lo, hi));
        return Ok(());
    }
    if sum.neg > 1 && sum.pos > 1 {
        return Ok(());
    }
    for (j, a) in pp.row_iter(i) {
        if !a.is_finite() || a == 0. {
            continue;
        }
        let (l, h) = (pp.col_lower[j], pp.col_upper[j]);
        let (lo, hi) = products(a, l, h);
        let mut offer = |lower: bool, mut v: f64| {
            if a.abs() != 1. {
                v = if lower { v.next_down() } else { v.next_up() };
            }
            if !v.is_finite() {
                return;
            }
            if pp.integrality[j] != xepa_core::Integrality::Continuous && v.abs() < 1e12 {
                v = if lower {
                    (v - 1e-6).ceil()
                } else {
                    (v + 1e-6).floor()
                }
            }
            if (lower && v > l + BOUND_TOL) || (!lower && v < h - BOUND_TOL) {
                out.push(Proposal {
                    col: j,
                    row: i,
                    lower,
                    value: v,
                })
            }
        };
        if ru.is_finite() && sum.neg == usize::from(!lo.is_finite()) {
            let rest = if lo.is_finite() {
                let term = if exact_product(a, if a > 0. { l } else { h }) {
                    lo
                } else {
                    lo.next_up()
                };
                add_outward::<true>(sum.lo, -term)
            } else {
                sum.lo
            };
            offer(a < 0., add_outward::<false>(ru, -rest) / a);
        }
        if rl.is_finite() && sum.pos == usize::from(!hi.is_finite()) {
            let rest = if hi.is_finite() {
                let term = if exact_product(a, if a > 0. { h } else { l }) {
                    hi
                } else {
                    hi.next_down()
                };
                add_outward::<false>(sum.hi, -term)
            } else {
                sum.hi
            };
            offer(a > 0., add_outward::<true>(rl, -rest) / a);
        }
    }
    Ok(())
}
fn apply(
    pp: &mut PresolveProblem,
    stack: &mut Vec<PostsolveStep>,
    q: Proposal,
) -> Result<(), PresolveError> {
    let j = q.col;
    let (old_lower, old_upper) = (pp.col_lower[j], pp.col_upper[j]);
    if q.lower {
        pp.col_lower[j] = q.value
    } else {
        pp.col_upper[j] = q.value
    }
    if pp.col_lower[j] > pp.col_upper[j] + BOUND_TOL {
        return Err(PresolveError::Infeasible);
    }
    stack.push(PostsolveStep::BoundTightened {
        row: q.row,
        col: j,
        old_lower,
        old_upper,
    });
    pp.bounds_changed(j);
    Ok(())
}

/// Single-worker propagation commits after each entire row. No bound is
/// subtracted from a total computed using a different version of the box.
pub(super) fn serial(
    pp: &mut PresolveProblem,
    stack: &mut Vec<PostsolveStep>,
    pending: Vec<usize>,
) -> Result<usize, PresolveError> {
    let mut proposals = Vec::new();
    let mut count = 0;
    for (index, i) in pending.into_iter().enumerate() {
        pp.check_time(index)?;
        if let Some(dirty) = &mut pp.dirty {
            dirty.queued[i] = false;
        }
        inspect(pp, i, true, &mut proposals, &mut Vec::new())?;
        count += proposals.len();
        for q in proposals.drain(..) {
            apply(pp, stack, q)?;
        }
    }
    Ok(count)
}
pub(super) fn enabled(pp: &PresolveProblem) -> bool {
    pp.workers > 1
}
pub(super) fn round(
    pp: &mut PresolveProblem,
    stack: &mut Vec<PostsolveStep>,
    mut ids: Vec<usize>,
    tight: bool,
) -> Result<usize, PresolveError> {
    pp.check_time(0)?;
    let parent = xepa_core::execution::token();
    let compute = || {
        let mut packets = Vec::new();
        // Separate unusually long rows before chunking the bulk work.
        let split = ids.partition_point(|&i| pp.row_entries[i].len() >= 2048);
        for (bucket, width) in [(&ids[..split], 1), (&ids[split..], 256)] {
            let part: Result<Vec<_>, PresolveError> = bucket
                .par_chunks(width)
                .map(|rows| {
                    let mut v = vec![];
                    let mut d = vec![];
                    if parent
                        .as_ref()
                        .is_some_and(|s| s.load(std::sync::atomic::Ordering::Relaxed))
                    {
                        return Err(PresolveError::TimeLimit);
                    }
                    pp.check_time(0)?;
                    for &i in rows {
                        inspect(pp, i, tight, &mut v, &mut d)?;
                    }
                    Ok((v, d))
                })
                .collect();
            packets.extend(part?);
        }
        Ok::<_, PresolveError>(packets)
    };
    let parts = compute()?;
    pp.check_time(0)?;
    if tight && let Some(d) = &mut pp.dirty {
        for i in ids.drain(..) {
            d.queued[i] = false;
        }
    }
    let mut count = 0;
    if tight {
        let mut v: Vec<_> = parts.into_iter().flat_map(|(v, _)| v).collect();
        v.sort_unstable_by(|a, b| {
            (a.col, a.lower)
                .cmp(&(b.col, b.lower))
                .then_with(|| {
                    if a.lower {
                        b.value.total_cmp(&a.value)
                    } else {
                        a.value.total_cmp(&b.value)
                    }
                })
                .then(a.row.cmp(&b.row))
        });
        v.dedup_by_key(|q| (q.col, q.lower));
        for (idx, q) in v.into_iter().enumerate() {
            pp.check_time(idx)?;
            apply(pp, stack, q)?;
            count += 1;
        }
    } else {
        // Reuse the same conservative values in forcing_rows. The dirty
        // mechanism invalidates these whenever bounds or coefficients change.
        let mut removed = Vec::new();
        for (_, chunk) in parts {
            for (row, lo, hi) in chunk {
                if let Some(cache) = pp.activities.get_mut(row) {
                    *cache = (lo, hi);
                }
                if lo >= pp.row_lower[row] && hi <= pp.row_upper[row] {
                    removed.push(row);
                }
            }
        }
        removed.sort_unstable();
        for (idx, row) in removed.into_iter().enumerate() {
            pp.check_time(idx)?;
            stack.push(PostsolveStep::RedundantRow { row });
            pp.delete_row(row);
            count += 1;
        }
    }
    Ok(count)
}
pub(super) fn bucket(pp: &PresolveProblem, rows: &mut [usize]) {
    let mut k = 0;
    for i in 0..rows.len() {
        if pp.row_entries[rows[i]].len() >= 2048 {
            rows.swap(k, i);
            k += 1;
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn signed_infinite_and_repeated_proposals() {
        let p=LpProblem::from_owned_mps(xepa_core::mps::parse_mps_str("NAME m\nROWS\n N obj\n G a\n L b\n G c\n L d\nCOLUMNS\n x a -2 b 2\n x c 1 d -2\n y a 1 b 1\nRHS\n r a -4 b 6\n r c -3 d 2\nBOUNDS\n FR b x\n UP b y 1\nENDATA\n").unwrap());
        for workers in [1, 2, 4] {
            xepa_core::execution::run(workers, || {
                let mut pp = PresolveProblem::from_lp(&p);
                pp.workers = workers;
                let mut stack = vec![];
                assert_eq!(
                    round(&mut pp, &mut stack, vec![3, 2, 1, 0], true).unwrap(),
                    2
                );
                assert!(pp.col_lower[0] <= -1. && pp.col_lower[0] > -1.000001);
                assert!(pp.col_upper[0] >= 2.5 && pp.col_upper[0] < 2.500001);
                assert_eq!(
                    round(&mut pp, &mut stack, vec![0, 1, 2, 3], false).unwrap(),
                    1
                );
            })
            .unwrap();
        }
    }
}

/// Remove redundant continuous bounds before crossing over. Restore the
/// prior box provisionally and replay every surviving row on this weaker
/// domain. Each implication uses only surviving rows and previously proved sides.
pub(super) fn unbox(pp: &mut PresolveProblem, steps: &[PostsolveStep]) -> usize {
    if !steps
        .iter()
        .any(|s| matches!(s, PostsolveStep::BoundTightened { .. }))
    {
        return 0;
    }
    let mut saved = Vec::new();
    let mut seen = vec![false; pp.ncols];
    for step in steps {
        let PostsolveStep::BoundTightened {
            col: j,
            old_lower,
            old_upper,
            ..
        } = *step
        else {
            continue;
        };
        if pp.col_deleted[j] || pp.col_lower[j] >= pp.col_upper[j] || seen[j] {
            continue;
        }
        let (l, u) = (pp.col_lower[j], pp.col_upper[j]);
        if old_lower < l || old_upper > u {
            seen[j] = true;
            saved.push((j, l, u));
            pp.col_lower[j] = l.min(old_lower);
            pp.col_upper[j] = u.max(old_upper);
        }
    }
    if saved.is_empty() {
        return 0;
    }
    // Replay in row order, revisiting rows whose proof needed
    // another bound. The original tightened box is only a stopping target.
    let base: Vec<_> = saved
        .iter()
        .map(|&(j, _, _)| (pp.col_lower[j], pp.col_upper[j]))
        .collect();
    let mut out = Vec::new();
    let mut activities = Vec::new();
    'round: for _ in 0..8 {
        let mut edits = 0;
        for i in 0..pp.nrows {
            if pp.check_time(i).is_err() || inspect(pp, i, true, &mut out, &mut activities).is_err()
            {
                break 'round;
            }
            for q in out.drain(..) {
                if !seen[q.col] {
                    continue;
                }
                if q.lower {
                    pp.col_lower[q.col] = q.value;
                } else {
                    pp.col_upper[q.col] = q.value;
                }
                edits += 1;
            }
        }
        if edits == 0 {
            break;
        }
    }
    let mut removed = 0;
    for ((j, l, u), (lo, hi)) in saved.into_iter().zip(base) {
        pp.col_lower[j] = if pp.col_lower[j] >= l { lo } else { l };
        pp.col_upper[j] = if pp.col_upper[j] <= u { hi } else { u };
        removed += usize::from(pp.col_lower[j] < l) + usize::from(pp.col_upper[j] > u);
    }
    removed
}

#[test]
fn crossover_replays_implications_without_using_circular_proofs() {
    // x <= y <= z, x >= y. Dropping both upper sides is safe only when
    // the independent z cap survives. The row order requires two rounds.
    let inf = f64::INFINITY;
    let p = crate::tests::make_lp(
        3,
        3,
        &[
            (0, 0, 1.),
            (0, 1, -1.),
            (1, 1, 1.),
            (1, 0, -1.),
            (2, 1, 1.),
            (2, 2, -1.),
        ],
        vec![0.; 3],
        vec![0.; 3],
        vec![4.; 3],
        vec![-inf; 3],
        vec![0.; 3],
    );
    let steps: Vec<_> = (0..2)
        .map(|col| PostsolveStep::BoundTightened {
            col,
            row: col,
            old_lower: 0.,
            old_upper: inf,
        })
        .collect();
    let mut pp = PresolveProblem::from_lp(&p);
    assert_eq!(unbox(&mut pp, &steps), 2);
    assert_eq!(pp.col_upper, vec![inf, inf, 4.]);
    let mut pp = PresolveProblem::from_lp(&p);
    pp.delete_row(2);
    assert_eq!(unbox(&mut pp, &steps), 0);
    assert_eq!(pp.col_upper, vec![4.; 3]);
}
