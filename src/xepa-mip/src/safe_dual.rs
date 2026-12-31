//! Interrupted iterates are hints, never feasibility or optimality claims.
//! Evaluate the lower support of any projected price vector against the
//! row and column boxes, in the unscaled units of the current tree model.
use super::*;

pub(super) fn box_bound(p: &LpProblem) -> Option<f64> {
    let mut v = p.offset;
    for (j, &c) in p.cost.iter().enumerate() {
        if c == 0. {
            continue;
        }
        let x = if c > 0. {
            p.col_lower[j]
        } else {
            p.col_upper[j]
        };
        if x != 0. {
            v = c.mul_add(x, v).next_down();
        }
    }
    v.is_finite().then_some(v)
}

/// A stopped root may have no usable basis, or no prices at all.
/// The sign convention is the internal minimization convention.
pub(super) fn interrupted(p: &LpProblem, prices: Option<Vec<f64>>, end: Instant) -> Option<f64> {
    if p.sense != ObjSense::Minimize || xepa_core::execution::cancelled() {
        return None;
    }
    if Instant::now() >= end || p.num_rows > 1_000_000 {
        return box_bound(p);
    }
    let prices = prices
        .filter(|v| v.len() >= p.num_rows)
        .unwrap_or_else(|| vec![0.; p.num_rows]);
    recover(p, prices, end)
}

pub fn recover(p: &LpProblem, mut y: Vec<f64>, end: Instant) -> Option<f64> {
    if p.sense != ObjSense::Minimize || y.len() < p.num_rows {
        return None;
    }
    // Appended cuts need no multipliers. Only keep original row prices.
    y.truncate(p.num_rows);
    for (i, v) in y.iter_mut().enumerate() {
        if !v.is_finite()
            || *v > 0. && !p.row_lower[i].is_finite()
            || *v < 0. && !p.row_upper[i].is_finite()
        {
            *v = 0.;
        }
    }
    let mut best = box_bound(p).unwrap_or(f64::NEG_INFINITY);
    if Instant::now() < end && p.a_matrix.values.len() <= 6_000_000 {
        let eval = |v: &[f64]| relaxation::enclosed_bound(p, v, &p.col_lower, &p.col_upper);
        if let Some(v) = eval(&y) {
            best = best.max(v);
        } else if Instant::now() < end {
            // A slightly smaller step often restores dual feasibility on
            // one-sided columns with positive costs. Recheck from scratch.
            for v in &mut y {
                *v *= 1. - 1e-6;
            }
            if let Some(v) = eval(&y) {
                best = best.max(v);
            } else if p.a_matrix.values.len() <= 350_000 && Instant::now() < end {
                let (lo, hi) = relaxation::implied_box(p);
                if let Some(v) = relaxation::enclosed_bound(p, &y, &lo, &hi) {
                    best = best.max(v);
                }
            }
        }
    }
    // Leave time to recompute the outward-rounded support from scratch.
    // A trial price can improve a reported bound, never drive branching.
    let now = Instant::now();
    let left = end.saturating_duration_since(now);
    if left >= Duration::from_millis(3)
        && sweep(p, &mut y, now + left * 3 / 4)
        && Instant::now() < end
        && let Some(v) = relaxation::enclosed_bound(p, &y, &p.col_lower, &p.col_upper)
    {
        best = best.max(v);
    }
    best.is_finite().then_some(best)
}

// A coordinate step between price breakpoints changes the dual support
// linearly. For finite boxes, support drops in slope by |a|*(u-l) at
// each reduced-cost sign change. The estimates only choose a trial y.
fn sweep(p: &LpProblem, y: &mut [f64], end: Instant) -> bool {
    if Instant::now() >= end || p.num_rows > 300000 || p.a_matrix.values.len() > 2_500_000 {
        return false;
    }
    let a = p.a_matrix.to_csr();
    let mut rc = vec![0.; p.num_cols];
    p.a_matrix.matvec_transpose(y, &mut rc);
    for (r, &c) in rc.iter_mut().zip(&p.cost) {
        *r = c - *r;
    }
    let mut breaks = vec![];
    let mut changed = false;
    for pass in 0..3 {
        let mut count = 0;
        for t in 0..p.num_rows {
            if t % 128 == 0 && (Instant::now() >= end || xepa_core::execution::cancelled()) {
                return changed;
            }
            let i = if pass % 2 == 0 { t } else { p.num_rows - t - 1 };
            let (js, vs) = a.row_slice(i);
            if js.len() > 2048 || js.is_empty() {
                continue;
            }
            let mut best_step = 0.;
            let mut best_gain = 1e-8;
            for sign in [1., -1.] {
                let side = if sign > 0. {
                    p.row_lower[i]
                } else {
                    -p.row_upper[i]
                };
                // Stay on a single side of the row box.
                let limit = if sign * y[i] < 0. {
                    -sign * y[i]
                } else {
                    f64::INFINITY
                };
                let mut slope = if limit.is_finite() {
                    if sign > 0. {
                        p.row_upper[i]
                    } else {
                        -p.row_lower[i]
                    }
                } else {
                    side
                };
                if !slope.is_finite() {
                    continue;
                }
                breaks.clear();
                for (&j, &v) in js.iter().zip(vs) {
                    let a = v * sign;
                    if a == 0. {
                        continue;
                    }
                    let (l, u) = (p.col_lower[j], p.col_upper[j]);
                    if !l.is_finite() || !u.is_finite() {
                        slope = 0.;
                        break;
                    }
                    let x = if rc[j] < 0. || (rc[j] == 0. && a > 0.) {
                        u
                    } else {
                        l
                    };
                    slope -= a * x;
                    let step = rc[j] / a;
                    if step > 0. && step < limit && step.is_finite() {
                        breaks.push((step, a.abs() * (u - l)));
                    }
                }
                if slope <= 1e-10 {
                    continue;
                }
                if limit.is_finite() {
                    breaks.push((limit, f64::INFINITY));
                }
                breaks.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
                let mut last = 0.;
                let mut gain = 0.;
                for &(step, drop) in &breaks {
                    gain += (step - last) * slope;
                    if gain > best_gain && gain.is_finite() {
                        best_gain = gain;
                        best_step = sign * step;
                    }
                    slope -= drop;
                    if slope <= 1e-10 {
                        break;
                    }
                    last = step;
                }
            }
            if best_step != 0. && (y[i] + best_step).is_finite() {
                y[i] += best_step;
                for (&j, &v) in js.iter().zip(vs) {
                    rc[j] -= v * best_step;
                }
                count += 1;
                changed = true;
            }
        }
        if count == 0 {
            break;
        }
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::*;
    fn problem() -> LpProblem {
        LpProblem::from_parsed_mps(&xepa_core::mps::parse_mps_str("NAME bound\nROWS\n N obj\n G demand\nCOLUMNS\n a obj 2 demand 1\n b obj 5 demand 1\nRHS\n r demand 1\nBOUNDS\n BV b a\n BV b b\nENDATA\n").unwrap())
    }
    #[test]
    fn interrupted_root_falls_back_to_box_or_checks_a_new_price() {
        let p = problem();
        assert_eq!(interrupted(&p, Some(vec![2.]), Instant::now()), Some(0.));
        let end = Instant::now() + Duration::from_secs(1);
        for proposal in [
            None,
            Some(vec![]),
            Some(vec![f64::INFINITY]),
            Some(vec![2., 9.]),
        ] {
            let value = interrupted(&p, proposal, end).unwrap();
            assert!(value <= 2. && value >= 2. - 1e-9);
        }
    }

    #[test]
    fn recover_support_not_stopped_objective() {
        let p = problem();
        let end = Instant::now() + Duration::from_secs(2);
        let v = recover(&p, vec![2., -1e5], end).unwrap();
        assert!(v <= 2. && v > 1.99999999);
        for price in [-1e10, 0., 1.5, 3., 5., 1e15, f64::NAN, f64::INFINITY] {
            assert!(recover(&p, vec![price], end).unwrap() <= 2.);
        }
        assert!(recover(&p, vec![], end).is_none());
    }
    #[test]
    fn unbounded_support_cannot_supply_a_certificate() {
        let mut p = problem();
        p.col_upper[0] = f64::INFINITY;
        p.cost[0] = -1.;
        assert!(recover(&p, vec![0.], Instant::now() + Duration::from_secs(1)).is_none());
        p.sense = ObjSense::Maximize;
        assert!(recover(&p, vec![1.], Instant::now()).is_none());
    }

    #[test]
    fn support_improvement_checks_both_directions_and_ranges() {
        let end = Instant::now() + Duration::from_secs(2);
        let mut p = problem();
        for (a, b, c, d) in [
            (1., f64::INFINITY, 2., 5.),
            (0., 1., -4., -3.),
            (1., 1., -6., 2.),
            (0., 2., 1., -1.),
        ] {
            p.row_lower[0] = a;
            p.row_upper[0] = b;
            p.cost = vec![c, d];
            let exact = (0..4)
                .filter_map(|k| {
                    let x = (k % 2) as f64;
                    let y = (k / 2) as f64;
                    (x + y >= a && x + y <= b).then_some(c * x + d * y)
                })
                .fold(f64::INFINITY, f64::min);
            for start in [-100., 0., 100.] {
                let v = recover(&p, vec![start], end).unwrap();
                assert!(v <= exact && exact - v < 1e-7, "{v} {exact}");
            }
        }
        let mut y = [2.];
        assert!(!sweep(&p, &mut y, Instant::now()));
        assert_eq!(y, [2.]);
    }

    #[test]
    fn sweep_cannot_exclude_a_feasible_binary_solution() {
        let mut p = problem();
        let end = Instant::now() + Duration::from_secs(3);
        for i in 0..200 {
            let a = (i % 7) as f64 - 3.;
            let b = (i % 11) as f64 - 5.;
            p.a_matrix.values = vec![a, b];
            p.cost = vec![(i % 3) as f64 - 1., (i % 5) as f64 - 2.];
            p.row_lower[0] = a.min(b).min(0.);
            p.row_upper[0] = a.max(b).max(0.);
            let v = recover(&p, vec![i as f64 - 73.], end).unwrap();
            for x in [0., 1.] {
                for y in [0., 1.] {
                    let pt = [x, y];
                    if is_integer_feasible(&p, &pt) {
                        assert!(v <= compute_objective(&p, &pt));
                    }
                }
            }
        }
    }
}
