//! Repair a sparse set of violated rows without constructing a second
//! orientation of a large matrix. The search never implies a bound.
use super::{Instant, Integrality, LpProblem};
use crate::ObjSense;
use crate::heuristics::valid_incumbent;

fn stopped(end: Instant) -> bool {
    Instant::now() >= end || xepa_core::execution::cancelled()
}

fn residual(p: &LpProblem, i: usize, v: f64) -> f64 {
    v.max(p.row_lower[i]).min(p.row_upper[i]) - v
}

struct Point<'a> {
    p: &'a LpProblem,
    x: Vec<f64>,
    activity: Vec<f64>,
}

impl Point<'_> {
    // Clip by both the box and every incident row. An infeasible side
    // admits movement towards the interval but never further away.
    fn advance(&mut self, j: usize, delta: f64) {
        let p = self.p;
        let direction = delta.signum();
        let mut step = delta.abs().min(if delta > 0. {
            p.col_upper[j] - self.x[j]
        } else {
            self.x[j] - p.col_lower[j]
        });
        let (rows, values) = p.a_matrix.col_slice(j);
        for (&i, &a) in rows.iter().zip(values) {
            let v = a * direction;
            if v > 0. {
                step = step.min((p.row_upper[i] - self.activity[i]) / v);
            } else if v < 0. {
                step = step.min((p.row_lower[i] - self.activity[i]) / v);
            }
            if step <= 0. {
                return;
            }
        }
        if p.integrality[j] != Integrality::Continuous {
            step = step.floor();
        }
        if step <= 0. || !step.is_finite() {
            return;
        }
        let change = step * direction;
        self.x[j] += change;
        for (&i, &a) in rows.iter().zip(values) {
            self.activity[i] = change.mul_add(a, self.activity[i]);
        }
    }

    // Charge a blocked move to each row that prevents it. These prices
    // are used only for ordering moves, never to tighten a domain.
    fn prices(&self, gain: &[f64], end: Instant) -> Option<Vec<f64>> {
        let p = self.p;
        let mut reward = vec![0.; p.num_rows];
        for (j, &value) in gain.iter().enumerate() {
            if j % 2048 == 0 && stopped(end) {
                return None;
            }
            if value == 0.
                || !value.is_finite()
                || (value > 0. && self.x[j] >= p.col_upper[j])
                || (value < 0. && self.x[j] <= p.col_lower[j])
            {
                continue;
            }
            let (rows, values) = p.a_matrix.col_slice(j);
            for (&i, &a) in rows.iter().zip(values) {
                if (a * value > 0. && self.activity[i] >= p.row_upper[i] - 1e-8)
                    || (a * value < 0. && self.activity[i] <= p.row_lower[i] + 1e-8)
                {
                    reward[i] -= value / a;
                }
            }
        }
        Some(reward)
    }

    fn benefit(&self, j: usize, reward: &[f64]) -> f64 {
        let (rows, values) = self.p.a_matrix.col_slice(j);
        rows.iter().zip(values).map(|(&i, &a)| reward[i] * a).sum()
    }

    fn fill(&mut self, bad: &[(usize, Vec<(usize, f64)>)], end: Instant) -> bool {
        for (i, row) in bad {
            for (index, &(j, a)) in row.iter().enumerate() {
                if index % 128 == 0 && stopped(end) {
                    return false;
                }
                let need = residual(self.p, *i, self.activity[*i]);
                if need.abs() <= 1e-8 {
                    break;
                }
                let mut change = need / a;
                if self.p.integrality[j] != Integrality::Continuous {
                    change = change.abs().ceil().copysign(change);
                }
                self.advance(j, change);
            }
            if residual(self.p, *i, self.activity[*i]).abs() > 1e-8 {
                return false;
            }
        }
        valid_incumbent(self.p, &self.x)
    }
}

pub(super) fn repair(p: &LpProblem, x: Vec<f64>, end: Instant) -> Option<Vec<f64>> {
    if stopped(end) {
        return None;
    }
    let mut activity = vec![0.; p.num_rows];
    p.a_matrix.matvec(&x, &mut activity);
    let mut bad = Vec::new();
    let mut slot = vec![usize::MAX; p.num_rows];
    for (i, &v) in activity.iter().enumerate() {
        if residual(p, i, v).abs() > 1e-8 {
            if bad.len() >= 4096 {
                return None;
            }
            slot[i] = bad.len();
            bad.push((i, Vec::new()));
        }
    }
    if bad.is_empty() {
        return valid_incumbent(p, &x).then_some(x);
    }
    let mut stored = 0;
    for j in 0..p.num_cols {
        if j % 1024 == 0 && stopped(end) {
            return None;
        }
        let (rows, values) = p.a_matrix.col_slice(j);
        for (&i, &a) in rows.iter().zip(values) {
            if slot[i] != usize::MAX && a != 0. {
                if stored == 131_072 {
                    return None;
                }
                bad[slot[i]].1.push((j, a));
                stored += 1;
            }
        }
    }
    let sense = if p.sense == ObjSense::Minimize {
        -1.
    } else {
        1.
    };
    let mut point = Point { p, x, activity };
    bad.sort_by_key(|(_, row)| row.len());
    let base = point.x.clone();
    let activity = point.activity.clone();
    let mut best = None;
    let mut value = f64::NEG_INFINITY;
    let mut random = 12345u64;
    let mut gain: Vec<_> = p.cost.iter().map(|c| sense * c).collect();
    // Project costs back through a layer of zero-cost support columns.
    // Each such move can create slack for several blocked objective moves.
    let price = point.prices(&gain, end)?;
    for (j, g) in gain.iter_mut().enumerate() {
        if j % 1024 == 0 && stopped(end) {
            return None;
        }
        if *g == 0. {
            *g = point.benefit(j, &price);
        } else {
            *g = 0.;
        }
    }
    let secondary = point.prices(&gain, end)?;
    // A high-degree column may occur in many deficient rows. Score it
    // only once, keeping the total number of column reads linear.
    let mut scores = vec![None; p.num_cols];
    for (i, row) in &mut bad {
        let need = residual(p, *i, activity[*i]);
        for &(j, _) in row.iter() {
            scores[j]
                .get_or_insert_with(|| sense * p.cost[j] + gain[j] + point.benefit(j, &secondary));
        }
        let score = |&(j, a): &(usize, f64)| scores[j].unwrap_or_default() * need / a;
        row.sort_by(|a, b| score(b).total_cmp(&score(a)));
        if stopped(end) {
            return None;
        }
    }
    drop(scores);
    for pass in 0..8 {
        if stopped(end) {
            break;
        }
        if pass != 0 {
            point.x.copy_from_slice(&base);
            point.activity.copy_from_slice(&activity);
            for (_, row) in &mut bad {
                let span = if pass % 2 == 0 {
                    row.len()
                } else {
                    row.len().min(32)
                };
                for k in (1..span).rev() {
                    random = random.wrapping_mul(6364136223846793005).wrapping_add(1);
                    row.swap(k, ((random >> 16) as usize) % (k + 1));
                }
            }
        }
        if !point.fill(&bad, end) {
            continue;
        }
        let initial = sense * crate::compute_objective(p, &point.x);
        if initial > value {
            value = initial;
            best = Some(point.x.clone());
        }
        for (j, &v) in gain.iter().enumerate() {
            if j % 1024 == 0 && stopped(end) {
                return best;
            }
            if v != 0. && v.is_finite() {
                point.advance(j, f64::INFINITY.copysign(v));
            }
        }
        let improved = crate::polish_start::improve(p, point.x.clone(), end);
        let obj = sense * crate::compute_objective(p, &improved);
        if obj > value && valid_incumbent(p, &improved) {
            best = Some(improved);
            value = obj;
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn support_moves_unlock_the_objective_without_violating_capacity() {
        // Either switch satisfies demand. Only x unlocks the free relay
        // variable z, which makes a positive value of t possible.
        let mut p = LpProblem::from_parsed_mps(&xepa_core::mps::parse_mps_str(
            "NAME  switches\nROWS\n N obj\n E pick\n L gate\n L serve\nCOLUMNS\n y pick 1\n x pick 1 gate -1\n z gate 1 serve -2\n t obj -1 serve 1\nRHS\n rhs pick 1\nBOUNDS\n UP b y 1\n UP b x 1\n UP b z 1\nENDATA\n",
        ).unwrap());
        p.integrality[..3].fill(Integrality::Binary);
        for sense in [ObjSense::Minimize, ObjSense::Maximize] {
            p.sense = sense;
            p.cost[3] = if sense == ObjSense::Minimize { -1. } else { 1. };
            let end = Instant::now() + Duration::from_secs(1);
            let seed = repair(&p, vec![0.; 4], end).unwrap();
            assert_eq!(seed, [0., 1., 1., 2.]);
            assert!(valid_incumbent(&p, &seed));
        }
        assert!(repair(&p, vec![0.; 4], Instant::now()).is_none());
        p.col_upper[0] = 0.;
        p.col_upper[1] = 0.;
        assert!(repair(&p, vec![0.; 4], Instant::now() + Duration::from_secs(1)).is_none());
    }

    #[test]
    fn signed_integer_repairs_clip_to_other_rows_and_reject_fractional_equalities() {
        let mut p=LpProblem::from_parsed_mps(&xepa_core::mps::parse_mps_str(
            "NAME  negative\nROWS\n N obj\n E sum\n G limit\nCOLUMNS\n a sum 1 limit 1\n b sum -1\nRHS\n rhs sum -3 limit -1\nBOUNDS\n LO b a -4\n UP b a 0\n UP b b 2\nENDATA\n",
        ).unwrap());
        p.integrality.fill(Integrality::Integer);
        let end = Instant::now() + Duration::from_secs(1);
        assert_eq!(repair(&p, vec![0.; 2], end).unwrap(), [-1., 2.]);
        p.row_upper[0] = -2.5;
        p.row_lower[0] = -2.5;
        assert!(repair(&p, vec![0.; 2], end).is_none());
    }
}
