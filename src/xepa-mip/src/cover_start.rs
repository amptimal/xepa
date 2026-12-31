//! Primal construction for binary covering problems with at-most-one rows.
//! This routine never alters the formulation or provides a dual bound.
use super::{Instant, Integrality, LpProblem, ObjSense, compute_objective, is_integer_feasible};

fn sample(state: &mut u64) -> usize {
    *state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
    (*state >> 32) as usize
}

// Construct a cover subject to disjointness constraints, scoring options
// by their service to scarce requirements and their root relaxation value.
pub(super) fn construct(p: &LpProblem, g: &[f64], end: Instant) -> Option<Vec<f64>> {
    if p.num_cols != g.len()
        || p.sense != ObjSense::Minimize
        || g.iter().any(|z| !z.is_finite())
        || p.num_cols > 50000
        || p.num_rows > 20000
        || p.a_matrix.values.len() > 650000
        || Instant::now() >= end
    {
        return None;
    }
    let mut obj = None;
    for j in 0..p.num_cols {
        if p.integrality[j] == Integrality::Continuous {
            let (rs, cs) = p.a_matrix.col_slice(j);
            if obj.is_some()
                || rs.len() != 1
                || cs[0] == 0.
                || p.row_lower[rs[0]] != p.row_upper[rs[0]]
            {
                return None;
            }
            obj = Some((j, rs[0], cs[0]));
        } else if p.col_lower[j] != 0. || p.col_upper[j] != 1. {
            return None;
        }
    }
    // Complete the singleton objective equation after all binary moves.
    // Its row may have mixed signs. It is never a demand or a conflict.
    let a = p.a_matrix.to_csr();
    let mut cost = p.cost.clone();
    let mut is_cap = vec![false; p.num_rows];
    let mut needs = vec![];
    let mut price = vec![0.; p.num_rows];
    for i in 0..p.num_rows {
        let (js, cs) = a.row_slice(i);
        if let Some((v, r, d)) = obj
            && i == r
        {
            for (&j, &c) in js.iter().zip(cs) {
                cost[j] -= p.cost[v] * c / d
            }
        } else if p.row_lower[i] <= 0. && p.row_upper[i] == 1. && cs.iter().all(|&c| c == 1.) {
            is_cap[i] = true;
        } else if p.row_lower[i] > 0.
            && p.row_upper[i] == f64::INFINITY
            && cs.iter().all(|&c| c > 0.)
        {
            needs.push(i);
            price[i] = 1. / (js.len() as f64).sqrt();
        } else {
            return None;
        }
    }
    if needs.is_empty() || !is_cap.contains(&true) {
        return None;
    }
    // Order short demand rows first to cut off counting as soon as a row
    // cannot be the most constrained one.
    needs.sort_by_key(|&i| a.row_slice(i).0.len());
    let mut rng = 59137u64;
    let mut best = f64::INFINITY;
    let mut point = None;
    let mut selected = vec![];
    let mut blocked = vec![false; p.num_cols];
    let mut need = p.row_lower.clone();
    let mut priority = vec![0.; p.num_cols];
    for pass in 0..256 {
        if Instant::now() >= end {
            break;
        }
        blocked.fill(false);
        selected.clear();
        need.copy_from_slice(&p.row_lower);
        let strength = [0., 1., 5., 16., 30.][pass % 5];
        for j in 0..p.num_cols {
            let noise = (sample(&mut rng) % 1024) as f64 / 1024.;
            priority[j] = (1. + noise * if pass % 2 == 0 { 0.25 } else { 1.5 })
                * (1. + strength * g[j].clamp(0., 1.))
                / cost[j].max(1e-8);
        }
        // Select a column for the demand with the fewest legal choices.
        // Favor columns that simultaneously cover other unsatisfied rows.
        loop {
            if Instant::now() >= end {
                return point;
            }
            let mut least = usize::MAX;
            let mut row = None;
            for &i in &needs {
                if need[i] <= 1e-7 {
                    continue;
                }
                let mut n = 0;
                for &j in a.row_slice(i).0 {
                    if !blocked[j] {
                        n += 1;
                        if n >= least {
                            break;
                        }
                    }
                }
                if n < least {
                    least = n;
                    row = Some(i)
                }
            }
            let Some(i) = row else {
                // Remove redundant columns, starting with the most expensive.
                selected.sort_unstable_by(|&j: &usize, &k: &usize| cost[k].total_cmp(&cost[j]));
                let mut x = vec![0.; p.num_cols];
                for &j in &selected {
                    let (rs, cs) = p.a_matrix.col_slice(j);
                    if rs
                        .iter()
                        .zip(cs)
                        .all(|(&r, &c)| price[r] == 0. || need[r] + c <= 1e-7)
                    {
                        for (&r, &c) in rs.iter().zip(cs) {
                            need[r] += c
                        }
                    } else {
                        x[j] = 1.
                    }
                }
                if let Some((v, r, d)) = obj {
                    x[v] = need[r] / d;
                }
                let value = compute_objective(p, &x);
                if value.is_finite() && value < best && is_integer_feasible(p, &x) {
                    point = Some(x);
                    best = value
                }
                break;
            };
            if least == 0 {
                price[i] *= 1.05;
                break;
            }
            let mut chosen = None;
            let mut score = 0.;
            for &j in a.row_slice(i).0 {
                if blocked[j] {
                    continue;
                }
                let (rs, cs) = p.a_matrix.col_slice(j);
                let gain = rs
                    .iter()
                    .zip(cs)
                    .map(|(&r, &c)| price[r] * c.min(need[r].max(0.)))
                    .sum::<f64>()
                    * priority[j];
                if gain > score {
                    score = gain;
                    chosen = Some(j)
                }
            }
            let Some(j) = chosen else { break };
            blocked[j] = true;
            selected.push(j);
            let (rs, cs) = p.a_matrix.col_slice(j);
            for (&r, &c) in rs.iter().zip(cs) {
                need[r] -= c;
                if is_cap[r] {
                    for &k in a.row_slice(r).0 {
                        blocked[k] = true
                    }
                }
            }
        }
    }
    point
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn model() -> LpProblem {
        LpProblem::from_owned_mps(xepa_core::mps::parse_mps_str(
            "NAME cover\nROWS\n N obj\n E cost\n G service\n G staff\n L exclusive\nCOLUMNS\n v obj 1 cost 2\n x cost -6 service 2\n x exclusive 1\n y cost -2 staff 1\n y exclusive 1\n z cost -8 service 2\n z staff 1\nRHS\n rhs service 2 staff 1\n rhs cost 4 exclusive 1\nBOUNDS\n FR b v\n BV b x\n BV b y\n BV b z\nENDATA\n").unwrap())
    }

    #[test]
    fn reconstructs_signed_equality_and_respects_conflicts() {
        let p = model();
        let g = [0., 0.5, 0.5, 0.8];
        let end = Instant::now() + Duration::from_secs(2);
        let v = construct(&p, &g, end).unwrap();
        assert!(is_integer_feasible(&p, &v));
        assert_eq!(v, [6., 0., 0., 1.]);
        let mut tight = p.clone();
        tight.col_upper[0] = 5.;
        assert!(construct(&tight, &g, end).is_none());
    }

    #[test]
    fn rejects_unsupported_rows_and_invalid_guidance() {
        let mut p = model();
        let end = Instant::now() + Duration::from_secs(2);
        assert!(construct(&p, &[0.; 4], Instant::now()).is_none());
        assert!(construct(&p, &[0.; 3], end).is_none());
        assert!(construct(&p, &[f64::NAN; 4], end).is_none());
        p.row_upper[3] = 2.;
        assert!(construct(&p, &[0.; 4], end).is_none());
        p.row_upper[3] = 1.;
        p.sense = ObjSense::Maximize;
        assert!(construct(&p, &[0.; 4], end).is_none());
    }

    #[test]
    fn binary_cover_never_bypasses_a_conflict() {
        let p=LpProblem::from_owned_mps(xepa_core::mps::parse_mps_str(
            "NAME binary\nROWS\n N obj\n G demand\n L conflict\nCOLUMNS\n x obj 1 demand 1\n x conflict 1\n y obj 1 demand 1\n y conflict 1\nRHS\n rhs demand 2 conflict 1\nBOUNDS\n BV b x\n BV b y\nENDATA\n").unwrap());
        let end = Instant::now() + Duration::from_secs(2);
        assert!(construct(&p, &[1., 1.], end).is_none());
    }
}
