//! Local search from a feasible point. Permit temporary violations to
//! cross an equality or a saturated packing constraint. Only independently
//! checked improvements can leave this private copy of the model.
use super::{Instant, Integrality, LpProblem, compute_objective, is_integer_feasible};

fn draw(rng: &mut u64, n: usize) -> usize {
    *rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
    ((*rng >> 32) as usize) % n
}

pub(super) fn improve(
    p: &LpProblem,
    a: &xepa_core::CsrMatrix,
    seed: &[f64],
    deadline: Instant,
) -> Option<Vec<f64>> {
    if Instant::now() >= deadline
        || seed.len() != p.num_cols
        || p.sense != xepa_core::ObjSense::Minimize
    {
        return None;
    }
    let movable: Vec<_> = (0..p.num_cols)
        .filter(|&j| p.cost[j] != 0. && p.col_lower[j] < p.col_upper[j])
        .collect();
    if movable.is_empty() {
        return None;
    }
    // Normalize the gain by a typical nonzero cost and each row by
    // its largest coefficient, so a change of units cannot dominate.
    let mut costs: Vec<_> = movable.iter().map(|&j| p.cost[j].abs()).collect();
    let mid = costs.len() / 2;
    let scale = (*costs.select_nth_unstable_by(mid, f64::total_cmp).1).max(1e-9);

    let error = |i: usize, v: f64| (v - p.row_upper[i]).max(p.row_lower[i] - v).max(0.);
    let mut weights: Vec<_> = (0..p.num_rows)
        .map(|i| {
            1. / a
                .row_slice(i)
                .1
                .iter()
                .fold(1e-10f64, |r, v| r.max(v.abs()))
        })
        .collect();
    let mut x = seed.to_vec();
    let mut best = None;
    let mut value = compute_objective(p, seed);
    let mut act = vec![0.; p.num_rows];
    let mut pos = vec![usize::MAX; p.num_rows];
    let mut bad = Vec::new();
    let mut tabu = vec![0; p.num_cols];
    let mut rng = 13;
    let mut restart = 0;
    let mut work = 0;
    for step in 0..200_000 {
        if Instant::now() >= deadline {
            break;
        }
        if step >= restart {
            x.copy_from_slice(best.as_deref().unwrap_or(seed));
            p.a_matrix.matvec(&x, &mut act);
            for i in bad.drain(..) {
                pos[i] = usize::MAX;
            }
            for (i, &v) in act.iter().enumerate() {
                if error(i, v) > 1e-7 {
                    pos[i] = bad.len();
                    bad.push(i);
                }
            }
            restart = step + 64 + draw(&mut rng, 384);
        }
        let mut choice = None;
        let mut score = f64::NEG_INFINITY;
        let mut violation_gain = 0.;
        // Vary the value of objective gain relative to repairing a row.
        // A short tabu interval discourages undoing the previous move.
        let penalty = [0.04, 0.2, 0.8, 0.01][(step / 512) % 4];
        let broken = if bad.is_empty() {
            None
        } else {
            Some(bad[draw(&mut rng, bad.len())])
        };
        let (indices, vs) = if let Some(i) = broken {
            a.row_slice(i)
        } else {
            (movable.as_slice(), &[][..])
        };
        if indices.is_empty() {
            return best;
        }
        let start = draw(&mut rng, indices.len());
        for u in 0..indices.len().min(96) {
            let idx = (u + start) % indices.len();
            let j = indices[idx];
            let integer = p.integrality[j] != Integrality::Continuous;
            let mut d = if let Some(i) = broken {
                if vs[idx] == 0. {
                    continue;
                }
                let want = if act[i] < p.row_lower[i] {
                    p.row_lower[i]
                } else {
                    p.row_upper[i]
                };
                (want - act[i]) / vs[idx]
            } else {
                -p.cost[j].signum()
            };
            if integer {
                d = if d > 0. { d.ceil() } else { d.floor() };
            }
            let z = (x[j] + d).max(p.col_lower[j]).min(p.col_upper[j]);
            let z = if integer { z.round() } else { z };
            d = z - x[j];
            if d.abs() < 1e-10
                || !z.is_finite()
                || z < p.col_lower[j] - 1e-8
                || z > p.col_upper[j] + 1e-8
            {
                continue;
            }
            let (rs, cs) = p.a_matrix.col_slice(j);
            work += rs.len();
            if work > 4096 {
                work = 0;
                if Instant::now() >= deadline {
                    return best;
                }
            }
            let mut gain = 0.;
            for (&i, &c) in rs.iter().zip(cs) {
                gain += weights[i] * (error(i, act[i]) - error(i, d.mul_add(c, act[i])));
            }
            let profit = (-d * p.cost[j] / scale).clamp(-5., 5.);
            let merit = gain + penalty * profit - if tabu[j] > step { 100. } else { 0. };
            if merit > score + 1e-10 {
                choice = Some((j, z));
                score = merit;
                violation_gain = gain;
            }
        }
        if let Some(i) = broken
            && violation_gain <= 1e-10
        {
            weights[i] = (weights[i] * 1.08).min(1e9);
        }
        let Some((j, z)) = choice else {
            restart = step;
            continue;
        };
        tabu[j] = step + 3 + draw(&mut rng, 7);
        let (rs, cs) = p.a_matrix.col_slice(j);
        for (&i, &c) in rs.iter().zip(cs) {
            act[i] = (z - x[j]).mul_add(c, act[i]);
            if error(i, act[i]) > 1e-7 {
                if pos[i] == usize::MAX {
                    pos[i] = bad.len();
                    bad.push(i);
                }
            } else if pos[i] != usize::MAX {
                let old = pos[i];
                bad.swap_remove(old);
                pos[i] = usize::MAX;
                if old < bad.len() {
                    pos[bad[old]] = old;
                }
            }
        }
        x[j] = z;
        if bad.is_empty() {
            let cost = compute_objective(p, &x);
            if cost < value - 1e-8 && is_integer_feasible(p, &x) {
                value = cost;
                best = Some(x.clone());
            }
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exchanges_across_an_equality_and_respects_deadline() {
        let mut p=LpProblem::from_parsed_mps(&xepa_core::mps::parse_mps_str("NAME test\nROWS\n N obj\n E balance\nCOLUMNS\n x obj 8 balance 1\n y obj 1 balance 1\nRHS\n rhs balance 1\nBOUNDS\n BV b x\n BV b y\nENDATA\n").unwrap());
        let seed = [1., 0.];
        assert!(improve(&p, &p.a_matrix.to_csr(), &seed, Instant::now()).is_none());
        let end = || Instant::now() + std::time::Duration::from_millis(100);
        let v = improve(&p, &p.a_matrix.to_csr(), &seed, end()).unwrap();
        assert_eq!(v, [0., 1.]);
        assert!(is_integer_feasible(&p, &v));
        p.col_upper[1] = 0.;
        assert!(improve(&p, &p.a_matrix.to_csr(), &seed, end()).is_none());
        assert_eq!(seed, [1., 0.]);
    }
}
