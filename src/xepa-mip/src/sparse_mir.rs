//! Minimize the weighted L1 norm of residual continuous coefficients plus
//! aggregate slack in a small neighborhood of a tight row (Xu et al., SEA
//! 2025). The auxiliary LP proposes multipliers. Only the separate integer
//! reconstruction in inequality.rs can authorize a globally valid cut.
use super::inequality::Row;
use super::*;
use std::collections::{BTreeMap, BTreeSet};
use xepa_core::{CscMatrix, CsrMatrix};
use xepa_simplex::{SimplexConfig, SimplexStatus, session::LpSession};

fn stopped(end: Instant) -> bool {
    Instant::now() >= end || xepa_core::execution::cancelled()
}

fn sign(side: usize) -> f64 {
    if side % 2 == 0 { 1. } else { -1. }
}

fn distance(p: &LpProblem, x: &[f64], j: usize) -> f64 {
    if p.integrality[j] != Integrality::Continuous {
        return 0.;
    }
    (x[j] - p.col_lower[j])
        .min(p.col_upper[j] - x[j])
        .clamp(0., 1e4)
}

// Follow opposite coefficients on interior continuous columns. A
// nonnegative combination of these sides can eliminate those columns.
fn neighborhood(p: &LpProblem, a: &CsrMatrix, x: &[f64], slack: &[f64], seed: usize) -> Vec<usize> {
    let mut sides = vec![seed];
    let mut seen = BTreeSet::new();
    let mut work = 1024usize;
    for k in 0..12 {
        let Some(&side) = sides.get(k) else { break };
        let (js, vs) = a.row_slice(side / 2);
        for (&j, &v) in js.iter().zip(vs) {
            if distance(p, x, j) <= 1e-6 || !seen.insert((j, v * sign(side) > 0.)) {
                continue;
            }
            let (is, as_) = p.a_matrix.col_slice(j);
            for (&i, &c) in is.iter().zip(as_) {
                if work == 0 || sides.len() >= 32 {
                    return sides;
                }
                work -= 1;
                let other = 2 * i + usize::from(v * sign(side) * c > 0.);
                if c != 0. && i != seed / 2 && slack[other].is_finite() && !sides.contains(&other) {
                    sides.push(other)
                }
            }
        }
    }
    sides
}

fn round(p: &LpProblem, row: &Row, x: &[f64]) -> Option<Cut> {
    let mut divisors = BTreeSet::new();
    for (&j, &a) in &row.terms {
        if p.integrality[j] != Integrality::Continuous && (x[j] - x[j].round()).abs() > 1e-6 {
            divisors.insert(a.abs());
        }
    }
    if divisors.is_empty() {
        return None;
    }
    divisors.extend([2, 3, 5]);
    let mut best = None;
    let mut score = 1e-5;
    for &d in divisors.iter().rev().take(12) {
        if let Some(mut cut) = row
            .mir(p, d, |j, _| p.col_upper[j] - x[j] < x[j] - p.col_lower[j])
            .and_then(|r| r.cut())
        {
            let e = cut.normalized_efficacy(x);
            if e > score && cut.norm() < 1e6 {
                score = e;
                cut.efficacy = e;
                best = Some(cut);
            }
        }
    }
    best
}

fn optimize(
    p: &LpProblem,
    a: &CsrMatrix,
    x: &[f64],
    slack: &[f64],
    sides: &[usize],
    end: Instant,
    stats: &mut MipStats,
    out: &mut Vec<Cut>,
) {
    let mut residual = BTreeMap::new();
    let (mut ri, mut ci, mut av) = (vec![], vec![], vec![]);
    let mut costs = vec![];
    for (k, &side) in sides.iter().enumerate() {
        let (js, vs) = a.row_slice(side / 2);
        costs.push(slack[side] + 1e-6);
        for (&j, &v) in js.iter().zip(vs) {
            if distance(p, x, j) <= 1e-6 || v == 0. {
                continue;
            }
            let n = residual.len();
            let r = *residual.entry(j).or_insert(n);
            ri.push(r);
            ci.push(k);
            av.push(v * sign(side));
        }
    }
    let m = residual.len();
    if m == 0 || m > 64 || stopped(end) {
        return;
    }
    let start = sides.len();
    let n = start + 2 * m;
    let mut weight = vec![0.; m];
    for (&j, &i) in &residual {
        weight[i] = distance(p, x, j).max(1e-4);
    }
    for (i, &w) in weight.iter().enumerate() {
        ri.extend([i, i]);
        ci.extend([start + 2 * i, start + 2 * i + 1]);
        av.extend([1., -1.]);
        costs.extend([w, w]);
    }
    let mut q = LpProblem {
        name: String::new(),
        num_rows: m,
        num_cols: n,
        cost: costs,
        offset: 0.,
        sense: ObjSense::Minimize,
        a_matrix: CscMatrix::from_coo(&ri, &ci, &av, m, n),
        col_lower: vec![0.; n],
        col_upper: vec![f64::INFINITY; n],
        row_lower: vec![0.; m],
        row_upper: vec![0.; m],
        integrality: vec![Integrality::Continuous; n],
        col_names: vec![],
        row_names: vec![],
    };
    q.col_lower[0] = 1.;
    q.col_upper[0] = 1.;
    let mut lp = LpSession::new(q);
    let mut previous = vec![];
    for pass in 0..3 {
        if stopped(end) {
            break;
        }
        let remaining = end.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            break;
        }
        stats.sparse_trials += 1;
        let r = lp.solve(SimplexConfig {
            max_iterations: 128,
            time_limit: remaining.as_secs_f64(),
            use_perturbation: false,
            ..Default::default()
        });
        if r.status != SimplexStatus::Optimal || r.x.iter().any(|v| !v.is_finite()) {
            break;
        }
        // Prefer a small common denominator to avoid artificial nonzeros.
        let d = (1..=64)
            .find(|&d| {
                r.x[..start].iter().all(|v| {
                    let t = v * d as f64;
                    (t - t.round()).abs() < 1e-7
                })
            })
            .unwrap_or(65536);
        let support: Vec<_> = sides
            .iter()
            .zip(&r.x)
            .filter_map(|(&side, &v)| {
                let w = (v * d as f64).round() as i128;
                (w > 0).then_some((side, w))
            })
            .collect();
        if support == previous {
            break;
        }
        if support.len() >= 3
            && let Some(row) = Row::aggregate(p, a, support.iter().copied())
            && let Some(cut) = round(p, &row, x)
            && !out.iter().any(|c| {
                c.indices == cut.indices && c.coefficients == cut.coefficients && c.rhs == cut.rhs
            })
        {
            out.push(cut);
        }
        previous = support;
        if pass == 2 {
            break;
        }
        // Keep the same basis. Penalize residuals already near zero more
        // strongly so later passes can cancel additional coordinates.
        for (i, &w) in weight.iter().enumerate() {
            let j = start + 2 * i;
            let penalty = w / (0.1 + w * (r.x[j].abs() + r.x[j + 1].abs()));
            lp.set_cost(j, penalty);
            lp.set_cost(j + 1, penalty);
        }
    }
}

pub(super) fn separate(
    p: &LpProblem,
    a: &CsrMatrix,
    x: &[f64],
    end: Instant,
    stats: &mut MipStats,
) -> Vec<Cut> {
    let mut out = vec![];
    if p.num_rows > 30000
        || p.num_cols > 50000
        || p.a_matrix.nnz() > 300000
        || stopped(end)
        || p.num_integers() == p.num_cols
    {
        return out;
    }
    let mut slack = vec![f64::INFINITY; 2 * p.num_rows];
    let mut seeds = vec![];
    for i in 0..p.num_rows {
        if i % 256 == 0 && stopped(end) {
            return out;
        }
        let (js, vs) = a.row_slice(i);
        if js.len() < 2 || js.len() > 48 || !js.iter().any(|&j| distance(p, x, j) > 1e-6) {
            continue;
        }
        if vs.iter().any(|v| !v.is_finite() || v.abs() > 1e7) {
            continue;
        }
        let act: f64 = js.iter().zip(vs).map(|(&j, &v)| x[j] * v).sum();
        let frac = js
            .iter()
            .filter(|&&j| p.integrality[j] != Integrality::Continuous)
            .map(|&j| (x[j] - x[j].round()).abs())
            .fold(0f64, f64::max);
        for (s, gap) in [p.row_upper[i] - act, act - p.row_lower[i]]
            .into_iter()
            .enumerate()
        {
            if !gap.is_finite() || gap > 1e-3 * act.abs().max(1.) {
                continue;
            }
            let side = 2 * i + s;
            slack[side] = gap.max(0.);
            if frac > 1e-6 {
                seeds.push((frac / (js.len() as f64).sqrt(), side));
            }
        }
    }
    seeds.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    for &(_, seed) in seeds.iter().take(32) {
        if stopped(end) || out.len() >= 8 {
            break;
        }
        let sides = neighborhood(p, a, x, &slack, seed);
        if sides.len() >= 3 {
            optimize(p, a, x, &slack, &sides, end, stats, &mut out);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn cancels_two_interior_columns_and_checks_every_completion() {
        let p=LpProblem::from_owned_mps(xepa_core::mps::parse_mps_str(
            "NAME m\nROWS\n N obj\n L a\n L b\n L c\nCOLUMNS\n x a 1\n y c 2\n t a 1 b -1\n u b 1 c -1\nRHS\n r a 1\nBOUNDS\n BV b x\n BV b y\nENDATA\n").unwrap());
        let a = p.a_matrix.to_csr();
        let x = [0.2, 0.4, 0.8, 0.8];
        let mut stats = MipStats::new();
        assert!(separate(&p, &a, &x, Instant::now(), &mut stats).is_empty());
        assert_eq!(stats.sparse_trials, 0);
        let cuts = separate(
            &p,
            &a,
            &x,
            Instant::now() + Duration::from_secs(1),
            &mut stats,
        );
        assert!(!cuts.is_empty());
        for c in cuts {
            assert!(c.is_violated_by(&x));
            assert!(c.indices.iter().all(|&j| j < 2));
            for v in [[0., 0., 0., 0.], [1., 0., 0., 0.], [0., 0., 1., 1.]] {
                assert!(c.is_satisfied_by(&v));
            }
        }
    }
}
