//! Adaptive admission for crowded rounds. Scores never participate in
//! validation. Feature extraction is linear in the candidate support.
use super::*;

#[derive(Clone, Copy)]
struct Weights {
    density: f64,
    alignment: f64,
    incidence: f64,
    drop: f64,
    limit: usize,
}

pub(super) fn tuning() -> bool {
    cfg!(feature = "cut-tuning") && std::env::var_os("XEPA_CUT_WEIGHTS").is_some()
}

fn policy() -> Weights {
    // The offline tuner supplies coefficients only in its own build.
    #[cfg(feature = "cut-tuning")]
    if let Ok(spec) = std::env::var("XEPA_CUT_WEIGHTS") {
        let v: Vec<_> = spec.split(',').map(|s| s.parse::<f64>().unwrap()).collect();
        assert!(v.len() == 5 && v.iter().all(|x| x.is_finite() && *x >= 0.));
        return Weights {
            density: v[0],
            alignment: v[1],
            incidence: v[2],
            drop: v[3],
            limit: (v[4] as usize).clamp(8, 64),
        };
    }
    Weights {
        density: 1.,
        alignment: 8.,
        incidence: 8.,
        drop: 0.25,
        limit: 64,
    }
}

pub(super) fn select(p: &LpProblem, x: &[f64], rows: &mut Vec<Cut>) {
    let w = policy();
    let norm = p.cost.iter().map(|a| a * a).sum::<f64>().sqrt().max(1e-10);
    for r in rows.iter_mut() {
        let mut degree = 0usize;
        let mut dot = 0.;
        for (&j, &a) in r.indices.iter().zip(&r.coefficients) {
            degree += p.a_matrix.col_ptrs[j + 1] - p.a_matrix.col_ptrs[j];
            dot += p.cost[j] * a;
        }
        let length = r.norm().max(1e-10);
        let alignment = dot.abs() / (norm * length);
        let work = w.density * r.indices.len() as f64 / 16. + w.incidence * degree as f64 / 64.;
        r.efficacy = r.violation(x) / length * (1. + w.alignment * alignment) / (1. + work).sqrt();
    }
    rows.retain(|c| c.efficacy.is_finite() && c.efficacy > 1e-4);
    rows.sort_by(|a, b| b.efficacy.total_cmp(&a.efficacy));
    rows.truncate(w.limit);
    // Stop before a pronounced break, keeping a minimum diverse batch.
    if let Some(i) =
        (8..rows.len()).find(|&i| rows[i].efficacy < (1. - w.drop) * rows[i - 1].efficacy)
    {
        rows.truncate(i);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn crowded_batch_stops_at_score_break_and_filters_nonviolated_rows() {
        let p=LpProblem::from_owned_mps(xepa_core::mps::parse_mps_str(
            "NAME m\nROWS\n N obj\n L c\nCOLUMNS\n x obj 1 c 1\nRHS\n r c 1\nBOUNDS\n BV b x\nENDATA\n").unwrap());
        let mut rows: Vec<_> = (0..50)
            .map(|k| Cut {
                indices: vec![0],
                coefficients: vec![1.],
                sense: cuts::CutSense::Ge,
                rhs: if k < 12 {
                    1.
                } else if k < 32 {
                    0.1
                } else {
                    0.
                },
                efficacy: 0.,
                cut_type: cuts::CutType::Cover,
                age: 0,
            })
            .collect();
        select(&p, &[0.], &mut rows);
        assert_eq!(rows.len(), 12);
        assert!(rows.iter().all(|r| r.rhs == 1.));
    }
}

/// Online feedback is local to a solver and to a root or tree context.
/// Shadow prices measure marginal use. The LP gain is a joint reward,
/// discounted by repair work, never an attribution of proof to a family.
#[derive(Default)]
pub(super) struct Feedback {
    contexts: [Round; 2],
}
#[derive(Default)]
struct Round {
    samples: [usize; 5],
    reward: [f64; 5],
    expensive_stalls: usize,
}

fn family(row: &Cut) -> usize {
    match row.cut_type {
        cuts::CutType::Cover => 0,
        cuts::CutType::Clique => 1,
        cuts::CutType::Gomory => 2,
        cuts::CutType::MIR => 3,
        cuts::CutType::Callback => 4,
    }
}

impl Feedback {
    pub(super) fn observe(
        &mut self,
        root: bool,
        rows: &[Cut],
        prices: &[f64],
        pivots: usize,
        refactors: usize,
        gain: f64,
        scale: f64,
    ) {
        if rows.is_empty()
            || rows.len() != prices.len()
            || !gain.is_finite()
            || !scale.is_finite()
            || scale <= 0.
            || !prices.iter().all(|v| v.is_finite())
        {
            return;
        }
        let state = &mut self.contexts[usize::from(root)];
        let work = (pivots as f64 + 32. * refactors as f64) / rows.len() as f64;
        let discount = 1. / (1. + work / 16.).sqrt();
        // At the root use actual closure against the incumbent frozen
        // before this batch. Half credit corresponds to closing 1%.
        let closure = (gain / scale).clamp(0., 1.);
        let progress = if root {
            closure / (closure + 0.01)
        } else {
            f64::from(gain > 1e-8)
        };
        if (progress == 0. || (root && closure < 1e-5)) && work > 8. {
            state.expensive_stalls += 1;
        } else {
            state.expensive_stalls = 0;
        }
        for (row, &y) in rows.iter().zip(prices) {
            let k = family(row);
            let priced = if y.abs() * row.norm() > 1e-8 { 1. } else { 0. };
            state.samples[k] += 1;
            state.reward[k] += discount * (0.75 * priced + 0.25 * progress);
        }
    }

    pub(super) fn stop_root(&self) -> bool {
        self.contexts[1].expensive_stalls >= 2
    }

    pub(super) fn select(
        &self,
        p: &LpProblem,
        x: &[f64],
        root: bool,
        rows: &mut Vec<Cut>,
        deadline: Instant,
    ) {
        let state = &self.contexts[usize::from(root)];
        let trials = state.samples.iter().sum::<usize>() as f64;
        let boost: [f64; 5] = std::array::from_fn(|k| {
            let n = state.samples[k] as f64;
            let mean = (state.reward[k] + 2.) / (n + 4.);
            let exploration = ((1. + trials).ln() / (n + 4.)).sqrt().min(1.);
            0.5 + mean + 0.25 * exploration
        });
        let norm = p.cost.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-10);
        for row in rows.iter_mut() {
            let mut dot = 0.;
            let (mut small, mut large) = (f64::INFINITY, 0f64);
            for (&j, &v) in row.indices.iter().zip(&row.coefficients) {
                dot += v * p.cost[j];
                if v != 0. {
                    small = small.min(v.abs());
                    large = large.max(v.abs());
                }
            }
            let length = row.norm().max(1e-10);
            let alignment = dot.abs() / (norm * length);
            let range = (large / small).ln_1p();
            let size = row.indices.len() as f64;
            row.efficacy = row.violation(x) / length * boost[family(row)] * (1. + 0.25 * alignment)
                / ((1. + size / 64.).sqrt() * (1. + range * 0.05));
        }
        rows.retain(|c| c.efficacy.is_finite() && c.efficacy > 1e-5);
        rows.sort_by(|a, b| b.efficacy.total_cmp(&a.efficacy));
        let limit = if root { 64 } else { 8 } >> state.expensive_stalls.min(2);
        rows.truncate(limit * 3);
        // Greedy diversity over a bounded shortlist. Sparse row products
        // avoid a dense scratch vector per candidate.
        let mut selected = 0;
        let mut direction = std::collections::HashMap::new();
        while selected < limit.min(rows.len()) && Instant::now() < deadline {
            let mut best = selected;
            for i in selected + 1..rows.len() {
                if rows[i].efficacy > rows[best].efficacy {
                    best = i;
                }
            }
            if rows[best].efficacy <= 1e-5 {
                break;
            }
            rows.swap(selected, best);
            let pivot = &rows[selected];
            let norm = pivot.norm().max(1e-10);
            direction.clear();
            for (&j, &a) in pivot.indices.iter().zip(&pivot.coefficients) {
                direction.insert(j, a / norm);
            }
            selected += 1;
            for r in &mut rows[selected..] {
                let dot = r
                    .indices
                    .iter()
                    .zip(&r.coefficients)
                    .map(|(j, a)| a * direction.get(j).copied().unwrap_or_default())
                    .sum::<f64>();
                let cos = (dot / r.norm().max(1e-10)).clamp(-1., 1.);
                r.efficacy *= (1. - cos * cos).sqrt();
            }
        }
        rows.truncate(selected);
    }
}

#[cfg(test)]
mod feedback_tests {
    use super::*;
    #[test]
    fn root_feedback_normalizes_by_open_gap_and_stops_costly_stalls() {
        let row = Cut {
            indices: vec![0],
            coefficients: vec![1.],
            sense: cuts::CutSense::Ge,
            rhs: 1.,
            efficacy: 0.,
            cut_type: cuts::CutType::MIR,
            age: 0,
        };
        let mut policy = Feedback::default();
        let rows = std::slice::from_ref(&row);
        policy.observe(true, rows, &[0.], 0, 0, 1., 100.);
        let first = policy.contexts[1].reward[3];
        assert_eq!(first, 0.125);
        policy.observe(true, rows, &[0.], 0, 0, 20., 2000.);
        assert_eq!(policy.contexts[1].reward[3], 2. * first);
        for _ in 0..2 {
            policy.observe(false, rows, &[0.], 32, 0, 0., 5.);
        }
        assert!(!policy.stop_root());
        policy.observe(true, rows, &[0.], 32, 0, 1e-9, 5.);
        assert!(!policy.stop_root());
        policy.observe(true, rows, &[0.], 32, 0, 0., 5.);
        assert!(policy.stop_root());
        policy.observe(true, rows, &[1.], 1, 0, 1., 5.);
        assert!(!policy.stop_root());
    }

    #[test]
    fn fixed_recourse_repairs_a_failed_round_without_changing_the_root() {
        let mut rows = crate::decomposition::Rows::default();
        rows.add([(0, 1.), (1, 1.)], 0.75, 0.75);
        let mut p = rows.model(vec![1., 2.], vec![0., 0.], vec![1., 1.]);
        p.integrality[0] = Integrality::Binary;
        let lp = NodeLp::default();
        let first = lp.solve_lp(&p, &[], &[]);
        assert_eq!(first.solution, [0.75, 0.]);
        assert!(repair(&p, &lp, &first.solution, None, Instant::now()).is_none());
        let end = Instant::now() + Duration::from_secs(2);
        // Rounding 0.75 to one is infeasible. The opposite choice needs
        // a new continuous value for the equality.
        let fixed = repair(&p, &lp, &first.solution, None, end).unwrap();
        assert_eq!(fixed, [0., 0.75]);
        assert_eq!(lp.solve_lp(&p, &[], &[]).solution, first.solution);
    }

    #[test]
    fn prices_affect_only_their_context_and_parallel_cuts_drop() {
        let p = crate::decomposition::Rows::default().model(vec![0.; 2], vec![0.; 2], vec![1.; 2]);
        let row = |j, k| Cut {
            indices: vec![j],
            coefficients: vec![1.],
            sense: cuts::CutSense::Ge,
            rhs: 1.,
            efficacy: 0.,
            cut_type: k,
            age: 0,
        };
        let a = row(0, cuts::CutType::Cover);
        let b = row(1, cuts::CutType::MIR);
        let mut feedback = Feedback::default();
        feedback.observe(true, &[a.clone(), b.clone()], &[0., 1.], 2, 0, 1., 2.);
        for root in [false, true] {
            let mut rows = vec![a.clone(), b.clone(), b.clone()];
            feedback.select(
                &p,
                &[0.; 2],
                root,
                &mut rows,
                Instant::now() + Duration::from_secs(1),
            );
            assert_eq!(rows.len(), 2);
            assert_eq!(rows[0].indices[0], usize::from(root));
        }
    }
}

/// Try the nearest assignment, then transfer fractional ties towards a
/// previously feasible incumbent. The snapshot is shared across repairs.
pub(super) fn repair(
    p: &LpProblem,
    native: &NodeLp,
    x: &[f64],
    best: Option<&[f64]>,
    end: Instant,
) -> Option<Vec<f64>> {
    if Instant::now() >= end || xepa_core::execution::cancelled() {
        return None;
    }
    let mut fixed = Vec::new();
    let mut frac = Vec::new();
    for (j, &v) in x.iter().enumerate() {
        if p.integrality[j] == Integrality::Continuous {
            continue;
        }
        let (lo, hi) = (p.col_lower[j].ceil(), p.col_upper[j].floor());
        if lo > hi {
            return None;
        }
        let z = v.round().clamp(lo, hi);
        if (v - z).abs() > 1e-6 {
            frac.push(fixed.len());
            if frac.len() > 32 {
                return None;
            }
        }
        fixed.push((j, z, z));
    }
    if frac.is_empty() {
        return None;
    }
    let trial = native.primal(p);
    for attempt in 0..2 {
        if Instant::now() >= end || xepa_core::execution::cancelled() {
            break;
        }
        if attempt == 1 {
            let mut changed = false;
            for &k in &frac {
                let (j, v, _) = fixed[k];
                let alt =
                    best.map_or_else(|| if x[j] > v { v + 1. } else { v - 1. }, |b| b[j].round());
                if alt != v
                    && alt >= p.col_lower[j]
                    && alt <= p.col_upper[j]
                    && (alt - x[j]).abs() < 1.
                {
                    fixed[k] = (j, alt, alt);
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        let r = trial.solve_lp_until(p, &fixed, &[], Some(end));
        if r.status == LpStatus::Optimal && heuristics::valid_incumbent(p, &r.solution) {
            return Some(r.solution);
        }
    }
    None
}
