//! Flow inequalities for bounded-horizon inventory systems. Recognize
//! balances from the matrix alone, including several production stages.
use super::*;
use std::collections::{BTreeMap, HashMap};
use xepa_core::{CsrMatrix, lp::Integrality};

#[derive(Clone)]
struct Balance {
    incoming: Vec<usize>,
    outgoing: Vec<usize>,
    flow: usize,
    demand: f64,
}

#[derive(Default)]
pub(super) struct Inventory {
    rows: Vec<Balance>,
    switch: Vec<Option<usize>>,
    shared: Vec<(usize, usize)>,
    previous: Vec<Option<usize>>,
}

impl Inventory {
    pub fn recognize(p: &LpProblem, a: &CsrMatrix) -> Self {
        if p.num_rows > 30000 || p.num_cols > 30000 || p.num_integers() == p.num_cols {
            return Self::default();
        }
        // x <= M*y and, optionally, y <= N*z. Only the zero implication
        // is needed. Magnitudes never enter the separated inequality.
        let mut link = vec![None; p.num_cols];
        let mut edges = vec![];
        let mut shared = vec![];
        for i in 0..p.num_rows {
            let (js, vs) = a.row_slice(i);
            if js.len() != 2 || js[0] == js[1] {
                continue;
            }
            for (s, b) in [(1., p.row_upper[i]), (-1., -p.row_lower[i])] {
                if b != 0. {
                    continue;
                }
                for k in 0..2 {
                    let (f, y) = (js[k], js[1 - k]);
                    if vs[k] * s > 0.
                        && vs[1 - k] * s < 0.
                        && p.col_lower[f] >= 0.
                        && p.col_lower[y] >= 0.
                    {
                        if p.integrality[y] != Integrality::Continuous && p.col_upper[y] <= 1. {
                            shared.push((f, y));
                            if link[f].is_none_or(|z: usize| p.cost[z] < p.cost[y]) {
                                link[f] = Some(y);
                            }
                        } else {
                            edges.push((f, y));
                        }
                    }
                }
            }
        }
        if link.iter().all(Option::is_none) {
            return Self::default();
        }
        for (f, y) in edges {
            if link[f].is_none() {
                link[f] = link[y];
            }
        }
        let mut layers: HashMap<usize, Vec<Balance>> = HashMap::new();
        let mut rows = vec![];
        for i in 0..p.num_rows {
            let d = p.row_lower[i];
            let (js, vs) = a.row_slice(i);
            if !(2..=4).contains(&js.len())
                || d != p.row_upper[i]
                || !(0.0..=1e7).contains(&d)
                || d.fract() != 0.
                || js
                    .iter()
                    .any(|&j| p.col_lower[j] < 0. || p.integrality[j] != Integrality::Continuous)
                || vs.iter().any(|v| v.abs() != 1.)
            {
                continue;
            }
            let mut pos = vec![];
            let mut neg = vec![];
            for (&j, &v) in js.iter().zip(vs) {
                if v > 0. { pos.push(j) } else { neg.push(j) }
            }
            // Inventory columns generally occur exactly twice with opposite
            // signs. A misclassified arc only misses cuts. The algebra below
            // always uses every term of each selected equality.
            let arc = |j: usize| {
                let v = p.a_matrix.col_slice(j).1;
                v.len() == 2 && v[0] * v[1] == -1.
            };
            if pos.is_empty() || neg.is_empty() || pos.len() > 2 || neg.len() > 2 {
                continue;
            }
            let k = pos.iter().position(|&j| !arc(j)).unwrap_or(0);
            let flow = pos.remove(k);
            if neg.len() == 1 {
                rows.push(Balance {
                    incoming: pos,
                    outgoing: neg,
                    flow,
                    demand: d,
                });
            } else if d == 0. {
                for k in 0..2 {
                    layers.entry(neg[k]).or_default().push(Balance {
                        incoming: pos.clone(),
                        outgoing: vec![neg[1 - k]],
                        flow,
                        demand: d,
                    });
                }
            }
        }
        let mut start = 0;
        for _ in 0..2 {
            let end = rows.len();
            for ix in start..end {
                if let Some(parts) = layers.get(&rows[ix].flow) {
                    for part in parts.iter().take(4) {
                        if rows.len() >= 30000 {
                            return Self::default();
                        }
                        let mut b = rows[ix].clone();
                        b.flow = part.flow;
                        b.incoming.extend_from_slice(&part.incoming);
                        b.outgoing.extend_from_slice(&part.outgoing);
                        b.incoming.sort_unstable();
                        b.outgoing.sort_unstable();
                        rows.push(b)
                    }
                }
            }
            start = end;
        }
        let lookup: HashMap<_, _> = rows
            .iter()
            .enumerate()
            .map(|(i, b)| (&b.outgoing, i))
            .collect();
        let previous = rows
            .iter()
            .map(|b| lookup.get(&b.incoming).copied())
            .collect();
        Self {
            rows,
            switch: link,
            shared,
            previous,
        }
    }

    // Explore several replenishment frequencies and phase offsets. Every
    // schedule fixes only a private LP. Keep the cheapest checked solution.
    pub fn seed(&self, p: &LpProblem, workers: usize, budget: Duration) -> Option<Vec<f64>> {
        use rayon::prelude::*;
        use xepa_core::execution;
        if self.rows.is_empty() || self.shared.is_empty() || execution::cancelled() {
            return None;
        }
        // Short cycles start with all stages available. For longer cycles
        // allow a delayed start so the first period need not absorb every
        // setup. The LP rejects a delay that would leave demand unmet.
        let choices = [
            (3, 1),
            (4, 3),
            (4, 1),
            (4, 0),
            (5, 4),
            (4, 2),
            (5, 2),
            (3, 2),
        ];
        let n = parallel::worker_limit(p, workers).min(choices.len());
        if n == 1 {
            return self.batch(p, 3, 1, budget);
        }
        let end = Instant::now().checked_add(budget)?;
        let stop = execution::token();
        let trials: Vec<_> = choices[..n]
            .par_iter()
            .map(|&(stride, offset)| {
                execution::with_stop(stop.clone(), || {
                    let x = self.batch(
                        p,
                        stride,
                        offset,
                        end.saturating_duration_since(Instant::now()),
                    )?;
                    let value = compute_objective(p, &x);
                    value.is_finite().then_some((x, value))
                })
            })
            .collect();
        trials
            .into_iter()
            .flatten()
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(x, _)| x)
    }

    // Construct one staggered pattern across linked production stages.
    // Only accepted after a full continuous solve and an original-space
    // check. Neither the chosen frequency nor the phasing restricts the tree.
    fn batch(
        &self,
        p: &LpProblem,
        stride: usize,
        offset: usize,
        budget: Duration,
    ) -> Option<Vec<f64>> {
        if self.rows.is_empty()
            || self.shared.is_empty()
            || budget < Duration::from_millis(10)
            || stride < 2
        {
            return None;
        }
        let mut schedule = vec![1.; p.num_cols];
        let mut count = 0;
        let mut assigned = vec![false; p.num_cols];
        let mut costs: Vec<_> = self.switch.iter().flatten().map(|&j| p.cost[j]).collect();
        costs.sort_by(f64::total_cmp);
        let min = *costs.first()?;
        let max = *costs.last()?;
        let mut roots = Vec::new();
        for (i, b) in self.rows.iter().enumerate() {
            let Some(y) = self.switch[b.flow] else {
                continue;
            };
            if assigned[y] || p.cost[y] <= min || p.col_upper[y] < 1. || p.col_lower[y] > 0. {
                continue;
            }
            let mut t = i;
            let mut age = 0;
            while let Some(k) = self.previous[t] {
                if age >= 63 {
                    break;
                }
                t = k;
                age += 1;
            }
            if age >= 63 || !self.rows[t].incoming.is_empty() {
                continue;
            }
            let Some(root) = self.switch[self.rows[t].flow] else {
                continue;
            };
            if !roots.contains(&root) && p.cost[root] == max {
                roots.push(root);
            }
            let phase = roots.iter().position(|&r| r == root).unwrap_or(0);
            assigned[y] = true;
            schedule[y] = if (age == 0 && stride == 3) || (age + phase * offset) % stride == 0 {
                1.
            } else {
                0.
            };
            count += 1;
        }
        if count < 16 || roots.len() < 2 {
            return None;
        }
        for &(f, y) in &self.shared {
            if let Some(j) = self.switch[f]
                && assigned[j]
            {
                schedule[y] = schedule[j];
            }
        }
        let mut trial = p.clone();
        for j in 0..p.num_cols {
            if p.integrality[j] != Integrality::Continuous {
                let v = schedule[j];
                if v < p.col_lower[j] || v > p.col_upper[j] {
                    return None;
                }
                trial.col_lower[j] = v;
                trial.col_upper[j] = v;
            }
        }
        trial.integrality.fill(Integrality::Continuous);
        let r = xepa_simplex::DualSimplexSolver::new(xepa_simplex::SimplexConfig {
            use_presolve: true,
            use_perturbation: false,
            time_limit: budget.as_secs_f64(),
            ..Default::default()
        })
        .solve_lp(&trial);
        (r.status == xepa_simplex::SimplexStatus::Optimal && is_integer_feasible(p, &r.x))
            .then_some(r.x)
    }
    pub fn initial(&self, lookback: usize) -> Vec<Cut> {
        let mut cuts = Vec::new();
        for (i, last) in self.rows.iter().enumerate() {
            if last.demand == 0. || self.switch[last.flow].is_none() {
                continue;
            }
            let mut terms = BTreeMap::new();
            let mut rhs = 0.;
            let mut cur = Some(i);
            for _ in 0..lookback {
                let Some(r) = cur else { break };
                let b = &self.rows[r];
                let Some(y) = self.switch[b.flow] else { break };
                rhs += b.demand;
                *terms.entry(y).or_insert(0.) += rhs;
                let mut row = terms.clone();
                for &k in &b.incoming {
                    *row.entry(k).or_insert(0.) += 1.;
                }
                let (indices, coefficients) = row.into_iter().unzip();
                cuts.push(Cut {
                    indices,
                    coefficients,
                    rhs,
                    sense: cuts::CutSense::Ge,
                    efficacy: 0.,
                    cut_type: cuts::CutType::Cover,
                    age: 0,
                });
                if cuts.len() >= 4096 {
                    return cuts;
                }
                cur = self.previous[r];
            }
        }
        cuts
    }
    pub fn separate(&self, x: &[f64]) -> Vec<Cut> {
        let mut cuts = vec![];
        for (i, last) in self.rows.iter().enumerate() {
            if last.demand == 0. || self.switch[last.flow].is_none() {
                continue;
            }
            let mut terms = BTreeMap::new();
            let mut rhs = 0.;
            let mut cur = Some(i);
            let mut best: Option<Cut> = None;
            for _ in 0..32 {
                let Some(r) = cur else { break };
                let b = &self.rows[r];
                rhs += b.demand;
                // At this point incoming stock + flow + previously chosen
                // nonnegative terms >= rhs. When y=0 the flow is zero,
                // when y=1 rhs*y alone suffices. Substituting the previous
                // balance for incoming stock preserves the inequality.
                let (j, c) = match self.switch[b.flow] {
                    Some(y) if rhs * x[y] < x[b.flow] => (y, rhs),
                    _ => (b.flow, 1.),
                };
                *terms.entry(j).or_insert(0.) += c;
                let lhs: f64 = terms.iter().map(|(&k, &v)| v * x[k]).sum::<f64>()
                    + b.incoming.iter().map(|&k| x[k]).sum::<f64>();
                if lhs < rhs - 1e-5 {
                    let mut row = terms.clone();
                    for &k in &b.incoming {
                        *row.entry(k).or_insert(0.) += 1.;
                    }
                    let (indices, coefficients) = row.into_iter().unzip();
                    let mut cut = Cut {
                        indices,
                        coefficients,
                        rhs,
                        sense: cuts::CutSense::Ge,
                        efficacy: 0.,
                        cut_type: cuts::CutType::Cover,
                        age: 0,
                    };
                    cut.efficacy = (rhs - lhs) / cut.norm();
                    if best.as_ref().is_none_or(|v| v.efficacy < cut.efficacy) {
                        best = Some(cut);
                    }
                }
                cur = self.previous[r];
            }
            if let Some(cut) = best {
                cuts.push(cut);
            }
            if cuts.len() >= 2048 {
                break;
            }
        }
        cuts
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn windows_allow_early_production_and_reject_fractional_switches() {
        // Produce two units in each of two periods or build stock early.
        let p = LpProblem::from_parsed_mps(&xepa_core::mps::parse_mps_str(
            "NAME t\nROWS\n N obj\n E a\n E b\n L c\n L d\n L e\n L f\nCOLUMNS\n x a 1 c 1\n z b 1 d 1\n s a -1 b 1\n r b -1\n u c -8 e 1\n v d -8 f 1\n y e -1 obj 1\n w f -1 obj 1\nRHS\n rhs a 2 b 2\nBOUNDS\n BV b y\n BV b w\nENDATA\n"
        ).unwrap());
        let inv = Inventory::recognize(&p, &p.a_matrix.to_csr());
        let fractional = [2., 2., 0., 0., 0.25, 0.25, 0.25, 0.25];
        let separated = inv.separate(&fractional);
        assert!(!separated.is_empty());
        let mut cuts = inv.initial(4);
        assert!(cuts.iter().any(|c| c.rhs == 4.));
        cuts.extend(separated);
        for a in 2..=8 {
            for b in 0..=8 {
                if a + b < 4 {
                    continue;
                }
                let (x, z) = (a as f64, b as f64);
                let point = [
                    x,
                    z,
                    x - 2.,
                    x + z - 4.,
                    x / 8.,
                    z / 8.,
                    1.,
                    f64::from(b > 0),
                ];
                assert!(is_integer_feasible(&p, &point));
                assert!(cuts.iter().all(|c| !c.is_violated_by(&point)));
            }
        }
        let mut signed = p.clone();
        signed.col_lower[2] = -1.;
        let rejected = Inventory::recognize(&signed, &signed.a_matrix.to_csr());
        assert!(rejected.initial(4).is_empty());
        assert!(rejected.separate(&fractional).is_empty());
    }

    #[test]
    fn parallel_schedule_selects_a_checked_lower_cost_cycle() {
        // Two chains of eight periods with 1st-period demand on chain 1.
        let n = 17;
        let mut cost = vec![10.; n];
        cost[16] = 1.;
        let p = LpProblem {
            name: "two stages".into(),
            num_rows: 1,
            num_cols: n,
            cost,
            offset: 0.,
            sense: ObjSense::Minimize,
            a_matrix: xepa_core::CscMatrix::from_coo(&[0], &[0], &[1.], 1, n),
            row_lower: vec![1.],
            row_upper: vec![f64::INFINITY],
            col_lower: vec![0.; n],
            col_upper: vec![1.; n],
            integrality: vec![Integrality::Binary; n],
            row_names: vec![],
            col_names: vec![],
        };
        let inventory = Inventory {
            rows: (0..16)
                .map(|flow| Balance {
                    incoming: vec![],
                    outgoing: vec![],
                    flow,
                    demand: 1.,
                })
                .collect(),
            switch: (0..n).map(Some).collect(),
            shared: vec![(0, 16)],
            previous: (0..16)
                .map(|i| if i % 8 == 0 { None } else { Some(i - 1) })
                .collect(),
        };
        let budget = Duration::from_secs(2);
        let old = inventory.seed(&p, 1, budget).unwrap();
        let new = xepa_core::execution::run(2, || inventory.seed(&p, 2, budget))
            .unwrap()
            .unwrap();
        assert!(is_integer_feasible(&p, &new));
        assert!(compute_objective(&p, &new) < compute_objective(&p, &old));
        assert!(inventory.seed(&p, 4, Duration::ZERO).is_none());
    }
}
