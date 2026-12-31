//! Parallel major iterations with a sequential Harris/BFRT decision for
//! each minor pivot. Workers never mutate the live basis or bounds.
use super::*;
use crate::lu::SparseLU;
use rayon::prelude::*;

const WIDTH: usize = 8;

#[repr(align(64))]
#[derive(Default)]
struct Interaction([[f64; WIDTH]; WIDTH]);

struct Lane {
    row: usize,
    rho: Vec<f64>,
    support: Vec<usize>,
    ratio: ratiotest::RatioTestWorkspace,
    solve: HyperWorkspace,
    entering: Option<usize>,
    column: Vec<f64>,
    indices: Vec<usize>,
    values: Vec<f64>,
    output: Vec<usize>,
    column_support: Vec<usize>,
    column_mark: Vec<bool>,
    priced: Vec<usize>,
    marked: Vec<bool>,
    edge: Vec<f64>,
}

impl Lane {
    fn new(m: usize, n: usize) -> Self {
        let mut ratio = ratiotest::RatioTestWorkspace::new(m);
        ratio.init_alpha(n);
        Self {
            row: usize::MAX,
            rho: vec![0.; m],
            support: Vec::new(),
            ratio,
            solve: HyperWorkspace::new(m),
            entering: None,
            column: vec![0.; m],
            indices: Vec::new(),
            values: Vec::new(),
            output: Vec::new(),
            column_support: Vec::new(),
            column_mark: vec![false; m],
            priced: Vec::new(),
            marked: vec![false; n],
            edge: vec![0.; m],
        }
    }

    fn prepare(&mut self, state: &Major<'_>) {
        let Major {
            d,
            b,
            lu,
            nb,
            y,
            xb,
            config,
            dual,
            ..
        } = *state;
        lu.btran_indexed_clean(
            &[self.row],
            &[1.],
            &mut self.rho,
            &mut self.solve,
            &mut self.support,
        );
        for j in self.priced.drain(..) {
            self.marked[j] = false;
            self.ratio.alpha[j] = 0.;
        }
        for &i in &self.support {
            let v = self.rho[i];
            for (j, a) in d.row(i) {
                if !self.marked[j] {
                    self.marked[j] = true;
                    self.priced.push(j);
                }
                self.ratio.alpha[j] += a * v;
            }
            self.priced.push(d.num_cols + i);
            self.ratio.alpha[d.num_cols + i] = v;
        }
        let sparse = self.priced.len() * 2 < nb.as_slice().len();
        let candidates = if sparse {
            &self.priced[..]
        } else {
            nb.as_slice()
        };
        self.ratio.alpha_valid = true;
        for &j in candidates {
            self.ratio.work_dual[j] = dual[j];
        }
        self.ratio.work_dual_valid = true;
        let j = b.basic_vars[self.row];
        let v = xb[self.row];
        let lower = v < d.lower[j];
        let target = if lower { d.lower[j] } else { d.upper[j] };
        // Only a prediction. Recompute the ratio against the current
        // reduced costs, bound sides and flip budget before committing.
        self.entering = DualSimplexSolver::run_ratio_test(
            d,
            b,
            candidates,
            y,
            &self.rho,
            lower,
            config.pivot_tol,
            config.dual_tol,
            config.use_bfrt,
            false,
            lu.ft_update_count,
            v - target,
            &mut self.ratio,
        )
        .map(|r| r.entering);
        if let Some(j) = self.entering {
            d.column_sparse(j, &mut self.indices, &mut self.values);
            for i in self.column_support.drain(..) {
                self.column[i] = 0.;
                self.column_mark[i] = false;
            }
            lu.ftran_indexed(
                &self.indices,
                &self.values,
                &mut self.column,
                &mut self.solve,
                &mut self.column_support,
            );
            for &i in &self.column_support {
                self.column_mark[i] = true;
            }
        }
        self.edge.fill(0.);
        self.output.clear();
        self.values.clear();
        self.values
            .extend(self.support.iter().map(|&i| self.rho[i]));
        lu.ftran_indexed(
            &self.support,
            &self.values,
            &mut self.edge,
            &mut self.solve,
            &mut self.output,
        );
    }

    fn install(&self, ws: &mut SolveWorkspace) {
        for &i in &ws.pivot_row_idx {
            ws.pivot_row_dense[i] = 0.;
        }
        for &i in &self.support {
            ws.pivot_row_dense[i] = self.rho[i];
        }
        ws.pivot_row_idx.clone_from(&self.support);
        let n = self.ratio.alpha.len();
        ws.ratio.alpha_valid = true;
        if n < 256 || self.priced.len() * 4 > n {
            ws.ratio.alpha.copy_from_slice(&self.ratio.alpha);
            ws.dense_price = true;
        } else {
            ws.reset_price(n);
            ws.touched.clone_from(&self.priced);
            for &j in &self.priced {
                ws.marked[j] = true;
                ws.ratio.alpha[j] = self.ratio.alpha[j];
            }
        }
    }
}

pub(super) struct Major<'a> {
    pub d: &'a SimplexData,
    pub b: &'a SimplexBasis,
    pub lu: &'a SparseLU,
    pub nb: &'a NonbasicSet,
    pub y: &'a [f64],
    pub xb: &'a [f64],
    pub config: &'a SimplexConfig,
    pub dual: &'a [f64],
    pub pricing: &'a DualPricing,
}

// Measure whole windows between pricing calls, including speculative work,
// interaction updates and the effect of the selected pivots on refactors.
// Back off after an unprofitable window. Periodically re-sample because
// sparsity can change substantially as the basis evolves.
struct Schedule {
    start: Option<Instant>,
    remaining: usize,
    serial: Option<std::time::Duration>,
    cooldown: usize,
    failures: usize,
}

impl Schedule {
    const WINDOW: usize = 48;
    fn new() -> Self {
        Self {
            start: None,
            remaining: Self::WINDOW,
            serial: None,
            cooldown: 0,
            failures: 0,
        }
    }
    fn sample(&mut self, now: Instant) -> bool {
        if self.cooldown > 0 {
            self.cooldown -= 1;
            return self.failures == 0;
        }
        let began = *self.start.get_or_insert(now);
        if self.remaining == 0 {
            let elapsed = now.saturating_duration_since(began);
            self.remaining = Self::WINDOW;
            self.start = Some(now);
            if let Some(serial) = self.serial.take() {
                self.start = None;
                if elapsed < serial {
                    self.failures = 0;
                    self.cooldown = 8 * Self::WINDOW;
                    // Retain the faster parallel mode until the next trial.
                } else {
                    self.failures = (self.failures + 1).min(6);
                    self.cooldown = Self::WINDOW * (8 << self.failures);
                }
                return self.failures == 0;
            } else {
                // For cheap sparse pivots thread scheduling alone dominates.
                if elapsed < std::time::Duration::from_micros(12 * Self::WINDOW as u64) {
                    self.cooldown = 16 * Self::WINDOW;
                    self.start = None;
                    self.failures = 1;
                    return false;
                }
                self.serial = Some(elapsed);
            }
        }
        self.remaining -= 1;
        self.serial.is_some()
    }
}

pub(super) struct Batch {
    schedule: Option<Schedule>,
    lanes: Vec<Lane>,
    count: usize,
    current: Option<usize>,
    interactions: Interaction,
    step: usize,
}

impl Batch {
    pub fn new(d: &SimplexData) -> Option<Self> {
        let mode = std::env::var("XEPA_SIMPLEX_PAMI");
        if !matches!(mode.as_deref(), Ok("1" | "force")) {
            return None;
        }
        let threads = rayon::current_num_threads();
        if threads < 2 {
            return None;
        }
        let width = threads.clamp(4, WIDTH);
        let bytes = d
            .num_rows
            .saturating_mul(128)
            .saturating_add(d.num_total.saturating_mul(16));
        if bytes.saturating_mul(width) > 512 * 1024 * 1024 {
            return None;
        }
        let mut batch = Self::with_width(d, width);
        if mode.as_deref() == Ok("1") {
            batch.schedule = Some(Schedule::new());
        }
        Some(batch)
    }

    fn with_width(d: &SimplexData, width: usize) -> Self {
        Self {
            schedule: None,
            lanes: (0..width)
                .map(|_| Lane::new(d.num_rows, d.num_total))
                .collect(),
            count: 0,
            current: None,
            interactions: Interaction::default(),
            step: 0,
        }
    }
    pub fn active(&mut self, now: Instant) -> bool {
        self.schedule.as_mut().is_none_or(|s| s.sample(now))
    }
    pub fn first(&self) -> bool {
        self.step == 0
    }
    pub fn clear(&mut self) {
        self.count = 0;
        self.current = None;
        self.step = 0;
    }
    pub fn choose(&mut self, first: usize, state: Major<'_>) -> Option<(usize, f64, bool)> {
        let score = |k: usize| {
            let j = state.b.basic_vars[k];
            let v = state.xb[k];
            let diff = (state.d.lower[j] - v).max(v - state.d.upper[j]);
            if diff <= state.config.primal_tol {
                return 0.;
            }
            diff * diff / state.pricing.weights[k].max(WEIGHT_MIN)
        };
        self.current = None;
        // Minor iterations may keep a candidate only while it remains
        // competitive against the global leaving-row price.
        let best = score(first);
        let mut choice = None;
        let mut merit = 0.;
        for (idx, lane) in self.lanes[..self.count].iter().enumerate() {
            if lane.row == usize::MAX {
                continue;
            }
            let v = score(lane.row);
            if v > merit && v >= 0.1 * best {
                choice = Some(idx);
                merit = v;
            }
        }
        if choice.is_none() {
            self.clear();
            if state.pricing.infeasible_list.len() < 2 {
                return None;
            }
            let mut top = [(0., usize::MAX); WIDTH];
            for &k in &state.pricing.infeasible_list {
                if k == first {
                    continue;
                }
                let v = score(k);
                if v <= 0. || v < best * 0.05 || v <= top[self.lanes.len() - 2].0 {
                    continue;
                }
                let pos = top.partition_point(|&(s, _)| s >= v);
                if pos < self.lanes.len() - 1 {
                    top[pos..].rotate_right(1);
                    top[pos] = (v, k);
                }
            }
            self.lanes[0].row = first;
            self.count = 1;
            for (slot, &(_, k)) in self.lanes[1..].iter_mut().zip(&top) {
                if k == usize::MAX {
                    break;
                }
                slot.row = k;
                self.count += 1;
            }
            if self.count < 2 {
                self.clear();
                return None;
            }
            self.lanes[..self.count]
                .par_iter_mut()
                .for_each(|lane| lane.prepare(&state));
            self.interactions = Interaction::default();
            for i in 0..self.count {
                self.interactions.0[i][i] = 1.;
            }
            choice = Some(0);
        }
        self.current = choice;
        let k = self.lanes[choice?].row;
        let value = state.xb[k];
        Some((k, value, value < state.d.lower[state.b.basic_vars[k]]))
    }
    pub fn install(&mut self, ws: &mut SolveWorkspace) -> bool {
        let Some(idx) = self.current else {
            return false;
        };
        self.lanes[idx].install(ws);
        // Only materialize the chosen linear combination. Independent
        // candidates have the identity row and pay no dense update cost.
        let mut combined = false;
        for (j, &a) in self.interactions.0[idx][..self.count].iter().enumerate() {
            if j == idx || a == 0. {
                continue;
            }
            combined = true;
            let other = &self.lanes[j];
            for &i in &other.support {
                ws.pivot_row_dense[i] += a * other.rho[i];
            }
            for &j in &other.priced {
                if !ws.dense_price && !ws.marked[j] {
                    ws.touched.push(j);
                    ws.marked[j] = true;
                }
                ws.ratio.alpha[j] += a * other.ratio.alpha[j];
            }
        }
        if combined {
            ws.pivot_row_idx.clear();
            ws.pivot_row_idx.extend(
                ws.pivot_row_dense
                    .iter()
                    .enumerate()
                    .filter_map(|(i, &a)| (a != 0.).then_some(i)),
            );
        }
        self.lanes[idx].row = usize::MAX;
        true
    }
    pub fn forward(&self, j: usize, ws: &mut SolveWorkspace) -> bool {
        let Some(idx) = self.current else {
            return false;
        };
        let lane = &self.lanes[idx];
        if lane.entering != Some(j) {
            return false;
        }
        for &i in &ws.pivot_col_idx {
            ws.pivot_col[i] = 0.;
        }
        ws.pivot_col_idx.clear();
        for &i in &lane.column_support {
            let value = lane.column[i];
            ws.pivot_col[i] = value;
            if value != 0. {
                ws.pivot_col_idx.push(i);
            }
        }
        // Deterministic update order, independent of sparse reach order.
        ws.pivot_col_idx.sort_unstable();
        true
    }
    pub fn edge(&self) -> &[f64] {
        &self.lanes[self.current.unwrap()].edge
    }

    // B' = B E, where column l of E is u=B^-1 a_q. Thus row k of
    // B'^-1 is rho_k - u_k/u_l rho_l. Apply the same combination to
    // PRICE. The edge solve also requires an E^-1 on the left.
    pub fn advance(&mut self, leave: usize, enter: usize, ws: &SolveWorkspace) {
        let Some(idx) = self.current.take() else {
            return;
        };
        let pivot = ws.pivot_col[leave];

        self.step += 1;
        if self.step >= self.count {
            self.clear();
            return;
        }
        let mut column = [0.; WIDTH];
        for (a, lane) in column.iter_mut().zip(&self.lanes[..self.count]) {
            *a = lane.ratio.alpha[enter];
        }
        let pivot_combination = self.interactions.0[idx];
        let (before, rest) = self.lanes[..self.count].split_at_mut(idx);
        let (selected, after) = rest.split_first_mut().unwrap();
        for (k, lane) in before
            .iter_mut()
            .enumerate()
            .chain(after.iter_mut().enumerate().map(|(k, l)| (k + idx + 1, l)))
        {
            if lane.row == usize::MAX {
                continue;
            }
            let observed: f64 = self.interactions.0[k]
                .iter()
                .zip(column)
                .map(|(a, b)| a * b)
                .sum();
            let expected = ws.pivot_col[lane.row];
            if !observed.is_finite()
                || !expected.is_finite()
                || (expected - observed).abs() > 1e-9 * (1. + expected.abs())
                || expected.abs() > 1e4 * pivot.abs()
            {
                lane.row = usize::MAX;
                continue;
            }
            let t = expected / pivot;
            if t != 0. {
                for (value, a) in self.interactions.0[k].iter_mut().zip(pivot_combination) {
                    *value -= t * a;
                }
                for (value, &a) in lane.edge.iter_mut().zip(&selected.edge) {
                    *value -= t * a;
                }
            }
            let transform = |v: &mut [f64]| {
                let value = v[leave] / pivot;
                if value != 0. {
                    for &i in &ws.pivot_col_idx {
                        v[i] -= value * ws.pivot_col[i];
                    }
                    v[leave] = value;
                }
            };
            transform(&mut lane.edge);
            if lane.entering.is_some() {
                if lane.column[leave] != 0. {
                    for &i in &ws.pivot_col_idx {
                        if !lane.column_mark[i] {
                            lane.column_mark[i] = true;
                            lane.column_support.push(i);
                        }
                    }
                    transform(&mut lane.column);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slow_batches_back_off_and_fast_batches_persist() {
        for faster in [true, false] {
            let mut s = Schedule::new();
            let mut t = Instant::now();
            for _ in 0..Schedule::WINDOW {
                assert!(!s.sample(t));
                t += std::time::Duration::from_micros(50);
            }
            for _ in 0..Schedule::WINDOW {
                assert!(s.sample(t));
                t += std::time::Duration::from_micros(if faster { 20 } else { 90 });
            }
            for _ in 0..Schedule::WINDOW * 4 {
                assert_eq!(s.sample(t), faster);
                t += std::time::Duration::from_micros(50);
            }
        }
    }
    fn close(x: &[f64], y: &[f64]) {
        assert_eq!(x.len(), y.len());
        assert!(
            x.iter().zip(y).all(|(a, b)| (a - b).abs() < 1e-11),
            "{x:?} != {y:?}"
        );
    }

    #[test]
    fn coupled_minor_pivots_match_fresh_factorizations() {
        let d = SimplexData::from_raw(
            3,
            3,
            &[0, 3, 6, 9],
            &[0, 1, 2, 0, 1, 2, 0, 1, 2],
            &[2., 0.5, 0.3, 0.1, 2., 0.2, 0.2, 0.1, 2.],
            &[1.; 3],
            &[0.; 3],
            &[f64::INFINITY; 3],
            &[1.; 3],
            &[f64::INFINITY; 3],
        );
        let solver = DualSimplexSolver::with_defaults();
        let mut b = crash::slack_basis(&d);
        let mut pricing = DualPricing::new(PricingStrategy::DualSteepestEdge, 3);
        pricing.rebuild_infeasible_list(&d, &b, &[0.; 3], 1e-7);
        let mut nb = NonbasicSet::new(6);
        nb.rebuild(&b);
        let mut batch = Batch::with_width(&d, 3);
        let mut ws = SolveWorkspace::new(3);
        ws.ratio.init_alpha(6);
        let mut xb = [0.; 3];
        for step in 0..3 {
            let lu = solver.factorize_basis(&d, &b).unwrap();
            let (k, _, _) = batch
                .choose(
                    step,
                    Major {
                        d: &d,
                        b: &b,
                        lu: &lu,
                        nb: &nb,
                        y: &[0.; 3],
                        xb: &xb,
                        config: &solver.config,
                        dual: &d.cost,
                        pricing: &pricing,
                    },
                )
                .unwrap();
            assert_eq!(batch.step, step);
            assert!(batch.install(&mut ws));
            let mut unit = [0.; 3];
            unit[k] = 1.;
            let mut rho = [0.; 3];
            lu.btran(&unit, &mut rho);
            close(&ws.pivot_row_dense, &rho);
            let mut alpha = [0.; 6];
            d.row_price(&rho, &mut alpha);
            close(&ws.ratio.alpha, &alpha);
            let mut expected = [0.; 3];
            lu.ftran(&rho, &mut expected);
            close(batch.edge(), &expected);
            assert!(!batch.forward((k + 1) % 3, &mut ws));
            assert!(batch.forward(k, &mut ws));
            let mut column = [0.; 3];
            for (i, v) in d.column(k) {
                column[i] = v;
            }
            lu.ftran(&column, &mut expected);
            close(&ws.pivot_col, &expected);
            batch.advance(k, k, &ws);
            b.pivot(k, k, VarStatus::AtUpper);
            xb[k] = 0.5;
        }
        assert_eq!(batch.count, 0);
        assert!(!batch.install(&mut ws));
    }
}
