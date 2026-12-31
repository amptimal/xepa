//! Primal heuristic for large unit commitment models. An unfinished barrier
//! iterate suggests on/off states. Only the checked dispatch can enter the tree.
//! A separate Lagrangian bound uses the original matrix and objective.
//! The fixed dispatch and the barrier objective are never proof bounds.

use std::time::{Duration, Instant};
use xepa_core::model::{CommitmentRole, StructureHints};
use xepa_core::{CsrMatrix, Integrality, LpProblem, ObjSense};
use xepa_mip::{
    DomainPlugin, DomainProposal,
    heuristics::{compute_objective, is_integer_feasible},
};
fn int(p: &LpProblem, j: usize) -> bool {
    p.integrality[j] != Integrality::Continuous
}
use xepa_core::standard_form::{StandardFormLP, to_standard_form};
use xepa_ipm::{IPMSettings, IPMSolver, IPMStatus};
use xepa_presolve::Presolver;
use xepa_simplex::session::LpSession;
use xepa_simplex::solve::{DualSimplexSolver, SimplexConfig, SimplexStatus};

mod chains;
mod grid;
mod paths;
mod patterns;
mod reuse;
pub use reuse::CommitmentMemory;
mod windows;

/// Domain plugin implementing temporal unit-commitment primal guides,
/// Lagrangian path pricing, and cross-round schedule memory.
pub struct UcPlugin<'a> {
    memory: Option<&'a mut CommitmentMemory>,
}

impl UcPlugin<'static> {
    pub fn new() -> Self {
        Self { memory: None }
    }
}

impl Default for UcPlugin<'static> {
    fn default() -> Self {
        Self::new()
    }
}

impl<'a> UcPlugin<'a> {
    pub fn with_memory(memory: &'a mut CommitmentMemory) -> Self {
        Self {
            memory: Some(memory),
        }
    }
}

impl DomainPlugin for UcPlugin<'_> {
    fn name(&self) -> &'static str {
        "UC"
    }

    fn eligibility_error(&self, problem: &LpProblem) -> Option<&'static str> {
        eligibility_error(problem)
    }

    fn recovery_window(&self, problem: &LpProblem, limit: Duration) -> Duration {
        // A verified windowed incumbent is worth preserving when the
        // unrestricted root would exceed the same workspace budget.
        // The caller reports Feasible and keeps the true bound/gap.
        if use_grid_guide(problem)
            && guide_peak_bytes(footprint(problem), problem) > workspace_bytes()
        {
            return limit;
        }
        recovery_window(problem, limit)
    }

    fn seed(
        &mut self,
        problem: &LpProblem,
        csr: &CsrMatrix,
        hints: Option<&StructureHints>,
        deadline: Instant,
        gap_target: f64,
    ) -> Option<DomainProposal> {
        seed_with_memory_and_hints(
            problem,
            csr,
            hints,
            deadline,
            gap_target,
            self.memory.as_deref_mut(),
        )
        .map(|(x, iterations, lower_bound)| DomainProposal {
            x,
            iterations,
            lower_bound,
        })
    }
}

/// Group verified binary commitment columns by unit ID directly from modeler-supplied
/// `StructureHints::commitment` (`col -> (unit, bus, zone)`), avoiding structural
/// guessing when `surge` passes explicit unit-commitment metadata.
pub fn commitment_units_from_hints(
    p: &LpProblem,
    hints: &xepa_core::model::StructureHints,
) -> std::collections::BTreeMap<u32, Vec<usize>> {
    let mut by_unit: std::collections::BTreeMap<u32, Vec<usize>> =
        std::collections::BTreeMap::new();
    for (&col, &(unit, _bus, _zone)) in &hints.commitment {
        if col < p.num_cols && int(p, col) && p.col_lower[col] >= 0.0 && p.col_upper[col] <= 1.0 {
            by_unit.entry(unit).or_default().push(col);
        }
    }
    for cols in by_unit.values_mut() {
        cols.sort_unstable();
        cols.dedup();
    }
    by_unit
}
#[cfg(test)]
use grid::factor_sums;
use patterns::Patterns;

// The pooled guide pays for itself on very large grids and on medium
// models dominated by continuous dispatch. Retain the original guide on
// smaller or more heavily discrete problems, where pooling can cost more
// than the fill it saves.
const LARGE_GRID_COLS: usize = 500_000;
fn use_grid_guide(p: &LpProblem) -> bool {
    p.num_cols > LARGE_GRID_COLS || (p.num_cols > 100_000 && p.num_integers() <= p.num_cols / 50)
}

struct Event {
    previous: Option<usize>,
    state: usize,
    start: usize,
    stop: Option<usize>,
    initial: f64,
}

struct Schedule {
    events: Vec<Event>,
    states: Vec<bool>,
    terminal: Vec<(usize, usize)>,
    discrete_rows: Vec<usize>,
}

impl Schedule {
    fn recognize_with_hints(
        p: &LpProblem,
        a: &CsrMatrix,
        hints: Option<&StructureHints>,
    ) -> Option<Self> {
        if let Some(h) = hints
            && !h.temporal.is_empty()
            && let Some(schedule) = Self::from_hints(p, a, h)
        {
            return Some(schedule);
        }
        Self::recognize(p, a)
    }

    /// Build a verified transition schedule directly from explicit chronological
    /// `StructureHints::temporal` metadata without guessing column order.
    /// Every transition equation is checked against the actual sparse matrix.
    fn from_hints(p: &LpProblem, a: &CsrMatrix, hints: &StructureHints) -> Option<Self> {
        use std::collections::BTreeMap;
        if (0..p.num_cols).any(|j| int(p, j) && (p.col_lower[j] != 0. || p.col_upper[j] != 1.)) {
            return None;
        }
        #[derive(Default)]
        struct Slot {
            state: Option<usize>,
            start: Option<usize>,
            stop: Option<usize>,
            initial_on: Option<bool>,
        }
        let mut by_unit: BTreeMap<u32, BTreeMap<u32, Slot>> = BTreeMap::new();
        for (&col, hint) in &hints.temporal {
            if col >= p.num_cols || !int(p, col) {
                continue;
            }
            let slot = by_unit
                .entry(hint.unit)
                .or_default()
                .entry(hint.period)
                .or_default();
            match hint.role {
                CommitmentRole::State => {
                    if slot.state.replace(col).is_some() {
                        return None;
                    }
                    if hint.initial_on.is_some() {
                        slot.initial_on = hint.initial_on;
                    }
                }
                CommitmentRole::Start => {
                    if slot.start.replace(col).is_some() {
                        return None;
                    }
                }
                CommitmentRole::Stop => {
                    if slot.stop.replace(col).is_some() {
                        return None;
                    }
                }
                CommitmentRole::Dispatch | CommitmentRole::Reserve => {}
            }
        }
        if by_unit.is_empty() {
            return None;
        }
        let discrete_rows: Vec<usize> = (0..p.num_rows)
            .filter(|&i| {
                let (js, _) = a.row_slice(i);
                !js.is_empty() && js.iter().all(|&j| int(p, j))
            })
            .collect();
        let has_equation = |terms: &[(usize, f64)], rhs: f64| -> bool {
            let Some(&(probe, _)) = terms.first() else {
                return false;
            };
            let mut expected = terms.to_vec();
            expected.sort_unstable_by_key(|&(j, _)| j);
            for &i in p.a_matrix.col_slice(probe).0 {
                if p.row_lower[i] != rhs || p.row_upper[i] != rhs {
                    continue;
                }
                let (js, vs) = a.row_slice(i);
                if js.len() == expected.len()
                    && js
                        .iter()
                        .copied()
                        .zip(vs.iter().copied())
                        .eq(expected.iter().copied())
                {
                    return true;
                }
            }
            false
        };
        let mut states = vec![false; p.num_cols];
        let mut used = vec![false; p.num_cols];
        let mut events = Vec::new();
        let mut terminal = Vec::new();
        for periods in by_unit.values() {
            let mut prev_state: Option<usize> = None;
            for slot in periods.values() {
                let state = slot.state?;
                if std::mem::replace(&mut used[state], true) {
                    return None;
                }
                states[state] = true;
                match (slot.start, slot.stop) {
                    (Some(start), stop) => {
                        if std::mem::replace(&mut used[start], true) {
                            return None;
                        }
                        if let Some(s) = stop
                            && std::mem::replace(&mut used[s], true)
                        {
                            return None;
                        }
                        let mut terms = vec![(state, 1.), (start, -1.)];
                        if let Some(prev) = prev_state {
                            terms.push((prev, -1.));
                        }
                        if let Some(s) = stop {
                            terms.push((s, 1.));
                        }
                        let rhs = if prev_state.is_some() {
                            if has_equation(&terms, 0.) {
                                0.
                            } else {
                                return None;
                            }
                        } else if let Some(init) = slot.initial_on {
                            let r = if init { 1. } else { 0. };
                            if has_equation(&terms, r) {
                                r
                            } else {
                                return None;
                            }
                        } else if has_equation(&terms, 0.) {
                            0.
                        } else if has_equation(&terms, 1.) {
                            1.
                        } else {
                            return None;
                        };
                        events.push(Event {
                            previous: prev_state,
                            state,
                            start,
                            stop,
                            initial: rhs,
                        });
                    }
                    (None, Some(stop)) => {
                        if std::mem::replace(&mut used[stop], true) {
                            return None;
                        }
                        if prev_state.is_none()
                            && (has_equation(&[(state, 1.), (stop, 1.)], 1.)
                                || has_equation(&[(state, -1.), (stop, -1.)], -1.))
                        {
                            terminal.push((state, stop));
                        } else {
                            return None;
                        }
                    }
                    (None, None) => {
                        if !has_equation(&[(state, 1.)], 1.) {
                            return None;
                        }
                    }
                }
                prev_state = Some(state);
            }
        }
        if events.is_empty()
            || !events.iter().any(|e| e.stop.is_some())
            || used.iter().filter(|&&v| v).count() * 10 < p.num_integers() * 9
        {
            return None;
        }
        Some(Self {
            events,
            terminal,
            states,
            discrete_rows,
        })
    }

    fn recognize(p: &LpProblem, a: &CsrMatrix) -> Option<Self> {
        if (0..p.num_cols).any(|j| int(p, j) && (p.col_lower[j] != 0. || p.col_upper[j] != 1.)) {
            return None;
        }
        if let Some(schedule) = chains::recognize(p, a) {
            return Some(schedule);
        }
        // A reduced model may omit a fixed startup or shutdown. Such
        // transitions lack a complete pair and use the original export order.
        let mut states = vec![false; p.num_cols];
        let mut used = vec![false; p.num_cols];
        let mut events = vec![];
        let mut terminal = vec![];
        let mut discrete_rows = vec![];
        for i in 0..p.num_rows {
            let (js, vs) = a.row_slice(i);
            if js.is_empty() || !js.iter().all(|&j| int(p, j)) {
                continue;
            }
            discrete_rows.push(i);
            let rhs = p.row_lower[i];
            if rhs != p.row_upper[i] {
                continue;
            }
            // CSR preserves the Surge export order within each equation.
            // state - previous - startup + shutdown = 0.
            // Surge omits variables already fixed by the market model.
            // A missing shutdown forces a nondecreasing transition.
            let (previous, state, start, stop) = match vs {
                [1., -1., 1.] if rhs == 0. || rhs == 1. => (None, js[0], js[1], Some(js[2])),
                [-1., 1., -1., 1.] if rhs == 0. => (Some(js[0]), js[1], js[2], Some(js[3])),
                [1., -1.] if rhs == 0. || rhs == 1. => (None, js[0], js[1], None),
                [-1., 1., -1.] if rhs == 0. => (Some(js[0]), js[1], js[2], None),
                // With startup fixed at zero, an initially online unit
                // either stays online or shuts down.
                [1., 1.] if rhs == 1. => {
                    if std::mem::replace(&mut used[js[0]], true) {
                        return None;
                    }
                    states[js[0]] = true;
                    terminal.push((js[0], js[1]));
                    continue;
                }
                [-1., -1.] if rhs == -1. => {
                    terminal.push((js[0], js[1]));
                    continue;
                }
                [1.] if rhs == 1. => {
                    states[js[0]] = true;
                    continue;
                }
                _ => continue,
            };
            for j in [Some(state), Some(start), stop].into_iter().flatten() {
                if std::mem::replace(&mut used[j], true) {
                    return None;
                }
            }
            states[state] = true;
            events.push(Event {
                previous,
                state,
                start,
                stop,
                initial: rhs,
            });
        }
        if events.is_empty()
            || !events.iter().any(|e| e.stop.is_some())
            || terminal
                .iter()
                .any(|&(prev, start)| !states[prev] || std::mem::replace(&mut used[start], true))
            || used.iter().filter(|&&v| v).count() * 10 < p.num_integers() * 9
            || events
                .iter()
                .any(|e| e.previous.is_some_and(|j| !states[j]))
        {
            return None;
        }
        Some(Self {
            events,
            terminal,
            states,
            discrete_rows,
        })
    }

    // Initial dispatch and down-ramp limits can require continued output
    // even after rounding an on/off variable down. Avoid paying for that
    // output through an expensive slack in the capacity constraint. These
    // lower estimates guide rounding only. No model bounds are changed.
    fn cover_min_output(&self, p: &LpProblem, a: &CsrMatrix, x: &mut [f64]) -> bool {
        self.cover_output(p, a, x, false)
    }

    fn cover_output(&self, p: &LpProblem, a: &CsrMatrix, x: &mut [f64], guide: bool) -> bool {
        let mut floor = p.col_lower.clone();
        // Surge may keep fixed-zero ramp slacks in its matrix layout.
        let fixed_zero = |j: usize| p.col_lower[j] == 0. && p.col_upper[j] == 0. && !int(p, j);
        for i in 0..p.num_rows {
            let (js, vs) = a.row_slice(i);
            // -p[0] + a u[0] <= b, with an optional status term.
            if js.len() > 3 || !p.row_upper[i].is_finite() {
                continue;
            }
            let mut terms = js
                .iter()
                .copied()
                .zip(vs.iter().copied())
                .filter(|(j, _)| !fixed_zero(*j));
            match (terms.next(), terms.next(), terms.next()) {
                (Some((j, -1.)), None, _) if !int(p, j) => {
                    floor[j] = floor[j].max(-p.row_upper[i]);
                }
                (Some((j, -1.)), Some((u, a)), None) | (Some((u, a)), Some((j, -1.)), None)
                    if !int(p, j) && self.states[u] =>
                {
                    floor[j] = floor[j].max(a * x[u] - p.row_upper[i]);
                }
                _ => {}
            }
        }
        // Follow p[from] - p[to] + a u <= ramp from positive floors.
        // Walk incident rows, so permuting periods cannot cut a chain
        // short. A contradictory rounded assignment may have a positive
        // cycle. Bound revisits per column and leave feasibility to the
        // independently checked dispatch.
        let mut queue = std::collections::VecDeque::new();
        let mut pending = vec![false; p.num_cols];
        let mut visits = vec![0_u8; p.num_cols];
        for (j, &v) in floor.iter().enumerate() {
            if v > 0. && !int(p, j) {
                pending[j] = true;
                queue.push_back(j);
            }
        }
        while let Some(from) = queue.pop_front() {
            pending[from] = false;
            visits[from] += 1;
            let (rows, values) = p.a_matrix.col_slice(from);
            for (&i, &v) in rows.iter().zip(values) {
                if v != 1. || p.row_upper[i] < 0. || !p.row_upper[i].is_finite() {
                    continue;
                }
                let (js, vs) = a.row_slice(i);
                if !(2..=4).contains(&js.len()) {
                    continue;
                }
                let mut to = None;
                let mut adjust = 0.;
                for (&j, &coef) in js.iter().zip(vs) {
                    if j == from || fixed_zero(j) {
                        continue;
                    }
                    if self.states[j] {
                        adjust += coef * x[j];
                    } else if coef == -1. && !int(p, j) && to.is_none() {
                        to = Some(j);
                    } else {
                        to = None;
                        break;
                    }
                }
                if let Some(j) = to {
                    let estimate = floor[from] + adjust - p.row_upper[i];
                    if estimate > floor[j] {
                        floor[j] = estimate;
                        if estimate > 0. && !pending[j] && visits[j] < 8 {
                            pending[j] = true;
                            queue.push_back(j);
                        }
                    }
                }
            }
        }
        let mut changed = false;
        for i in 0..p.num_rows {
            if p.row_upper[i] != 0. || p.row_lower[i].is_finite() {
                continue;
            }
            let (js, vs) = a.row_slice(i);
            // A slow unit can have many startup and shutdown trajectory
            // terms in one capacity row. Match the status, output and
            // optional slack by structure, independent of horizon length.
            if js.len() < 2 {
                continue;
            }
            let mut state = None;
            let mut output = None;
            let mut slack = None;
            let mut covered = 0.;
            let mut matched = true;
            for (&j, &v) in js.iter().zip(vs) {
                if int(p, j) && v < 0. {
                    if self.states[j] && state.replace(j).is_some() {
                        matched = false;
                        break;
                    }
                    covered -= v * x[j];
                } else if v == 1. && !int(p, j) && p.col_upper[j].is_finite() && output.is_none() {
                    output = Some(j);
                } else if v == -1.
                    && !int(p, j)
                    && p.col_lower[j] == 0.
                    && p.col_upper[j] == f64::INFINITY
                    && slack.is_none()
                {
                    slack = Some(j);
                } else {
                    matched = false;
                    break;
                }
            }
            if matched
                && let (Some(on), Some(q)) = (state, output)
                && x[on] == 0.
                && p.col_upper[on] >= 1.
                && (floor[q] > covered + 1e-6 || (guide && x[q] > covered + 1e-4))
                // A hard capacity row has no slack to buy.
                && slack.is_none_or(|s| p.cost[s] > 100. * p.cost[q].abs())
            {
                x[on] = 1.;
                changed = true;
            }
        }
        changed
    }

    // For an offline reserve r, M*u + r <= M permits response only
    // when u is off. Adjacent units with similar fractional activity
    // can otherwise all round the same way. Break those ties before
    // reconstructing events. This changes the heuristic only.
    fn balance_reserves(&self, p: &LpProblem, a: &CsrMatrix, x: &mut [f64], refine: bool) {
        let cutoff = if refine { 0.97 } else { 0.93 };
        let mut active = vec![false; p.num_cols];
        for i in 0..p.num_rows {
            let (js, vs) = a.row_slice(i);
            if let ([j, k], [w, 1.]) | ([k, j], [1., w]) = (js, vs)
                && *w > 0.
                && *w == p.row_upper[i]
                && self.states[*j]
                && !int(p, *k)
                && p.cost[*k] == 0.
                && p.col_lower[*k] >= 0.
                && x[*k] > 1e-4
                && x[*j] > 0.01
                && x[*j] < cutoff
            {
                active[*j] = true;
            }
        }
        if refine {
            Self::spread_reserves(&active, x);
            return;
        }
        let mut previous = 0.;
        for j in 0..p.num_cols {
            let v = x[j];
            if active[j] {
                if v >= 0.5 && j > 0 && self.states[j - 1] && (previous - v).abs() < 1e-3 {
                    x[j] = 0.;
                } else if v < 0.5
                    && j + 1 < p.num_cols
                    && self.states[j + 1]
                    && (x[j + 1] - v).abs() < 1e-3
                {
                    x[j] = 1.;
                }
            }
            previous = v;
        }
    }

    // In a long run of tied fractional commitments a single threshold
    // either buys all of the output or loses all offline response.
    // Stagger the thresholds at the midpoints of equal intervals. For
    // identical inputs the number rounded up is nearest to their sum.
    // Keep the fractional scores for the subsequent time projection.
    fn spread_reserves(active: &[bool], x: &mut [f64]) {
        let mut j = 0;
        while j < x.len() {
            if !active[j] {
                j += 1;
                continue;
            }
            let first = j;
            j += 1;
            while j < x.len() && active[j] && (x[j] - x[j - 1]).abs() < 1e-3 {
                j += 1;
            }
            let tied = &mut x[first..j];
            let n = tied.len();
            if n >= 4 {
                for (rank, v) in tied.iter_mut().enumerate() {
                    let threshold = (rank as f64 + 0.5) / n as f64;
                    *v = (*v + (0.5 - threshold)).clamp(0., 1.);
                }
            } else if n > 1 {
                // For a pair or triple retain the end choices for each
                // service, as in the quick split.
                let middle = if tied[0] < 0.5 { 1. } else { 0. };
                tied.fill(middle);
                tied[0] = 1.;
                tied[n - 1] = 0.;
            }
        }
    }

    // Minimize distance to the reserve-balanced guide over each unit's
    // minimum up/down windows. This is a proposal only. The full set of
    // discrete rows is still checked in repair, then dispatch is re-solved.
    fn project_runs(&self, p: &LpProblem, a: &CsrMatrix, x: &mut [f64], revisit: bool) {
        use std::collections::HashMap;
        let mut next = HashMap::new();
        let mut origin = HashMap::new();
        let mut lengths = HashMap::new();
        for e in &self.events {
            if let Some(prev) = e.previous {
                if next.insert(prev, e.state).is_some() {
                    return; // Not a collection of chains.
                }
            }
            if e.previous.is_some() || revisit {
                origin.insert(e.start, (e.state, 1));
                if let Some(stop) = e.stop {
                    origin.insert(stop, (e.state, 0));
                }
            }
        }
        for &i in &self.discrete_rows {
            let (js, vs) = a.row_slice(i);
            if !(3..=96).contains(&js.len()) || p.row_lower[i] == p.row_upper[i] {
                continue;
            }
            let Some(k) = vs.iter().position(|&v| v != 1.) else {
                continue;
            };
            let Some(&(first, on)) = origin.get(&js[k]) else {
                continue;
            };
            let n = js.len() - 1;
            if !(if on == 1 {
                vs[k] == -(n as f64) && p.row_lower[i] == 0.
            } else {
                vs[k] == n as f64 && p.row_upper[i] == n as f64
            }) {
                continue;
            }
            let mut expected = Some(first);
            let consecutive = js.iter().enumerate().all(|(l, &j)| {
                if l == k {
                    return true;
                }
                let ok = expected == Some(j) && vs[l] == 1.;
                expected = next.get(&j).copied();
                ok
            });
            if consecutive {
                let span = lengths.entry(first).or_insert([1, 1]);
                span[on] = span[on].max(n);
            }
        }
        for e in self.events.iter().filter(|e| e.previous.is_none()) {
            let mut chain = vec![e.state];
            while let Some(&j) = next.get(chain.last().unwrap()) {
                chain.push(j);
                if chain.len() > u128::BITS as usize {
                    break;
                }
            }
            if !(4..=u128::BITS as usize).contains(&chain.len()) {
                continue;
            }
            let periods: Vec<_> = chain
                .iter()
                .map(|j| (x[*j], lengths.get(j).copied().unwrap_or([1, 1])))
                .collect();
            // In the fast guide, rows longer than 16 entries are omitted.
            // Rounding off an initially running unit can then lock it out
            // for most of the horizon. Include its known pre-horizon state
            // and let the projection choose when to shut down. Charge a
            // modest online penalty so a second peak does not automatically
            // bridge an extended low-demand interval.
            let path = if revisit && e.initial == 1. && periods[0].1[0] >= 16 {
                let trial = Self::run_path(&periods, 1, 0.2);
                let ordinary = Self::nearest_run(&periods);
                let misses = |bits: u128| {
                    periods
                        .iter()
                        .rev()
                        .enumerate()
                        .filter(|(t, (v, _))| (*v - ((bits >> t) & 1) as f64).abs() > 0.9)
                        .count()
                };
                // The ordinary path ignores a shutdown in the first period.
                // Compare against it only if that choice was to stay on.
                if periods[0].0 < 0.5 || misses(trial) <= misses(ordinary) {
                    trial
                } else {
                    ordinary
                }
            } else {
                Self::nearest_run(&periods)
            };
            for (t, &j) in chain.iter().rev().enumerate() {
                x[j] = ((path >> t) & 1) as f64;
            }
        }
    }

    // Labels with identical last state and earliest free period have
    // identical possible suffixes. Store just the best prefix as bits.
    fn nearest_run(periods: &[(f64, [usize; 2])]) -> u128 {
        let initial = usize::from(periods[0].0 >= 0.5);
        Self::run_path(&periods[1..], initial, 0.) | ((initial as u128) << (periods.len() - 1))
    }

    fn run_path(periods: &[(f64, [usize; 2])], initial: usize, online_penalty: f64) -> u128 {
        let mut labels = vec![(initial, 0, 0., 0u128)];
        let mut next: Vec<(usize, usize, f64, u128)> = Vec::new();
        for (t, &(guide, span)) in periods.iter().enumerate() {
            next.clear();
            for &(prev, free, cost, bits) in &labels {
                for state in 0..=1 {
                    if prev != state && t < free {
                        continue;
                    }
                    let until = if prev == state {
                        free.max(t + 1)
                    } else {
                        t + span[state]
                    };
                    let value = cost + (state as f64 - guide).abs() + online_penalty * state as f64;
                    let path = (bits << 1) | state as u128;
                    let label = (state, until, value, path);
                    if let Some(old) = next.iter_mut().find(|l| l.0 == state && l.1 == until) {
                        if value < old.2 {
                            *old = label;
                        }
                    } else {
                        next.push(label);
                    }
                }
            }
            std::mem::swap(&mut next, &mut labels);
        }
        labels
            .into_iter()
            .min_by(|a, b| a.2.total_cmp(&b.2).then(a.3.cmp(&b.3)))
            .unwrap()
            .3
    }

    // Repair can propagate one early rounding choice through a long run.
    // If most forced flips overturn a nearly integral state, try a second
    // path through the minimum up/down windows before paying for dispatch.
    fn run_distance(&self, guide: &[f64], path: &[f64]) -> (usize, usize, f64) {
        let mut flips = 0;
        let mut severe = 0;
        let mut distance = 0.;
        for e in &self.events {
            let v = guide[e.state].clamp(0., 1.);
            let delta = (v - path[e.state]).abs();
            distance += delta;
            if path[e.state] != v.round() {
                flips += 1;
                severe += usize::from(delta > 0.9);
            }
        }
        (flips, severe, distance)
    }

    fn reconsider_runs(
        &self,
        p: &LpProblem,
        a: &CsrMatrix,
        target: &[f64],
        repaired: &mut Vec<f64>,
    ) {
        let (flips, severe, distance) = self.run_distance(target, repaired);
        if severe * 2 <= flips {
            return;
        }
        let mut guide = target.to_vec();
        self.project_runs(p, a, &mut guide, true);
        if self.repair(p, a, &mut guide, false).is_some() {
            let (_, misses, cost) = self.run_distance(target, &guide);
            if misses < severe && cost < distance {
                *repaired = guide;
            }
        }
    }

    // A second proposal keeps marginal capacity online. It changes only
    // the state rounding decision. Rebuild the start/stop events and
    // check all discrete rows before spending time on another dispatch.
    fn reserve_alternative(
        &self,
        p: &LpProblem,
        a: &CsrMatrix,
        mut guide: Vec<f64>,
        current: &[f64],
        windows: bool,
    ) -> Option<Vec<f64>> {
        let mut changed = false;
        for (j, value) in guide.iter_mut().enumerate() {
            if self.states[j] && (0.05..0.5).contains(value) && p.col_upper[j] >= 1. {
                *value = 1.;
                changed = true;
            }
        }
        if !changed {
            return None;
        }
        self.repair(p, a, &mut guide, windows)?;
        (0..p.num_cols)
            .any(|j| int(p, j) && guide[j] != current[j])
            .then_some(guide)
    }

    // A pooled fractional guide can shut down an entire block of marginal
    // units, leaving too little synchronized capacity. Try extending runs
    // already paid for, including those active before the horizon. Rebuild
    // the transition variables before checking the discrete constraints.
    // A paid shortfall is a positive-cost singleton in an aggregate
    // requirement. Follow its substitutes back to their online capacity
    // rows. An offline-only award has the opposite commitment sign and
    // must not by itself trigger a start. These are proposal hints only.
    fn restore_scarce_runs(
        &self,
        p: &LpProblem,
        a: &CsrMatrix,
        dispatch: &[f64],
        current: &[f64],
    ) -> Option<Vec<f64>> {
        let mut wanted = vec![false; p.num_cols];
        for (j, &value) in dispatch.iter().enumerate() {
            if p.cost[j] <= 0. || value <= 1e-6 || p.col_lower[j] < 0. || int(p, j) {
                continue;
            }
            let ([i], [direction]) = p.a_matrix.col_slice(j) else {
                continue;
            };
            let (js, vs) = a.row_slice(*i);
            if js.len() < 3 || p.row_lower[*i] == p.row_upper[*i] {
                continue;
            }
            for (&k, &v) in js.iter().zip(vs) {
                if k != j
                    && v * direction > 0.
                    && !int(p, k)
                    && p.cost[k] < p.cost[j]
                    && p.col_lower[k] >= 0.
                {
                    wanted[k] = true;
                }
            }
        }
        let mut needed = Vec::new();
        for (j, &state) in self.states.iter().enumerate() {
            if !state || current[j] != 0. || p.col_upper[j] < 1. {
                continue;
            }
            let (is, vs) = p.a_matrix.col_slice(j);
            if is.iter().zip(vs).any(|(&i, &weight)| {
                let (js, cs) = a.row_slice(i);
                (weight < 0. && p.row_upper[i] == 0. || weight > 0. && p.row_lower[i] == 0.)
                    && js
                        .iter()
                        .zip(cs)
                        .any(|(&k, &v)| wanted[k] && weight * v < 0.)
            }) {
                needed.push(j);
            }
        }
        if needed.is_empty() {
            return None;
        }
        let prev: std::collections::HashMap<_, _> =
            self.events.iter().map(|e| (e.state, e.previous)).collect();
        let mut next = current.to_vec();
        for mut j in needed {
            while next[j] == 0. && p.col_upper[j] >= 1. {
                next[j] = 1.;
                let Some(&Some(k)) = prev.get(&j) else { break };
                j = k;
            }
        }
        self.repair_events(p, a, &mut next, true)?;
        (next != current).then_some(next)
    }

    fn extend_online_runs(
        &self,
        p: &LpProblem,
        a: &CsrMatrix,
        current: &[f64],
    ) -> Option<Vec<f64>> {
        self.extend_affordable_runs(p, a, current, f64::INFINITY)
    }

    // Use the lower median positive holding bid to identify the common
    // price tier without depending on currency, grid size or a single
    // outlier. Zero-cost controls remain eligible. Never turn a unit off
    // just because the guide already selected an expensive run.
    fn holding_tier(&self, p: &LpProblem) -> Option<f64> {
        let mut fees: Vec<_> = self
            .states
            .iter()
            .enumerate()
            .filter_map(|(j, &state)| (state && p.cost[j] > 0.).then_some(p.cost[j]))
            .collect();
        let middle = fees.len().checked_sub(1)? / 2;
        let (_, &mut limit, _) = fees.select_nth_unstable_by(middle, f64::total_cmp);
        fees.iter().any(|&v| v > limit).then_some(limit)
    }

    fn extend_affordable_runs(
        &self,
        p: &LpProblem,
        a: &CsrMatrix,
        current: &[f64],
        limit: f64,
    ) -> Option<Vec<f64>> {
        let mut next = current.to_vec();
        // Follow predecessor links rather than assuming event storage order.
        let mut successors = vec![usize::MAX; p.num_cols];
        let mut online = Vec::new();
        for e in &self.events {
            if let Some(j) = e.previous {
                successors[j] = e.state;
            }
            if current[e.state] == 1. || (e.previous.is_none() && e.initial == 1.) {
                online.push(e.state);
            }
        }
        // When startup is fixed at zero the first transition reduces
        // to state + stop = 1. This is an initially online unit even
        // if the rounded state schedules an immediate shutdown.
        for &(j, _) in &self.terminal {
            if self.states[j] {
                online.push(j);
            }
        }
        while let Some(j) = online.pop() {
            if p.col_upper[j] < 1. || (current[j] != 1. && p.cost[j] > limit) {
                continue;
            }
            next[j] = 1.;
            let k = successors[j];
            if k != usize::MAX && next[k] == 0. {
                online.push(k);
            }
        }
        if next == current {
            return None;
        }
        self.repair_events(p, a, &mut next, true)?;
        (0..p.num_cols)
            .any(|j| int(p, j) && next[j] != current[j])
            .then_some(next)
    }

    // Keep zero-holding-cost auxiliary controls in their initial on
    // state when there is little time for another dispatch. In a network
    // model this avoids rounding a fractional line opening into an island.
    // Only the proposed integer point changes. Never pin the search or
    // alter the unrestricted relaxation used for a bound.
    fn preserve_controls(
        &self,
        p: &LpProblem,
        a: &CsrMatrix,
        hints: &StructureHints,
        x: &mut [f64],
    ) -> usize {
        if hints.commitment.is_empty() {
            return 0;
        }
        let mut successors = std::collections::HashMap::new();
        let mut heads = Vec::new();
        for e in &self.events {
            if p.cost[e.state] != 0.
                || hints.temporal.contains_key(&e.state)
                || hints.commitment.contains_key(&e.state)
                || p.col_upper[e.state] < 1.
            {
                continue;
            }
            if let Some(prev) = e.previous {
                successors.insert(prev, e.state);
            } else if e.initial == 1. {
                heads.push(e.state);
            }
        }
        let mut changes = 0;
        let mut next = x.to_vec();
        for mut j in heads {
            loop {
                if next[j] != 1. {
                    next[j] = 1.;
                    changes += 1;
                }
                let Some(k) = successors.remove(&j) else {
                    break;
                };
                j = k;
            }
        }
        if changes > 0 && self.repair_events(p, a, &mut next, true).is_some() {
            x.copy_from_slice(&next);
            changes
        } else {
            0
        }
    }

    // Rounding a fractional shutdown can lock out a running unit through
    // a later peak. Walk back from each restart to the last known online
    // period. Presolve can remove the first transition, so do not require
    // a complete chain or assume a missing predecessor was online.
    fn bridge_restarts(&self, x: &mut [f64]) -> bool {
        let by_state: std::collections::HashMap<_, _> =
            self.events.iter().map(|e| (e.state, e)).collect();
        let mut changed = false;
        let mut gap = Vec::new();
        for e in &self.events {
            if x[e.state] < 0.5 {
                continue;
            }
            let mut prev = e.previous;
            gap.clear();
            while let Some(j) = prev {
                if x[j] >= 0.5 {
                    break;
                }
                let Some(step) = by_state.get(&j) else {
                    gap.clear();
                    break;
                };
                gap.push(j);
                if gap.len() >= self.events.len() || (step.previous.is_none() && step.initial != 1.)
                {
                    gap.clear();
                    break;
                }
                prev = step.previous;
            }
            for col in gap.drain(..) {
                x[col] = 1.;
                changed = true;
            }
        }
        changed
    }

    fn repair(
        &self,
        p: &LpProblem,
        a: &CsrMatrix,
        x: &mut [f64],
        event_windows: bool,
    ) -> Option<()> {
        if x.len() != p.num_cols || x.iter().any(|v| !v.is_finite()) {
            return None;
        }
        // In nonnegative-cost dispatch, rounding down a marginal unit
        // can force a high-penalty shortage. Try keeping it available.
        let keep = p.cost.iter().all(|&v| v >= 0.) && p.cost.iter().any(|&v| v > 0.);
        // A small fractional commitment may provide valuable reserves.
        // With large aggregated pools, keeping even the tiniest fractions
        // adds many unnecessary online units and startup costs.
        // After enforcing overlapping event windows, the remaining
        // fractional states provide a much tighter estimate of demand.
        // Retain a smaller cushion against shortage in this case.
        let keep_threshold = if event_windows {
            0.45
        } else if p.num_cols > LARGE_GRID_COLS {
            0.05
        } else {
            1e-3
        };
        for (j, v) in x.iter_mut().enumerate() {
            if int(p, j) {
                let threshold = if keep && self.states[j] {
                    keep_threshold
                } else {
                    0.5
                };
                *v = if *v >= threshold { 1. } else { 0. };
            }
        }
        self.repair_events(p, a, x, p.num_cols > LARGE_GRID_COLS)
    }

    // Rounding can split an online run into two starts in a capped
    // window. Bridge the shortest offline gaps first, retaining capacity
    // that the guide used. Require a single consecutive chain of starts,
    // since arbitrary sums of binaries need not describe the same unit.
    fn bridge_starts(
        events: &std::collections::HashMap<usize, &Event>,
        js: &[usize],
        cap: usize,
        x: &mut [f64],
    ) -> bool {
        let Some(chain) = js
            .iter()
            .map(|j| events.get(j).copied())
            .collect::<Option<Vec<_>>>()
        else {
            return false;
        };
        if cap == 0 || chain.windows(2).any(|w| w[1].previous != Some(w[0].state)) {
            return false;
        }
        let mut starts = 0;
        let mut gaps = Vec::new();
        let mut gap = 0;
        for (i, e) in chain.iter().enumerate() {
            if x[e.start] == 1. {
                if starts > 0 && gap < i {
                    gaps.push((i - gap, gap));
                }
                starts += 1;
            }
            if x[e.state] == 1. {
                gap = i + 1;
            }
        }
        if starts <= cap || gaps.len() < starts - cap {
            return false;
        }
        gaps.sort_unstable();
        for (len, first) in gaps.into_iter().take(starts - cap) {
            for e in &chain[first..first + len] {
                x[e.state] = 1.;
            }
        }
        true
    }

    fn repair_events(
        &self,
        p: &LpProblem,
        a: &CsrMatrix,
        x: &mut [f64],
        cover_output: bool,
    ) -> Option<()> {
        let mut by_start = None;
        for pass in 0..64 {
            for e in &self.events {
                let change = x[e.state] - e.previous.map_or(e.initial, |j| x[j]);
                x[e.start] = change.max(0.);
                if let Some(stop) = e.stop {
                    x[stop] = (-change).max(0.);
                } else if change < 0. {
                    x[e.state] = 1.;
                }
            }
            for &(previous, start) in &self.terminal {
                x[start] = 1. - x[previous];
            }
            // Extending an online run replaces a shutdown ramp by the
            // online rate. Rebuild the floors and transition variables
            // until they agree, including after minimum-time repairs.
            if cover_output && self.cover_min_output(p, a, x) {
                continue;
            }
            // Inspect one consistent assignment per pass. An extension can
            // invalidate a transition until events are rebuilt on the next pass.
            let mut bad = Vec::new();
            for &i in &self.discrete_rows {
                let (js, vs) = a.row_slice(i);
                let value: f64 = js.iter().zip(vs).map(|(&j, &v)| x[j] * v).sum();
                let (lo, hi) = (p.row_lower[i], p.row_upper[i]);
                if value < lo - 1e-7 || value > hi + 1e-7 {
                    bad.push(i);
                }
            }
            if bad.is_empty() {
                return Some(());
            }
            // Overlapping extensions can chase an alternating pattern
            // down the horizon. On a stalled schedule give earlier starts
            // priority. Rebuild superseded events on the next pass.
            if pass >= 7 {
                bad.sort_unstable_by_key(|&i| (a.row_slice(i).0[0], i));
            }
            let mut changed = false;
            for i in bad {
                let (js, vs) = a.row_slice(i);
                let (lo, hi) = (p.row_lower[i], p.row_upper[i]);
                if lo == f64::NEG_INFINITY
                    && hi >= 1.
                    && hi < js.len() as f64
                    && hi.fract() == 0.
                    && vs.iter().all(|&v| v == 1.)
                {
                    let events = by_start
                        .get_or_insert_with(|| self.events.iter().map(|e| (e.start, e)).collect());
                    changed |= Self::bridge_starts(events, js, hi as usize, x);
                    continue;
                }
                // Extend short runs only for recognized minimum up/down rows.
                let n = (js.len() - 1) as f64;
                let Some(k) = vs.iter().position(|&v| v != 1.) else {
                    continue;
                };
                if n < 2.
                    || self.states[js[k]]
                    || js
                        .iter()
                        .enumerate()
                        .any(|(l, &j)| l != k && (!self.states[j] || vs[l] != 1.))
                {
                    continue;
                }
                let on = if vs[k] == -n && lo == 0. {
                    1.
                } else if vs[k] == n && hi == n {
                    0.
                } else {
                    continue;
                };
                let first_state = if k == 0 { js[1] } else { js[0] };
                if pass >= 7 && x[first_state] != on {
                    continue;
                }
                for (l, &j) in js.iter().enumerate() {
                    if l != k {
                        x[j] = on;
                    }
                }
                changed = true;
            }
            if !changed {
                return None;
            }
        }
        None
    }
}

// Only a hint for rounding and price recovery. The scaled residuals
// are recomputed after undoing equilibration. The objective difference
// below is a quality filter, never a bound or termination criterion.
fn usable_stalled_hint(r: &xepa_ipm::IPMResult, rows: usize, cols: usize) -> bool {
    let scale = r.primal_objective.abs().max(r.dual_objective.abs()).max(1.);
    r.status == IPMStatus::NumericalError
        && r.iterations > 0
        && r.x.len() == cols
        && r.s.len() == cols
        && r.y.len() == rows
        && (0.0..=1e-7).contains(&r.primal_infeasibility)
        && (0.0..=1e-7).contains(&r.dual_infeasibility)
        && scale.is_finite()
        && (r.primal_objective - r.dual_objective).abs() <= 1e-3 * scale
        && r.x.iter().chain(&r.s).all(|&v| v.is_finite() && v >= 0.)
        && r.y.iter().all(|v| v.is_finite())
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BarrierGoal {
    Guide,
    Dispatch,
    PortableDispatch,
}

fn barrier(
    sf: &StandardFormLP<xepa_ipm::CscMatrix>,
    deadline: Instant,
    max_iterations: usize,
    pooled: bool,
    tolerance: f64,
    goal: BarrierGoal,
    mut observer: Option<&mut dyn FnMut(xepa_ipm::barrier::PrimalVisit<'_>) -> bool>,
) -> Option<xepa_ipm::IPMResult> {
    let primal_only = goal != BarrierGoal::Guide;
    // Degree-one elimination does not require pooling. Keep the network
    // rows on more discrete models and strip leaves only inside the KKT solve.
    let reduce = pooled || sf.a.num_rows >= 4096;
    let mut solve = |adaptive: bool| {
        let solver = IPMSolver::new(IPMSettings {
            tolerance,
            max_iterations,
            time_limit_secs: deadline
                .checked_duration_since(Instant::now())?
                .as_secs_f64(),
            ..Default::default()
        });
        let solver = if reduce {
            solver.with_leaf_reduction()
        } else {
            solver
        };
        let solver = if adaptive {
            solver.with_adaptive_refinement()
        } else {
            solver
        };
        let solver = if goal == BarrierGoal::PortableDispatch {
            solver.with_portable_factorization()
        } else {
            solver
        };
        if let Some(visit) = observer.as_deref_mut() {
            let stop = xepa_core::execution::token();
            return Some(solver.solve_until_primal(&sf.a, &sf.b, &sf.c, stop.as_deref(), visit));
        }
        Some(if let Some(stop) = xepa_core::execution::token() {
            solver.solve_with_cancel(&sf.a, &sf.b, &sf.c, &stop)
        } else {
            solver.solve(&sf.a, &sf.b, &sf.c)
        })
    };
    if std::env::var("XEPA_UC_TIMING").as_deref() == Ok("1") {
        eprintln!(
            "Xepa UC barrier start rows={} cols={} nnz={} remaining={:.2}s",
            sf.a.num_rows,
            sf.a.num_cols,
            sf.a.values.len(),
            deadline
                .saturating_duration_since(Instant::now())
                .as_secs_f64()
        );
    }
    let mut ipm = solve(reduce)?;
    if std::env::var("XEPA_UC_TIMING").as_deref() == Ok("1") {
        eprintln!(
            "Xepa UC barrier rows={} cols={} iterations={} status={:?} primal={:.4e} remaining={:.2}s",
            sf.a.num_rows,
            sf.a.num_cols,
            ipm.iterations,
            ipm.status,
            ipm.primal_infeasibility,
            deadline
                .saturating_duration_since(Instant::now())
                .as_secs_f64()
        );
    }
    // A cheap direction can derail the central path before backtracking
    // detects trouble. Recover guide prices with a single refined restart
    // on the same matrix, charging both attempts to the original deadline.
    if reduce && !primal_only && ipm.status == IPMStatus::NumericalError {
        if usable_stalled_hint(&ipm, sf.a.num_rows, sf.a.num_cols) {
            return Some(ipm);
        }
        drop(ipm);
        ipm = solve(false)?;
    }
    // A stalled dispatch is only a proposal. A normalized residual alone
    // cannot establish feasibility in original units. Recover and check
    // the unscaled rows before using it, and never use it as a bound.
    let stalled = primal_only
        && ipm.status == IPMStatus::NumericalError
        && ipm.primal_infeasibility.is_finite()
        && ipm.primal_infeasibility <= tolerance.max(1e-6)
        && ipm.x.iter().all(|v| v.is_finite());
    if !(stalled
        || matches!(
            ipm.status,
            IPMStatus::Optimal | IPMStatus::MaxIterations | IPMStatus::TimeLimit
        ))
        || ipm.iterations == 0
    {
        return None;
    }
    (ipm.x.len() == sf.a.num_cols).then_some(ipm)
}

// A long minimum-time inequality is weak in the continuous relaxation:
// a fraction of a start can be covered by production many periods later.
// When the guide has separate event windows, skip the weighted binary
// sums in that guide only. Repair and price recovery still use every row.
fn relax_guide_rows(p: &LpProblem, a: &CsrMatrix, relaxed: &mut LpProblem, windows: bool) {
    for i in 0..p.num_rows {
        if p.row_lower[i] == p.row_upper[i] {
            continue;
        }
        let (js, vs) = a.row_slice(i);
        if js.len() > 16
            || (windows
                && js.len() > 2
                && vs.iter().any(|v| v.abs() >= 2.)
                && js.iter().all(|&j| int(p, j)))
        {
            relaxed.row_lower[i] = f64::NEG_INFINITY;
            relaxed.row_upper[i] = f64::INFINITY;
        }
    }
}

// Large shortage penalties can dominate the initial barrier point by many
// orders of magnitude. Only the barrier objective changes. Recompute every
// candidate cost in the original units, and restore price units before
// applying the support bound or using the dispatch prices for feedback.
fn normalize_barrier_costs(costs: &mut [f64]) -> f64 {
    let largest = costs.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
    if largest < 1e6 || !largest.is_finite() {
        return 1.0;
    }
    let scale = largest / 1e3;
    for cost in costs {
        *cost /= scale;
    }
    scale
}

// Once standard form owns the coefficients, only the row sides,
// transformations and index maps are required for primal/price recovery.
// Only release storage on paths that cannot fall back to simplex.
fn release_barrier_matrix(ps: &mut xepa_presolve::PresolveResult) {
    use xepa_presolve::PostsolveStep;
    let lp = &mut ps.reduced;
    lp.a_matrix = xepa_core::CscMatrix::empty(lp.num_rows, lp.num_cols);
    // These records are no-ops in both postsolve and standard_price_hint.
    ps.postsolve_stack.retain(|step| {
        !matches!(
            step,
            PostsolveStep::EmptyRow { .. }
                | PostsolveStep::RedundantRow { .. }
                | PostsolveStep::SingletonRow { .. }
                | PostsolveStep::BoundTightened { .. }
        )
    });
    ps.postsolve_stack.shrink_to_fit();
}

fn guide(
    original: &LpProblem,
    p: &LpProblem,
    rows: Option<&CsrMatrix>,
    deadline: Instant,
    tight: bool,
    patterns: Option<&Patterns>,
    network_prices: &mut Vec<f64>,
) -> Option<(Vec<f64>, usize, Option<f64>)> {
    let local_rows = rows.is_none().then(|| p.a_matrix.to_csr());
    let a = rows.or(local_rows.as_ref())?;
    let mut relaxed = p.clone();
    relaxed.integrality.fill(Integrality::Continuous);
    // A compressed reserve requirement influences which marginal
    // generators must stay online. Preserve the remaining dense rows on
    // large grids, where even a single omitted reserve product can
    // materially weaken the bound. For tight gaps retain nodal balances at the root.
    let reserves = (tight || original.num_cols > LARGE_GRID_COLS)
        && (p.num_cols > original.num_cols || grid::shared_balances(p, a));
    let pooled = use_grid_guide(original);
    if !reserves {
        relax_guide_rows(p, a, &mut relaxed, tight && !pooled);
    }
    // Only the root needs a full network solve. In the child guides
    // reuse its locational price differences and pool the balances.
    let child = patterns.is_some() && !network_prices.is_empty();
    let pools = if pooled && (!tight || child) {
        grid::pooled_guide(&mut relaxed, a, 256)
    } else {
        Vec::new()
    };
    let deviations = grid::congestion(p, &mut relaxed, a, &pools, network_prices);
    if let Some(b) = patterns {
        b.extend(&mut relaxed);
    }
    // The temporary row copy of the compressed model can dominate
    // memory when held through presolve and the augmented KKT solve.
    drop(local_rows);
    let mut ps = Presolver {
        max_passes: if child { 1 } else { 4 },
        enable_doubletons: false,
        enable_bound_tightening: false,
        ..Default::default()
    }
    .presolve_until(&relaxed, Some(deadline))?;
    if ps.infeasible || ps.unbounded || ps.reduced.num_rows == 0 || ps.reduced.num_cols == 0 {
        return None;
    }
    let relaxed_rows = relaxed.num_rows;
    let fallback = (!pooled).then_some(relaxed);
    let mut sf = to_standard_form(&ps.reduced).into_matrix::<xepa_ipm::CscMatrix>();
    release_barrier_matrix(&mut ps);
    let cost_scale = normalize_barrier_costs(&mut sf.c);
    // More coupled rows can leave a large dual residual at the
    // short iteration limit. Keep the same wall deadline in both cases.
    let iterations = if pooled {
        // Leave more of the deadline for recovering a fully feasible dispatch
        // when even the reduced factor spans millions of variables.
        if original.num_cols > LARGE_GRID_COLS && original.cost.iter().all(|&c| c >= 0.) {
            96
        } else if original.num_cols > 1_000_000 {
            // Compare the actual barrier matrix to the workspace left
            // after retaining the original model.
            let barrier = model_bytes(sf.a.num_rows, sf.a.num_cols, sf.a.values.len());
            if workspace_required(footprint(original), barrier) <= workspace_bytes() {
                96
            } else {
                64
            }
        } else {
            78
        }
    } else if tight {
        // At a small requested gap, early barrier prices can leave more
        // uncertainty than the target even with a good integer schedule.
        80
    } else if p.num_rows > 300_000 {
        36
    } else {
        30
    };
    // With large penalties an early point can still be paying for
    // violations. Let the guide reach a usable schedule within its deadline.
    let mut ipm = barrier(
        &sf,
        deadline,
        if cost_scale > 1.0 {
            iterations.max(65)
        } else {
            iterations
        },
        pooled,
        if tight && pooled {
            1e-7
        } else if pooled {
            1e-5
        } else {
            1e-8
        },
        BarrierGoal::Guide,
        None,
    )?;
    if cost_scale != 1.0 {
        for price in &mut ipm.y {
            *price *= cost_scale;
        }
    }
    let bound = ps
        .standard_price_hint(relaxed_rows, &ipm.y)
        .and_then(|mut prices| {
            if Instant::now() >= deadline {
                return None;
            }
            if pooled {
                // Ignore every appended equality price. In particular, roundoff
                // in a sum's own price cannot invalidate the original bound.
                for pool in &pools {
                    pool.lift(&mut prices);
                }
                if let Some(signal) = deviations {
                    for (v, d) in prices.iter_mut().zip(signal) {
                        *v += d;
                    }
                }
                prices.truncate(original.num_rows);
                for (i, v) in prices.iter_mut().enumerate() {
                    if !v.is_finite()
                        || *v > 0. && !original.row_lower[i].is_finite()
                        || *v < 0. && !original.row_upper[i].is_finite()
                    {
                        *v = 0.;
                    }
                }
                let (mut lo, mut hi) = xepa_mip::relaxation::implied_box(original);
                if let Some(b) = patterns {
                    if !child {
                        network_prices.clone_from(&prices);
                    }
                    for eps in [1e-8, 1e-6, 1e-5] {
                        let q: Vec<_> = prices.iter().map(|v| v * (1. - eps)).collect();
                        if let Some(b) = b.bound(original, &q, &mut lo, &mut hi) {
                            return Some(b);
                        }
                    }
                    return None;
                }

                // Keep marginal prices close to the dual solution when the
                // requested gap is small. Fall back if a residual is unbounded.
                if tight {
                    let trial: Vec<_> = prices.iter().map(|v| v * (1. - 1e-8)).collect();
                    if let Some(b) =
                        xepa_mip::relaxation::enclosed_bound(original, &trial, &lo, &hi)
                    {
                        return Some(b);
                    }
                }
                for v in &mut prices {
                    *v *= 1. - 1e-5;
                }
                if network_prices.is_empty() {
                    network_prices.clone_from(&prices);
                }
                return xepa_mip::relaxation::enclosed_bound(original, &prices, &lo, &hi);
            }
            // Reuse the scratch clone, restoring every original row first.
            // Directed rounding encloses every feasible column value even
            // for columns with only one explicit bound.
            let mut relaxed = fallback?;
            relaxed.row_lower.copy_from_slice(&p.row_lower);
            relaxed.row_upper.copy_from_slice(&p.row_upper);
            (relaxed.col_lower, relaxed.col_upper) = xepa_mip::relaxation::implied_box(p);
            let end = deadline.min(Instant::now() + Duration::from_millis(150));
            // Interior prices near the feasibility boundary can have a tiny
            // wrong-sign residual on a one-sided column. Move towards zero,
            // then re-evaluate the entire support with directed rounding.
            for v in &mut prices {
                *v *= 1. - 1e-5;
            }
            if network_prices.is_empty() {
                network_prices.clone_from(&prices);
            }
            xepa_mip::safe_dual::recover(&relaxed, prices, end)
        });
    Some((
        ps.postsolve(&sf.recover_original_solution(&ipm.x)),
        ipm.iterations,
        bound,
    ))
}

// With a tiny positive epigraph cost, a stalled barrier can leave the
// variable far above every piece. Recompute the maximum from the other
// terms directly to avoid subtracting two huge nearly equal numbers.
// This changes only a candidate. The original model is checked afterwards.
fn tighten_epigraphs(p: &LpProblem, a: &CsrMatrix, x: &mut [f64], deadline: Instant) {
    if x.len() != p.num_cols || Instant::now() >= deadline {
        return;
    }
    'column: for j in 0..p.num_cols {
        if j % 4096 == 0 && Instant::now() >= deadline {
            break;
        }
        if p.cost[j] <= 0.
            || p.col_upper[j].is_finite()
            || x[j] <= p.col_lower[j]
            || !x[j].is_finite()
            || int(p, j)
        {
            continue;
        }
        let (rows, coeffs) = p.a_matrix.col_slice(j);
        let mut needed = p.col_lower[j];
        for (&i, &v) in rows.iter().zip(coeffs) {
            if v != 1. || !p.row_lower[i].is_finite() || p.row_upper[i] != f64::INFINITY {
                continue 'column;
            }
            let (js, vs) = a.row_slice(i);
            if js.len() > 32 {
                continue 'column;
            }
            let mut value = p.row_lower[i];
            for (&k, &w) in js.iter().zip(vs) {
                if k != j {
                    value = (-w).mul_add(x[k], value).next_up();
                }
            }
            if !value.is_finite() {
                continue 'column;
            }
            needed = needed.max(value);
        }
        // A free epigraph gets its lower bound entirely from these rows.
        // Skip unconstrained free columns.
        if needed.is_finite() {
            x[j] = x[j].min(needed);
        }
    }
}

fn fix_commitment(p: &LpProblem, fixed: &mut LpProblem, proposal: &[f64]) {
    for j in 0..p.num_cols {
        if int(p, j) {
            fixed.col_lower[j] = proposal[j];
            fixed.col_upper[j] = proposal[j];
        }
    }
}

fn checked_cost(p: &LpProblem, y: &[f64], proposal: &[f64]) -> Option<f64> {
    if y.len() != p.num_cols
        || proposal.len() != p.num_cols
        || !is_integer_feasible(p, y)
        || (0..p.num_cols)
            .any(|j| int(p, j) && (!proposal[j].is_finite() || (y[j] - proposal[j]).abs() > 1e-7))
    {
        return None;
    }
    let cost = compute_objective(p, y);
    cost.is_finite().then_some(cost)
}

// Check alternative schedules as strictly as the initial schedule.
// Postsolve may leave tiny bound/row errors. Project against the original
// matrix first and compare the resulting objective with the incumbent.
// A projection that changes even one commitment is not this proposal.
fn checked_retry(
    p: &LpProblem,
    rows: &CsrMatrix,
    candidate: &mut Vec<f64>,
    proposal: &[f64],
    deadline: Instant,
) -> Option<f64> {
    candidate.truncate(p.num_cols);
    if !xepa_mip::heuristics::valid_incumbent(p, candidate) {
        let end = deadline.min(Instant::now() + Duration::from_secs(8));
        *candidate = xepa_mip::heuristics::project_with_rows(p, rows, candidate, end)?;
        if !xepa_mip::heuristics::valid_incumbent(p, candidate) {
            return None;
        }
    }
    checked_cost(p, candidate, proposal)
}

// In a fixed schedule, costly shortage variables can keep thousands of
// otherwise redundant bounds alive. Try dispatch without them first.
// This is a primal restriction only. In particular no prices from this
// solve are used to bound the unrestricted problem.
fn penalty_trial(fixed: &LpProblem, guide: &[f64]) -> Option<LpProblem> {
    let bid = fixed.cost.iter().copied().fold(0., f64::min);
    if bid >= 0. {
        return None;
    }
    let mut expensive = Vec::new();
    for (j, &v) in guide.iter().enumerate() {
        if fixed.cost[j] > -10. * bid
            && fixed.col_lower[j] == 0.
            && fixed.col_upper[j] > 0.
            && !int(fixed, j)
        {
            // A visibly active penalty may already be needed by the guide.
            if !v.is_finite() || v.abs() > 0.01 {
                return None;
            }
            expensive.push(j);
        }
    }
    if expensive.len() * 100 < fixed.num_cols {
        return None;
    }
    let mut trial = fixed.clone();
    for j in expensive {
        trial.col_upper[j] = 0.;
    }
    Some(trial)
}

// Cheap restricted dispatch without large penalty columns. A restriction
// can remove all feasible points, so keep time for the full dispatch.
fn restricted_trial(
    input: &LpProblem,
    fixed: &LpProblem,
    proposal: &[f64],
    deadline: Instant,
) -> Option<Vec<f64>> {
    let trial = penalty_trial(fixed, proposal)?;
    let v = priced_dispatch(trial, deadline, None, true, None)?;
    checked_cost(input, v.get(..input.num_cols)?, proposal)?;
    Some(v)
}

// Cut between dispatch periods when possible. A uniform split through
// a nodal balance or a reserve pool can leave the next section with a
// large collection of almost-fixed equalities. Count each row crossing
// each cut once, ignoring the already fixed commitment columns.
fn dispatch_boundaries(p: &LpProblem, rows: &CsrMatrix, width: usize) -> Vec<(usize, usize)> {
    let mut live = vec![0_i64; p.num_cols + 1];
    for i in 0..p.num_rows {
        let mut lo = p.num_cols;
        let mut hi = 0;
        for &j in rows.row_slice(i).0 {
            if !int(p, j) && p.col_lower[j] < p.col_upper[j] {
                lo = lo.min(j);
                hi = hi.max(j);
            }
        }
        if lo < hi {
            live[lo + 1] += 1;
            live[hi + 1] -= 1;
        }
    }
    for j in 1..live.len() {
        live[j] += live[j - 1];
    }
    let radius = width / 8;
    let cut = |target: usize, first: usize| {
        if target >= p.num_cols {
            return p.num_cols;
        }
        (first.max(target.saturating_sub(radius))..=(target + radius).min(p.num_cols))
            .min_by_key(|&j| (live[j], j.abs_diff(target)))
            .unwrap_or(p.num_cols)
    };
    let mut bounds = Vec::new();
    let mut start = 0;
    while start < p.num_cols {
        let stop = cut(start + width, start + 1);
        let end = cut(stop + width.div_ceil(8), stop + 1);
        bounds.push((stop, end));
        if end == p.num_cols {
            break;
        }
        start = stop;
    }
    bounds
}

// Construct a primal proposal on large period-major schedules. Every
// overlapping section sees all the original rows ending in that section,
// including ramps across its left edge. Only the prefix is committed.
// Column order affects proposal quality only. Long-range rows and all
// discrete choices are checked again on the unmodified model at the end.
// No section objective or dual is usable as an unrestricted bound.
fn windowed_dispatch(
    p: &LpProblem,
    rows: &CsrMatrix,
    proposal: &[f64],
    width: usize,
    deadline: Instant,
) -> Option<Vec<f64>> {
    if width == 0 || proposal.len() != p.num_cols {
        return None;
    }
    let trace = std::env::var("XEPA_UC_TIMING").as_deref() == Ok("1");
    let bounds = dispatch_boundaries(p, rows, width);
    let mut y = proposal.to_vec();
    let mut mapping = vec![usize::MAX; p.num_rows];
    let mut start = 0;
    for (stop, end) in bounds {
        if Instant::now() >= deadline || xepa_core::execution::cancelled() {
            return None;
        }
        let range = start..end;
        let mut lower = Vec::new();
        let mut upper = Vec::new();
        mapping.fill(usize::MAX);
        for (i, slot) in mapping.iter_mut().enumerate() {
            let (js, vs) = rows.row_slice(i);
            let mut shift = 0.;
            let mut intersects = false;
            let mut complete = true;
            for (&j, &v) in js.iter().zip(vs) {
                if range.contains(&j) {
                    // Rows with only fixed decisions left can no longer
                    // affect this LP. Check them on the complete vector.
                    intersects |= !int(p, j) && p.col_lower[j] < p.col_upper[j];
                } else if j < start || int(p, j) {
                    shift += v * y[j];
                } else if p.col_lower[j] == p.col_upper[j] {
                    shift += v * p.col_lower[j];
                } else {
                    complete = false;
                    break;
                }
            }
            if complete && intersects {
                *slot = lower.len();
                lower.push(p.row_lower[i] - shift);
                upper.push(p.row_upper[i] - shift);
            }
        }
        let n = range.len();
        let mut a = xepa_core::CscMatrix::empty(lower.len(), n);
        let reserve = p.a_matrix.col_ptrs[end] - p.a_matrix.col_ptrs[start];
        a.row_indices.reserve_exact(reserve);
        a.values.reserve_exact(reserve);
        let mut lo = p.col_lower[range.clone()].to_vec();
        let mut hi = p.col_upper[range.clone()].to_vec();
        for (k, j) in range.clone().enumerate() {
            if int(p, j) {
                lo[k] = proposal[j];
                hi[k] = proposal[j];
            }
            let (is, vs) = p.a_matrix.col_slice(j);
            for (&i, &v) in is.iter().zip(vs) {
                if mapping[i] != usize::MAX {
                    a.row_indices.push(mapping[i]);
                    a.values.push(v);
                }
            }
            a.col_ptrs[k + 1] = a.values.len();
        }
        let section = LpProblem {
            name: "fixed commitment lookahead".into(),
            num_cols: n,
            num_rows: lower.len(),
            a_matrix: a,
            row_lower: lower,
            row_upper: upper,
            col_lower: lo,
            col_upper: hi,
            cost: p.cost[range].to_vec(),
            sense: p.sense,
            offset: 0.,
            col_names: Vec::new(),
            row_names: Vec::new(),
            integrality: vec![Integrality::Continuous; n],
        };
        if trace {
            eprintln!(
                "Xepa UC dispatch window {start}..{end} prefix_end={stop} of {} rows={} remaining={:.2}s",
                p.num_cols,
                section.num_rows,
                deadline
                    .saturating_duration_since(Instant::now())
                    .as_secs_f64()
            );
        }
        let x = priced_dispatch_reusing(section, deadline, None, false, None, None, true)?;
        let advance = if end == p.num_cols { end } else { stop };
        for j in start..advance {
            if !int(p, j) {
                y[j] = x[j - start];
            }
        }
        start = advance;
    }
    drop(mapping);
    if !xepa_mip::heuristics::valid_incumbent(p, &y) {
        y = xepa_mip::heuristics::project_with_rows(p, rows, &y, deadline)?;
    }
    checked_cost(p, &y, proposal)?;
    xepa_mip::heuristics::valid_incumbent(p, &y).then_some(y)
}

fn dispatch(fixed: LpProblem, deadline: Instant) -> Option<Vec<f64>> {
    priced_dispatch(fixed, deadline, None, false, None)
}

// A stalled barrier can leave small residuals in the original units even
// when its normalized residual is tiny. The proposed repair has no dual
// significance. Only the original dispatch can establish feasibility.
fn repair_dispatch(
    fixed: &LpProblem,
    mut x: Vec<f64>,
    status: IPMStatus,
    deadline: Instant,
    reserved: Duration,
) -> Option<Vec<f64>> {
    // Only a deliberately shorter barrier budget leaves time for
    // postsolve on a timeout. The outer deadline never moves.
    let stalled = matches!(status, IPMStatus::NumericalError | IPMStatus::MaxIterations)
        || (status == IPMStatus::TimeLimit && !reserved.is_zero() && Instant::now() < deadline);
    // Keep one row view for both repairs. Rebuilding tens of millions
    // of sparse entries can exhaust the remaining postsolve window.
    let rows = (stalled && Instant::now() < deadline).then(|| fixed.a_matrix.to_csr());
    if let Some(a) = &rows {
        tighten_epigraphs(fixed, a, &mut x, deadline);
    }
    if is_integer_feasible(fixed, &x) {
        return Some(x);
    }
    let repaired = xepa_mip::heuristics::project_with_rows(
        fixed,
        &rows?,
        &x,
        deadline.min(Instant::now() + Duration::from_secs(8)),
    )?;
    is_integer_feasible(fixed, &repaired).then_some(repaired)
}

// A successful numerical factorization can still lead to a point that
// fails the original dispatch checks. Try the portable path once, on the
// same fixed schedule and deadline. Only verified primal points survive.
fn checked_dispatch<T>(
    deadline: Instant,
    retry: bool,
    mut attempt: impl FnMut(BarrierGoal) -> Option<T>,
) -> Option<T> {
    let begin = Instant::now();
    if begin >= deadline || xepa_core::execution::cancelled() {
        return None;
    }
    attempt(BarrierGoal::Dispatch).or_else(|| {
        let left = deadline.saturating_duration_since(Instant::now());
        if !retry
            || left < begin.elapsed().max(Duration::from_secs(60))
            || xepa_core::execution::cancelled()
        {
            return None;
        }
        attempt(BarrierGoal::PortableDispatch)
    })
}

// Only the unrestricted, repriced model supplies a lower bound. A feasible
// iterate of a fixed dispatch may satisfy it long before the Newton solve
// reaches full dual precision. Never export dual estimates from that exit.
struct DispatchTarget<'a> {
    original: &'a LpProblem,
    rows: &'a CsrMatrix,
    lower: f64,
    gap: f64,
}

impl DispatchTarget<'_> {
    fn accept(&self, mut x: Vec<f64>, deadline: Instant) -> Option<Vec<f64>> {
        let p = self.original;
        x.truncate(p.num_cols);
        if x.len() != p.num_cols || Instant::now() >= deadline || xepa_core::execution::cancelled()
        {
            return None;
        }
        for (j, v) in x.iter_mut().enumerate() {
            *v = v.clamp(p.col_lower[j], p.col_upper[j]);
        }
        let near = |x: &[f64]| {
            let cost = compute_objective(p, x);
            cost.is_finite() && self.lower <= cost && cost - self.lower <= self.gap * cost.abs()
        };
        if !near(&x) {
            return None;
        }
        if xepa_mip::heuristics::valid_incumbent(p, &x) {
            return Some(x);
        }
        let end = deadline.min(Instant::now() + Duration::from_millis(400));
        let y = xepa_mip::local_repair::repair(p, self.rows, &x, end)?;
        (near(&y) && xepa_mip::heuristics::valid_incumbent(p, &y)).then_some(y)
    }
}

fn priced_dispatch(
    fixed: LpProblem,
    deadline: Instant,
    prices: Option<&mut Vec<f64>>,
    trial: bool,
    target: Option<DispatchTarget<'_>>,
) -> Option<Vec<f64>> {
    priced_dispatch_reusing(fixed, deadline, prices, trial, target, None, false)
}

fn priced_dispatch_reusing(
    mut fixed: LpProblem,
    deadline: Instant,
    prices: Option<&mut Vec<f64>>,
    trial: bool,
    target: Option<DispatchTarget<'_>>,
    cache: Option<&mut Option<LpSession>>,
    window: bool,
) -> Option<Vec<f64>> {
    let pooled = use_grid_guide(&fixed);
    fixed.integrality.fill(Integrality::Continuous);
    // Substitution across a large grid can multiply fill before the
    // dispatch even starts. Keep the network sparse for barrier.
    let large = fixed.num_cols > 100_000;
    let mut ps = Presolver {
        enable_doubletons: !large,
        max_passes: if large {
            4
        } else {
            Presolver::default().max_passes
        },
        enable_bound_tightening: false,
        ..Default::default()
    }
    .presolve_until(&fixed, Some(deadline))?;
    if ps.infeasible || ps.unbounded {
        if window && std::env::var("XEPA_UC_TIMING").as_deref() == Ok("1") {
            eprintln!(
                "Xepa UC fixed window rejected in presolve infeasible={} unbounded={}",
                ps.infeasible, ps.unbounded
            );
        }
        return None;
    }
    if large && ps.reduced.num_rows > 0 && ps.reduced.num_cols > 0 {
        let mut sf = to_standard_form(&ps.reduced).into_matrix::<xepa_ipm::CscMatrix>();
        if trial || (pooled && ps.reduced.num_rows > 100_000) {
            release_barrier_matrix(&mut ps);
        }
        let cost_scale = normalize_barrier_costs(&mut sf.c);
        let iterations = if pooled {
            // Congested dispatch can still be converging after 100 steps.
            // The solver checks its wall budget independently at each step.
            if fixed.num_cols > LARGE_GRID_COLS {
                192
            } else {
                105
            }
        } else if trial {
            85
        } else if fixed.num_rows > 300_000 {
            75
        } else {
            65
        };
        let retry = !trial
            && pooled
            && IPMSolver::native_pricing_enabled(
                deadline
                    .saturating_duration_since(Instant::now())
                    .as_secs_f64(),
            );
        if let Some((x, mut ipm)) = checked_dispatch(deadline, retry, |goal| {
            let mut early = None;
            let mut next = 1;
            let mut inspect = |it: xepa_ipm::barrier::PrimalVisit<'_>| {
                // A lookahead section supplies a primal seed only. Stop
                // before dual convergence if a lifted point satisfies
                // every unscaled bound and row of that section.
                if window {
                    if it.iteration < next || it.relative_residual > 1e-7 {
                        return false;
                    }
                    next = it.iteration + 10;
                    let mut x = ps.postsolve(&sf.recover_original_solution(&it.primal()));
                    for (j, v) in x.iter_mut().enumerate() {
                        *v = v.clamp(fixed.col_lower[j], fixed.col_upper[j]);
                    }
                    if xepa_mip::heuristics::valid_incumbent(&fixed, &x) {
                        early = Some(x);
                    } else {
                        let rows = fixed.a_matrix.to_csr();
                        let end = deadline.min(Instant::now() + Duration::from_secs(1));
                        early = xepa_mip::heuristics::project_with_rows(&fixed, &rows, &x, end)
                            .filter(|v| xepa_mip::heuristics::valid_incumbent(&fixed, v));
                    }
                    if std::env::var("XEPA_UC_TIMING").as_deref() == Ok("1") {
                        eprintln!(
                            "Xepa UC window check iteration={} residual={:.3e} feasible={}",
                            it.iteration,
                            it.relative_residual,
                            early.is_some()
                        );
                    }
                    return early.is_some();
                }
                let Some(target) = &target else { return false };
                if it.iteration < next
                    || it.relative_residual > 1e-7
                    || (it.objective - it.dual_estimate).abs() > 1e-5 * it.objective.abs().max(1.)
                {
                    return false;
                }
                next = it.iteration + 8;
                let x = ps.postsolve(&sf.recover_original_solution(&it.primal()));
                early = target.accept(x, deadline);
                early.is_some()
            };
            let left = deadline.saturating_duration_since(Instant::now());
            let reserve = recovery_window(&fixed, left);
            let ipm = barrier(
                &sf,
                deadline - reserve,
                iterations,
                pooled,
                1e-10,
                goal,
                if window || target.is_some() {
                    Some(&mut inspect)
                } else {
                    None
                },
            );
            if let Some(x) = early {
                return Some((x, None));
            }
            let ipm = ipm?;
            let x = repair_dispatch(
                &fixed,
                ps.postsolve(&sf.recover_original_solution(&ipm.x)),
                ipm.status,
                deadline,
                reserve,
            )?;
            Some((x, Some(ipm)))
        }) {
            if let (Some(dst), Some(ipm)) = (prices, ipm.as_mut()) {
                if cost_scale != 1.0 {
                    for price in &mut ipm.y {
                        *price *= cost_scale;
                    }
                }
                if let Some(y) = ps.standard_price_hint(fixed.num_rows, &ipm.y) {
                    *dst = y;
                }
            }
            return Some(x);
        }
    }
    if trial || (pooled && ps.reduced.num_rows > 100_000) {
        // Leave remaining time for the unrestricted MIP rather than
        // refactoring a second large relaxation with the schedule fixed.
        return None;
    }
    let mut config = SimplexConfig::default();
    let result = if let Some(cache) = cache.filter(|_| !large) {
        // Compare the actual reduced matrix. A new elimination order
        // or different coefficients require a fresh factorization.
        let mut session = cache
            .take()
            .and_then(|mut lp| lp.reconcile(&ps.reduced).then_some(lp))
            .unwrap_or_else(|| LpSession::new(ps.reduced.clone()));
        config.time_limit = deadline
            .checked_duration_since(Instant::now())?
            .as_secs_f64();
        let result = session.solve(config);
        if result.status == SimplexStatus::Optimal && session.has_basis() {
            *cache = Some(session);
        }
        result
    } else {
        config.time_limit = deadline
            .checked_duration_since(Instant::now())?
            .as_secs_f64();
        DualSimplexSolver::new(config).solve_lp(&ps.reduced)
    };
    if result.status != SimplexStatus::Optimal {
        return None;
    }
    Some(ps.postsolve(&result.x))
}

// Ramping inequalities between two groups of divisible demand bids.
// These are often slack but can join multiple time periods in the KKT
// factorization. Omission is only a heuristic. Validate on the full model.
fn demand_ramps(p: &LpProblem, a: &CsrMatrix) -> Vec<usize> {
    let mut ramps = Vec::new();
    for i in 0..p.num_rows {
        if !(p.row_lower[i] < 0. && p.row_upper[i] > 0.) {
            continue;
        }
        let (js, vs) = a.row_slice(i);
        let n = js.len() / 2;
        if n < 2 || n > 16 || js.len() != 2 * n || vs[0].abs() != 1. {
            continue;
        }
        if vs[..n].iter().any(|&v| v != vs[0]) || vs[n..].iter().any(|&v| v != -vs[0]) {
            continue;
        }
        if js.iter().all(|&j| {
            !int(p, j) && p.cost[j] < 0. && p.col_lower[j] >= 0. && p.col_upper[j].is_finite()
        }) {
            ramps.push(i);
        }
    }
    ramps
}

fn dispatch_with_ramps(
    mut fixed: LpProblem,
    original: &LpProblem,
    ramps: &[usize],
    deadline: Instant,
) -> Option<Vec<f64>> {
    if !ramps.is_empty() {
        if let Some(v) = dispatch(fixed.clone(), deadline)
            && v.len() >= original.num_cols
            && is_integer_feasible(original, &v[..original.num_cols])
        {
            return Some(v);
        }
        // A violated limit or a failed relaxation requires a full dispatch.
        for &i in ramps {
            fixed.row_lower[i] = original.row_lower[i];
            fixed.row_upper[i] = original.row_upper[i];
        }
    }
    dispatch(fixed, deadline)
}

// Estimate a sparse model with its bounds, costs and working indices.
// Use wide arithmetic even for a request that cannot fit in memory.
fn model_bytes(rows: usize, cols: usize, nnz: usize) -> u128 {
    let word = std::mem::size_of::<usize>() as u128;
    (word + 8) * nnz as u128 + (word + 16) * rows as u128 + (word + 24) * cols as u128
}

fn footprint(p: &LpProblem) -> u128 {
    model_bytes(p.num_rows, p.num_cols, p.a_matrix.nnz())
}

// Reserve time for a fixed dispatch and root search. On very large
// matrices budget one second per 8 MiB of sparse input as a heuristic
// for presolve, barrier iterations and original-row recovery. Keep at
// least 35% for the guide even when the requested limit is short.
fn dispatch_budget(p: &LpProblem, remaining: Duration) -> Duration {
    let minimum = remaining.mul_f64(0.30);
    if p.num_cols <= LARGE_GRID_COLS {
        return minimum;
    }
    let seconds = footprint(p) as f64 / (8. * 1024. * 1024.);
    Duration::from_secs_f64(seconds).clamp(minimum, remaining.mul_f64(0.65))
}

// Keep a small postsolve window for lifting columns, recomputing
// epigraphs and checking the original matrix. Below this window a new
// unrestricted root is unlikely to finish even its setup on a large LP.
pub fn recovery_window(p: &LpProblem, budget: Duration) -> Duration {
    if p.num_cols <= LARGE_GRID_COLS {
        return Duration::ZERO;
    }
    // Lifting and checking a multi-million-column dispatch scans the
    // full matrix several times. Scale the allowance with its footprint.
    let lift = Duration::from_secs_f64(
        (footprint(p) as f64 / (64. * 1024. * 1024.)).clamp(5., budget.as_secs_f64().max(5.)),
    );
    (budget / 10).min(lift)
}

// Workspace for model copies, excluding the separate IPM factorization
// budget. XEPA_UC_WORKSPACE_MIB sets the estimate for the host. The
// supervisor still enforces process RSS independently.
fn workspace_bytes() -> u128 {
    std::env::var("XEPA_UC_WORKSPACE_MIB")
        .ok()
        .and_then(|s| s.parse::<u64>().ok())
        .map(|mib| (mib as u128) << 20)
        .unwrap_or(IPMSettings::default().memory_limit_bytes as u128)
}

// Keep the input, its CSR and a working copy for reserve compression.
// Charge the relaxed, reduced and standard forms (both orientations)
// against the actual factored model, not the uncompressed nonzero count.
fn workspace_required(raw: u128, factored: u128) -> u128 {
    3 * raw + 6 * factored
}

// Standard form adds slacks for row sides and upper bounds. Estimate
// the expanded system before allocating it. Allow for the model and its
// transpose, augmented KKT, ordering, symbolic storage and numeric work.
// This is a routing estimate only. The process memory limit still applies.
fn guide_peak_bytes(raw: u128, p: &LpProblem) -> u128 {
    let sides = p.num_rows.saturating_add(p.num_cols);
    let standard = model_bytes(
        sides,
        p.num_cols.saturating_add(sides),
        p.a_matrix.nnz().saturating_add(sides),
    );
    3 * raw + 12 * standard
}

pub fn eligibility_error(p: &LpProblem) -> Option<&'static str> {
    if p.sense != ObjSense::Minimize {
        return Some("objective sense");
    }
    if workspace_required(footprint(p), 0) > workspace_bytes() {
        return Some("insufficient sparse workspace before compression");
    }
    let binaries = p.num_integers();
    if !(100..p.num_cols).contains(&binaries) {
        return Some("integer variable count");
    }
    let equalities = p
        .row_lower
        .iter()
        .zip(&p.row_upper)
        .filter(|(l, u)| l == u)
        .count();
    (equalities * 10 < binaries * 3).then_some("too few equalities")
}

fn eligible(p: &LpProblem) -> bool {
    eligibility_error(p).is_none()
}

/// Check the transition equations before enabling structural search on auto.
pub fn is_commitment_model(p: &LpProblem) -> bool {
    eligible(p) && Schedule::recognize(p, &p.a_matrix.to_csr()).is_some()
}

/// Return a checked incumbent and the barrier iteration count. A missing
/// candidate says nothing about feasibility of the unrestricted problem.
pub fn commitment_start(p: &LpProblem, budget: Duration) -> Option<(Vec<f64>, usize)> {
    if !eligible(p) || budget.is_zero() {
        return None;
    }
    let deadline = Instant::now().checked_add(budget)?;
    seed(p, &p.a_matrix.to_csr(), deadline, f64::INFINITY).map(|(x, n, _)| (x, n))
}

pub fn seed(
    p: &LpProblem,
    a: &CsrMatrix,
    deadline: Instant,
    target: f64,
) -> Option<(Vec<f64>, usize, Option<f64>)> {
    seed_with_memory_and_hints(p, a, None, deadline, target, None)
}

pub fn seed_with_memory(
    p: &LpProblem,
    a: &CsrMatrix,
    deadline: Instant,
    target: f64,
    memory: Option<&mut CommitmentMemory>,
) -> Option<(Vec<f64>, usize, Option<f64>)> {
    seed_with_memory_and_hints(p, a, None, deadline, target, memory)
}

pub fn seed_with_memory_and_hints(
    p: &LpProblem,
    a: &CsrMatrix,
    hints: Option<&StructureHints>,
    deadline: Instant,
    target: f64,
    mut memory: Option<&mut CommitmentMemory>,
) -> Option<(Vec<f64>, usize, Option<f64>)> {
    let begin = Instant::now();
    let remaining = deadline.checked_duration_since(begin)?;
    if !eligible(p) || remaining < Duration::from_secs(2) {
        return None;
    }

    let Some(schedule) = Schedule::recognize_with_hints(p, a, hints) else {
        tracing::debug!("Skipping commitment guide: unrecognized transition equations");
        return None;
    };
    if let Some(cache) = memory.as_deref_mut()
        && let Some(proposal) = cache.retry(p, a, begin + remaining / 3, target)
    {
        return Some(proposal);
    }
    let remaining = deadline.checked_duration_since(Instant::now())?;
    let barrier_end = deadline - dispatch_budget(p, remaining);
    // The short path trades some bound strength for less fill. At a tight
    // gap on a moderately sized grid, keep nodal balances and reserve rows.
    // On large nonnegative-cost grids, fractional starts can spread
    // over many periods. Aggregate their minimum-time implications.
    // Retain the input matrix for checking the final dispatch.
    let input = p;
    let original_rows = a;
    let nonnegative = p.num_cols > LARGE_GRID_COLS && p.cost.iter().all(|&c| c >= 0.);
    let extended = p.num_cols > 1_000_000
        && workspace_required(footprint(p), footprint(p)) <= workspace_bytes();
    // With a tight target, strengthen the same minimum-time windows
    // used by the run projection, including on mixed-cost schedules.
    let project = extended && !nonnegative && target <= 1e-3;
    // The pooled path already constructs patterns for tight targets.
    // Give the unpooled path time to price the event windows only when
    // seeking a tight gap and there is a substantial dispatch budget.
    let temporal = target <= 1e-3
        && p.num_cols > 100_000
        && !use_grid_guide(p)
        && remaining >= Duration::from_secs(30);
    let stronger = if nonnegative || project || temporal {
        windows::windows(p, a, &schedule)
    } else {
        None
    };
    let rows = stronger.as_ref().map(|v| v.a_matrix.to_csr());
    let p = stronger.as_ref().unwrap_or(p);
    let a = rows.as_ref().unwrap_or(a);
    let use_grid = use_grid_guide(p);
    let medium = use_grid && p.num_cols <= LARGE_GRID_COLS;
    let tight = (medium && target <= 1e-4) || (temporal && stronger.is_some());
    let pats = if tight && medium {
        Patterns::build(p, a, &schedule, barrier_end)
    } else {
        None
    };
    let mut compressed = if use_grid {
        grid::reserve_model(p, a)
    } else {
        None
    };
    let reduced = compressed.as_ref().unwrap_or(p);
    let required = workspace_required(footprint(p), footprint(reduced));
    let budget = workspace_bytes();
    let sparse = reduced.a_matrix.nnz() <= reduced.num_rows.saturating_mul(24);
    tracing::debug!(
        required,
        budget,
        sparse,
        nnz = p.a_matrix.nnz(),
        factored_nnz = reduced.a_matrix.nnz(),
        admitted = sparse && required <= budget,
        "Commitment guide after reserve compression"
    );
    if required > budget || !sparse {
        return None;
    }
    let peak = guide_peak_bytes(footprint(p), reduced);
    let direct = !medium && compressed.is_some() && peak > budget;
    if std::env::var("XEPA_UC_TIMING").as_deref() == Ok("1") {
        eprintln!(
            "Xepa UC workspace model={} compressed={} guide_peak={} budget={budget} fixed_first={direct}",
            footprint(p),
            footprint(reduced),
            peak
        );
    }
    let ramps = if medium && compressed.is_some() {
        demand_ramps(p, a)
    } else {
        Vec::new()
    };
    if let Some(model) = compressed.as_mut() {
        for &i in &ramps {
            model.row_lower[i] = f64::NEG_INFINITY;
            model.row_upper[i] = f64::INFINITY;
        }
    }
    // Avoid splitting free positive-cost epigraphs into two unbounded
    // columns. Keep the original problem for certification and validation.
    // On the largest matrices leave the existing memory/time budget
    // for dispatch, which can consume most of the deadline.
    if (extended || stronger.is_some())
        && let Some(model) = compressed.as_mut()
    {
        let (lo, _) = xepa_mip::relaxation::implied_box(p);
        for (j, &lower) in lo.iter().enumerate() {
            if !p.col_lower[j].is_finite() && p.cost[j] > 0. && lower.is_finite() {
                model.col_lower[j] = lower;
            }
        }
    }
    let mut network_prices = Vec::new();
    let (mut x, iterations, bound) = if direct {
        // An initially online fleet can provide a discrete point without
        // factoring the unrestricted guide. Reconstruct every transition
        // and check the original dispatch below. This produces no bound.
        let start: Vec<_> = (0..p.num_cols)
            .map(|j| 0.0_f64.max(p.col_lower[j]).min(p.col_upper[j]))
            .collect();
        let initial = schedule.extend_online_runs(p, a, &start)?;
        (initial, 0, None)
    } else if let Some(model) = &compressed {
        guide(
            p,
            model,
            None,
            barrier_end,
            tight,
            pats.as_ref(),
            &mut network_prices,
        )?
    } else {
        guide(
            p,
            p,
            Some(a),
            barrier_end,
            tight,
            pats.as_ref(),
            &mut network_prices,
        )?
    };
    // A complete dynamic program can strengthen the price support even
    // when enumerating all schedules would exceed the pattern budget.
    let bound = if std::env::var("XEPA_UC_PATHS").as_deref() == Ok("1")
        && let Some(path_bound) = paths::bound(p, a, &schedule, &network_prices, barrier_end)
    {
        Some(bound.map_or(path_bound, |v| v.max(path_bound)))
    } else {
        bound
    };
    x.truncate(p.num_cols);
    let retry_online = nonnegative && extended && compressed.is_some() && target.is_finite();
    if !direct && p.num_cols > 1_000_000 && compressed.is_some() {
        // Refining fractional ties can improve a tight gap but leave
        // a more expensive dispatch. Prefer the quick reserve split
        // when finding a usable schedule is the main objective.
        schedule.balance_reserves(p, a, &mut x, project);
        if project {
            schedule.project_runs(p, a, &mut x, false);
        }
    }
    let root = pats.as_ref().map(|_| x.clone());
    if let Some(b) = &pats {
        b.project(&mut x);
    }
    // Only the unpooled guide with a barrier dispatch needs this check.
    let proposal = (!use_grid && p.num_cols > 100_000).then(|| x.clone());
    if schedule.repair(p, a, &mut x, stronger.is_some()).is_none() {
        if std::env::var("XEPA_UC_TIMING").as_deref() == Ok("1") {
            eprintln!("Xepa UC schedule repair failed");
        }
        return None;
    }
    if let Some(proposal) = proposal.as_deref() {
        schedule.reconsider_runs(p, a, proposal, &mut x);
    }
    let child_model = if pats.is_some() {
        compressed.clone()
    } else {
        None
    };
    let trace = std::env::var("XEPA_UC_TIMING").as_deref() == Ok("1");
    if use_grid
        && Instant::now() >= barrier_end
        && Instant::now() < deadline
        && let Some(hints) = hints
    {
        let retained = schedule.preserve_controls(p, a, hints, &mut x);
        if trace {
            eprintln!("Xepa UC retained auxiliary states={retained}");
        }
    }
    let guide_time = begin.elapsed();
    if trace {
        eprintln!("Xepa UC guide_and_repair={:.3}s", guide_time.as_secs_f64());
    }
    if Instant::now() >= deadline || xepa_core::execution::cancelled() {
        return None;
    }
    if direct {
        // Leave room for the original model and numerical factors. Limit
        // each section to one third of the estimated guide workspace
        // before adding lookahead. Keep the global deadline throughout.
        let parts = (3 * peak)
            .div_ceil(budget.max(1))
            .min(input.num_cols as u128) as usize;
        let width = input.num_cols.div_ceil(parts);
        drop(compressed);
        drop(rows);
        drop(stronger);
        let y = windowed_dispatch(input, original_rows, &x, width, deadline)?;
        return Some((y, 0, None));
    }
    // Dispatch prices expose congestion missed by a pooled guide even
    // when generators have mixed-sign bids. Only the unrestricted guide
    // can certify a new lower bound. Keep the first schedule on timeout.
    let feedback = (nonnegative || extended)
        && target.is_finite()
        && bound.is_some()
        && compressed.is_some()
        && deadline.saturating_duration_since(Instant::now()) > guide_time;
    let mut dispatch_prices = Vec::new();
    let guide_input = p;
    let mut fixed = compressed.unwrap_or_else(|| p.clone());
    fix_commitment(p, &mut fixed, &x);
    let strengthened = stronger.is_some();
    let dispatch_begin = Instant::now();
    // Reserve at least half the remaining budget for restoring the full
    // dispatch. A failed restriction says nothing about feasibility.
    let left = deadline.saturating_duration_since(dispatch_begin);
    let trial = if (100_001..=LARGE_GRID_COLS).contains(&p.num_cols) && left / 2 > guide_time {
        restricted_trial(input, &fixed, &x, dispatch_begin + left / 2)
    } else {
        None
    };
    let dispatched = if let Some(candidate) = trial {
        Some(candidate)
    } else if feedback && ramps.is_empty() {
        priced_dispatch_reusing(
            fixed,
            deadline,
            Some(&mut dispatch_prices),
            false,
            None,
            memory.as_deref_mut().map(|c| &mut c.reduced),
            false,
        )
    } else {
        dispatch_with_ramps(fixed, p, &ramps, deadline)
    };
    let mut y = dispatched.or_else(|| {
        // A failed guide-output retry can still have ample time left
        // when presolve detects a contradiction before barrier starts.
        if !use_grid
            || p.num_cols <= LARGE_GRID_COLS
            || Instant::now() >= deadline
            || xepa_core::execution::cancelled()
        {
            return None;
        }
        dispatch_prices.clear();
        let mut next = x.clone();
        if schedule.cover_output(p, a, &mut next, true)
            && schedule.repair_events(p, a, &mut next, true).is_some()
        {
            if trace {
                eprintln!("Xepa UC retrying dispatch with guide output");
            }
            let mut retry = grid::reserve_model(p, a).unwrap_or_else(|| p.clone());
            fix_commitment(p, &mut retry, &next);
            if let Some(y) = dispatch_with_ramps(retry, p, &ramps, deadline) {
                x = next;
                return Some(y);
            }
        }
        if Instant::now() >= deadline || xepa_core::execution::cancelled() {
            return None;
        }
        // Restart from the last discrete-feasible point. A partially
        // repaired guide is not a sound basis for the next attempt.
        let online = schedule.extend_online_runs(p, a, &x)?;
        if online == next || Instant::now() >= deadline {
            return None;
        }
        // Protect half the remaining time for the full restoration.
        // Keep the cheaper alternative only after lifting and checking
        // against the original, uncompressed model.
        if let Some(limit) = schedule.holding_tier(p)
            && let Some(tier) = schedule.extend_affordable_runs(p, a, &x, limit)
            && tier != online
            && tier != next
            && Instant::now() < deadline
            && !xepa_core::execution::cancelled()
        {
            let now = Instant::now();
            let cutoff = now + deadline.saturating_duration_since(now) / 2;
            if trace {
                eprintln!("Xepa UC selective online restoration holding_limit={limit}");
            }
            let mut retry = grid::reserve_model(p, a).unwrap_or_else(|| p.clone());
            fix_commitment(p, &mut retry, &tier);
            if let Some(mut candidate) = dispatch_with_ramps(retry, p, &ramps, cutoff) {
                if let Some(value) =
                    checked_retry(input, original_rows, &mut candidate, &tier, cutoff)
                {
                    if trace {
                        eprintln!("Xepa UC accepted selective restoration cost={value}");
                    }
                    x = tier;
                    return Some(candidate);
                }
            }
        }
        if Instant::now() >= deadline || xepa_core::execution::cancelled() {
            return None;
        }
        if trace {
            eprintln!("Xepa UC restoring online runs after rejected dispatch");
        }
        let mut retry = grid::reserve_model(p, a).unwrap_or_else(|| p.clone());
        fix_commitment(p, &mut retry, &online);
        let y = dispatch_with_ramps(retry, p, &ramps, deadline)?;
        x = online;
        Some(y)
    })?;
    let p = input;
    y.truncate(p.num_cols);
    let cost = checked_cost(p, &y, &x)?;
    let dispatch_time = dispatch_begin.elapsed();
    if trace {
        eprintln!("Xepa UC fixed_dispatch={:.3}s", dispatch_time.as_secs_f64());
    }
    // Try a bounded proof only when the root is already within twice
    // the requested gap. Keep the original bound on every interruption.
    let mut bound = bound;
    let mut iterations = iterations;
    if let (Some(root), Some(blocks), Some(model), Some(lower)) = (root, pats, child_model, bound)
        && cost - lower > target * cost.abs()
        && cost - lower <= 2. * target * cost.abs()
        && Instant::now() < deadline
    {
        let matrix = model.a_matrix.to_csr();
        let goal = cost - target * cost.abs();
        if let Some(value) = blocks.refine(&schedule, root, &y, goal, |child| {
            if Instant::now() >= deadline {
                return None;
            }
            let trial = guide(
                p,
                &model,
                Some(&matrix),
                deadline,
                true,
                Some(child),
                &mut network_prices,
            )?;
            iterations += trial.1;
            Some(trial)
        }) && value <= cost
        {
            bound = Some(value.max(lower));
        }
    }
    // A fixed redispatch is often much cheaper than another full guide.
    // Test online capacity before price feedback on nonnegative grids.
    // Reserve time for feedback and never use a restricted solve as a bound.
    let mut cost = cost;
    if retry_online
        && bound.is_some_and(|lower| cost - lower > target * cost.abs())
        && deadline.saturating_duration_since(Instant::now()) / 3 > dispatch_time
        && !xepa_core::execution::cancelled()
        && let Some(next) = schedule.restore_scarce_runs(guide_input, a, &y, &x)
        && let Some(mut model) = grid::reserve_model(guide_input, a)
    {
        fix_commitment(guide_input, &mut model, &next);
        let now = Instant::now();
        let cutoff = now + deadline.saturating_duration_since(now) / 3;
        if trace {
            let changed = schedule
                .states
                .iter()
                .enumerate()
                .filter(|&(j, &state)| state && next[j] != x[j])
                .count();
            eprintln!("Xepa UC shortage dispatch changed_states={changed}");
        }
        if let Some(mut candidate) = dispatch(model, cutoff) {
            let proposed = checked_retry(input, original_rows, &mut candidate, &next, cutoff);
            if trace {
                eprintln!("Xepa UC shortage dispatch current={cost} candidate={proposed:?}");
            }
            if let Some(value) = proposed
                && value < cost
            {
                x = next;
                y = candidate;
                cost = value;
                bound = bound.filter(|&b| b <= value);
            }
        }
    }
    if retry_online
        && bound.is_some_and(|lower| cost - lower > target * cost.abs())
        && deadline.saturating_duration_since(Instant::now()) / 2 > dispatch_time
        && !xepa_core::execution::cancelled()
        && let Some(next) = schedule.extend_online_runs(guide_input, a, &x)
        && let Some(mut model) = grid::reserve_model(guide_input, a)
    {
        fix_commitment(guide_input, &mut model, &next);
        let now = Instant::now();
        // A larger active fleet can make postsolve repair more costly
        // than the first dispatch. Preserve half the available time for
        // price feedback, including at least one guide when possible.
        let remaining = deadline.saturating_duration_since(now);
        let allowance =
            (remaining / 2).min(remaining.saturating_sub(guide_time).max(dispatch_time * 2));
        let cutoff = now + allowance;
        if trace {
            eprintln!(
                "Xepa UC pooled reserve retry budget={:.3}s",
                allowance.as_secs_f64()
            );
        }
        if let Some(mut candidate) = dispatch(model, cutoff) {
            let proposed = checked_retry(input, original_rows, &mut candidate, &next, cutoff);
            if trace {
                eprintln!("Xepa UC pooled reserve retry current={cost} candidate={proposed:?}");
            }
            if let Some(value) = proposed
                && value < cost
            {
                if trace {
                    eprintln!("Xepa UC pooled reserve retry cost={cost} improved={value}");
                }
                y = candidate;
                cost = value;
                bound = bound.filter(|&b| b <= value);
            }
        }
    }
    // With no incumbent at the target gap, spend one more pooled solve
    // on congestion. Prices from the fixed problem are only suggestions.
    // The guide reapplies them to the unrestricted commitment model and
    // recomputes the complete support bound, including all network rows.
    if let Some(lower) = bound
        && cost - lower > target * cost.abs()
        && !dispatch_prices.is_empty()
        && deadline.saturating_duration_since(Instant::now()) > guide_time
        && let Some(model) = grid::reserve_model(guide_input, a)
    {
        for v in &mut dispatch_prices {
            *v *= 0.5;
        }
        if let Some((mut proposal, count, trial)) = guide(
            guide_input,
            &model,
            None,
            deadline,
            false,
            None,
            &mut dispatch_prices,
        ) {
            iterations += count;
            if let Some(value) = trial
                && value.is_finite()
                && value > lower
                && value <= cost
            {
                bound = Some(value);
            }
            // A changed price can also change the commitment. Keep the first
            // dispatch unless a complete, checked second one is cheaper.
            proposal.truncate(p.num_cols);
            if let Some(value) = bound
                && cost - value > target * cost.abs()
                && deadline.saturating_duration_since(Instant::now()) > dispatch_time
                && schedule
                    .repair(guide_input, a, &mut proposal, strengthened)
                    .is_some()
                && (0..p.num_cols).any(|j| int(p, j) && x[j] != proposal[j])
            {
                let mut next = model;
                fix_commitment(p, &mut next, &proposal);
                if let Some(mut candidate) = dispatch(next, deadline) {
                    candidate.truncate(p.num_cols);
                    if let Some(improved) = checked_cost(p, &candidate, &proposal)
                        && improved < cost
                    {
                        y = candidate;
                        bound = bound.filter(|&b| b <= improved);
                    }
                }
            }
        }
    }
    // The unpooled path may lose reserve capacity when rounding a guide
    // with mixed-sign costs. Only retry a missed gap, and retain the
    // unrestricted bound. A restricted dispatch proves no global bound.
    if let (Some(guide), Some(lower)) = (proposal, bound)
        && target.is_finite()
        && cost - lower > target * cost.abs()
        && deadline.saturating_duration_since(Instant::now()) > dispatch_time
        && let Some(next) = schedule.reserve_alternative(guide_input, a, guide, &x, strengthened)
    {
        let mut restricted = guide_input.clone();
        fix_commitment(guide_input, &mut restricted, &next);
        let now = Instant::now();
        let cutoff = now + deadline.saturating_duration_since(now) / 2;
        if let Some(mut candidate) = restricted_trial(input, &restricted, &next, cutoff)
            .or_else(|| dispatch(restricted, deadline))
        {
            candidate.truncate(input.num_cols);
            if let Some(value) = checked_cost(input, &candidate, &next)
                && value < cost
                && xepa_mip::heuristics::valid_incumbent(input, &candidate)
            {
                y = candidate;
                bound = bound.filter(|&b| b <= value);
            }
        }
    }
    // Retry only after a missed gap on a mixed-cost schedule. Bound the
    // extra work by the measured dispatch time and the remaining seed
    // budget. The alternative is a primal candidate, never a dual bound.
    let best = compute_objective(input, &y);
    if !use_grid
        && input.num_cols > 100_000
        && best < 0.
        && target.is_finite()
        && bound.is_some_and(|lower| best - lower > target * best.abs())
        && deadline.saturating_duration_since(Instant::now()) > dispatch_time
        && !xepa_core::execution::cancelled()
    {
        let mut next = y.clone();
        let bridged = schedule.bridge_restarts(&mut next);
        if bridged
            && schedule
                .repair_events(input, original_rows, &mut next, false)
                .is_some()
            && schedule
                .events
                .iter()
                .any(|e| (next[e.state] - y[e.state]).abs() > 0.5)
        {
            let mut fixed = input.clone();
            fix_commitment(input, &mut fixed, &next);
            let cutoff = deadline.min(Instant::now() + dispatch_time * 2);
            if trace {
                eprintln!("Xepa UC repricing schedule without intermediate shutdowns");
            }
            let candidate = restricted_trial(input, &fixed, &next, cutoff)
                .or_else(|| dispatch(fixed, cutoff))
                .and_then(|v| {
                    let cost = checked_cost(input, &v, &next)?;
                    if trace {
                        eprintln!("Xepa UC restart trial cost={cost} current={best}");
                    }
                    if cost >= best {
                        return None;
                    }
                    if xepa_mip::heuristics::valid_incumbent(input, &v) {
                        Some(v)
                    } else {
                        xepa_mip::heuristics::project_with_rows(input, original_rows, &v, cutoff)
                    }
                });
            if let Some(alternative) = candidate
                && let Some(value) = checked_cost(input, &alternative, &next)
                && value < best
                && xepa_mip::heuristics::valid_incumbent(input, &alternative)
            {
                if trace {
                    eprintln!("Xepa UC bridged restarts cost={best} improved={value}");
                }
                y = alternative;
                bound = bound.filter(|&b| b <= value);
            }
        }
    }
    // A barrier iterate can be close enough to guide dispatch but still
    // fail incumbent tolerances in original units. Keep the binary decisions
    // fixed and polish here, while the original CSR is available. A failed
    // repair leaves the independently priced relaxation bound intact.
    if !xepa_mip::heuristics::valid_incumbent(input, &y)
        && let Some(repaired) = xepa_mip::heuristics::project_with_rows(
            input,
            original_rows,
            &y,
            deadline.min(Instant::now() + Duration::from_secs(8)),
        )
    {
        y = repaired;
    }
    if let Some(cache) = memory
        && Instant::now() < deadline
        && !xepa_core::execution::cancelled()
    {
        cache.record(input, original_rows, &y, &network_prices);
    }
    Some((y, iterations, bound))
}

#[cfg(test)]
mod tests {
    use super::*;
    use xepa_core::CscMatrix;

    #[test]
    fn bridge_internal_outages_but_preserve_a_cold_start_and_final_shutdown() {
        let events = (0..8)
            .map(|state| Event {
                previous: (state % 4 != 0).then(|| state - 1),
                state,
                start: state + 8,
                stop: None,
                initial: if state == 0 { 1. } else { 0. },
            })
            .collect();
        let schedule = Schedule {
            events,
            states: vec![],
            terminal: vec![],
            discrete_rows: vec![],
        };
        let mut x = [1., 0., 1., 0., 0., 0., 1., 0.];
        assert!(schedule.bridge_restarts(&mut x));
        assert_eq!(x, [1., 1., 1., 0., 0., 0., 1., 0.]);
        assert!(!schedule.bridge_restarts(&mut x));
    }

    #[test]
    fn sparse_commitment_budget_tracks_live_storage() {
        let budget = 36_u128 << 30;
        for (rows, cols, nnz) in [
            (2_058_776, 1_797_034, 10_823_872),
            (2_102_825, 2_334_713, 8_304_271),
            (2_103_017, 2_334_905, 9_152_469),
            (1_812_099, 2_042_862, 7_134_909),
            (6_550_920, 5_906_041, 53_397_147),
            // Actual D1, D2 and D3 first calls on the 23,643-bus grid.
            (9_211_367, 7_697_343, 39_070_256),
            (24_369_582, 20_232_103, 98_987_631),
            (21_352_236, 17_751_199, 85_062_470),
        ] {
            let bytes = model_bytes(rows, cols, nnz);
            assert!(workspace_required(bytes, bytes) <= budget);
        }
        let large = model_bytes(20_000_000, 20_000_000, 300_000_000);
        let compact = model_bytes(20_100_000, 20_100_000, 70_000_000);
        assert!(workspace_required(large, large) > budget);
        assert!(workspace_required(large, compact) < budget);
        assert!(workspace_required(model_bytes(usize::MAX, usize::MAX, usize::MAX), 0) > budget);
    }

    #[test]
    fn high_penalty_guide_preserves_relative_costs_and_price_units() {
        let mut costs = [-30., 0., 1e9];
        let factor = normalize_barrier_costs(&mut costs);
        assert_eq!(factor, 1e6);
        assert_eq!(costs, [-3e-5, 0., 1e3]);
        assert_eq!(costs.map(|v| v * factor), [-30., 0., 1e9]);
        assert_eq!(normalize_barrier_costs(&mut costs), 1.);
        assert_eq!(normalize_barrier_costs(&mut []), 1.);
    }

    #[test]
    fn guide_relaxes_only_weighted_discrete_inequalities_and_keeps_the_source() {
        let p = periods(1.);
        let a = p.a_matrix.to_csr();
        let mut q = p.clone();
        relax_guide_rows(&p, &a, &mut q, false);
        assert_eq!(q.row_lower, p.row_lower);
        assert_eq!(q.row_upper, p.row_upper);
        relax_guide_rows(&p, &a, &mut q, true);
        assert_eq!(q.row_lower[0], 1.);
        assert_eq!(q.row_upper[3], 0.);
        assert_eq!(q.row_lower[1], f64::NEG_INFINITY);
        assert_eq!(q.row_upper[2], f64::INFINITY);
        assert_eq!(p.row_lower[1], 0.);
        assert_eq!(p.row_upper[2], 2.);
        let mut mixed = p.clone();
        mixed.integrality[0] = Integrality::Continuous;
        let mut q = mixed.clone();
        relax_guide_rows(&mixed, &a, &mut q, true);
        assert_eq!(q.row_lower, mixed.row_lower);
        assert_eq!(q.row_upper, mixed.row_upper);
    }

    #[test]
    fn guide_recovery_requires_consistent_finite_iterates() {
        let mut r = xepa_ipm::IPMResult {
            bounds: None,
            x: vec![1.],
            y: vec![-1.0005],
            s: vec![0.0005],
            status: IPMStatus::NumericalError,
            iterations: 10,
            primal_objective: -1.,
            dual_objective: -1.0005,
            primal_infeasibility: 1e-10,
            dual_infeasibility: 1e-9,
            complementarity_gap: 0.0005,
            solve_time_secs: 1.,
        };
        assert!(usable_stalled_hint(&r, 1, 1));
        assert!(!usable_stalled_hint(&r, 2, 1));
        r.dual_objective = -1.1;
        assert!(!usable_stalled_hint(&r, 1, 1));
        r.dual_objective = -1.0005;
        r.dual_infeasibility = 1e-4;
        assert!(!usable_stalled_hint(&r, 1, 1));
        r.dual_infeasibility = 1e-9;
        r.y[0] = f64::NAN;
        assert!(!usable_stalled_hint(&r, 1, 1));
        r.y[0] = -1.0005;
        r.s[0] = -1.;
        assert!(!usable_stalled_hint(&r, 1, 1));
        r.s[0] = 0.0005;
        r.status = IPMStatus::Cancelled;
        assert!(!usable_stalled_hint(&r, 1, 1));
    }

    #[test]
    fn nearest_run_matches_enumerated_minimum_time_schedules() {
        for start in [0., 1.] {
            for window in 1..=4 {
                let periods = [
                    (start, [1, 1]),
                    (0.8, [2, window]),
                    (0.1, [3, 2]),
                    (0.9, [2, 2]),
                    (0.25, [2, 2]),
                    (1., [1, 1]),
                ];
                let cost = |path: u128| {
                    let bit = |i: usize| ((path >> (periods.len() - 1 - i)) & 1) as usize;
                    if bit(0) as f64 != start {
                        return f64::INFINITY;
                    }
                    let mut sum = 0.;
                    for (i, (v, span)) in periods.iter().enumerate() {
                        let s = bit(i);
                        if i > 0
                            && bit(i - 1) != s
                            && (i + 1..periods.len().min(i + span[s])).any(|j| bit(j) != s)
                        {
                            return f64::INFINITY;
                        }
                        sum += (*v - s as f64).abs();
                    }
                    sum
                };
                let best = (0..1 << periods.len())
                    .map(cost)
                    .fold(f64::INFINITY, f64::min);
                assert_eq!(cost(Schedule::nearest_run(&periods)), best);
            }
        }
    }

    #[test]
    fn dispatch_share_scales_with_work_and_preserves_guide_time() {
        let mut p = periods(0.);
        let short = Duration::from_secs(10);
        assert_eq!(dispatch_budget(&p, short), Duration::from_secs(3));
        assert_eq!(recovery_window(&p, short), Duration::ZERO);
        p.num_cols = 4_194_304;
        assert_eq!(dispatch_budget(&p, short), Duration::from_millis(6500));
        assert_eq!(recovery_window(&p, short), Duration::from_secs(1));
        let middle = dispatch_budget(&p, Duration::from_secs(30));
        assert!((16.0..16.1).contains(&middle.as_secs_f64()));
        let long = Duration::from_secs(120);
        assert_eq!(dispatch_budget(&p, long), Duration::from_secs(36));
        assert_eq!(recovery_window(&p, long), Duration::from_secs(5));
        p.num_cols = 20_000_000;
        assert!(recovery_window(&p, long) > Duration::from_secs(5));
        assert!(recovery_window(&p, long) <= long / 10);
    }

    #[test]
    fn startup_window_rejoins_shortest_gap_then_checks_all_transitions() {
        let mut p = periods(0.);
        let n = 6;
        let mut rows = Vec::new();
        let mut cols = Vec::new();
        let mut values = Vec::new();
        let mut term = |i, j, v| {
            rows.push(i);
            cols.push(j);
            values.push(v);
        };
        for t in 0..n {
            if t > 0 {
                term(t, 3 * (t - 1), -1.);
            }
            term(t, 3 * t, 1.);
            term(t, 3 * t + 1, -1.);
            term(t, 3 * t + 2, 1.);
            term(n, 3 * t + 1, 1.);
        }
        p.num_rows = n + 1;
        p.num_cols = 3 * n;
        p.a_matrix = CscMatrix::from_coo(&rows, &cols, &values, n + 1, 3 * n);
        p.row_lower = vec![0.; n + 1];
        p.row_upper = p.row_lower.clone();
        p.row_lower[n] = f64::NEG_INFINITY;
        p.col_lower = vec![0.; 3 * n];
        p.col_upper = vec![1.; 3 * n];
        p.integrality = vec![Integrality::Binary; 3 * n];
        p.cost = vec![0.; 3 * n];
        let a = p.a_matrix.to_csr();
        for cap in [1, 2] {
            p.row_upper[n] = cap as f64;
            let schedule = Schedule::recognize(&p, &a).unwrap();
            let mut x = vec![0.; 3 * n];
            for t in [0, 3, 5] {
                x[3 * t] = 1.;
            }
            schedule.repair(&p, &a, &mut x, false).unwrap();
            assert!(is_integer_feasible(&p, &x));
            assert_eq!(x.iter().skip(1).step_by(3).sum::<f64>(), cap as f64);
            assert_eq!(x[12], 1.);
            assert_eq!(x[3] == 1., cap == 1);
        }
    }

    #[test]
    fn repair_can_reverse_an_initial_shutdown_omitted_from_the_guide() {
        // A single initially running unit. If it stops in period one, it
        // must stay off for the whole horizon. Only the longer inequality
        // exceeds the guide's 16-entry limit.
        for n in [15, 16, 44] {
            let mut p = periods(1.);
            let mut rows = Vec::new();
            let mut cols = Vec::new();
            let mut values = Vec::new();
            let mut term = |i, j, v| {
                rows.push(i);
                cols.push(j);
                values.push(v);
            };
            for i in 0..n {
                if i > 0 {
                    term(i, 3 * (i - 1), -1.);
                }
                term(i, 3 * i, 1.);
                term(i, 3 * i + 1, -1.);
                term(i, 3 * i + 2, 1.);
                term(n, 3 * i, 1.);
            }
            term(n, 2, n as f64);
            p.num_rows = n + 1;
            p.num_cols = 3 * n;
            p.a_matrix = CscMatrix::from_coo(&rows, &cols, &values, n + 1, 3 * n);
            p.row_lower = vec![0.; n + 1];
            p.row_lower[0] = 1.;
            p.row_upper = p.row_lower.clone();
            p.row_lower[n] = f64::NEG_INFINITY;
            p.row_upper[n] = n as f64;
            p.col_lower = vec![0.; 3 * n];
            p.col_upper = vec![1.; 3 * n];
            p.integrality = vec![Integrality::Binary; 3 * n];
            p.cost = vec![0.; 3 * n];
            let a = p.a_matrix.to_csr();
            let schedule = Schedule::recognize(&p, &a).unwrap();
            let mut guide = vec![0.; 3 * n];
            guide[0] = 0.05;
            for i in 1..8 {
                guide[3 * i] = 0.99;
            }
            let mut x = guide.clone();
            schedule.repair(&p, &a, &mut x, false).unwrap();
            assert_eq!(x[2], 1.);
            assert!(x.iter().step_by(3).all(|&v| v == 0.));
            schedule.reconsider_runs(&p, &a, &guide, &mut x);
            for i in 0..n {
                assert_eq!(x[3 * i] == 1., n >= 16 && i < 8);
            }
            assert_eq!(x[3 * 8 + 2] == 1., n >= 16);
            assert!(is_integer_feasible(&p, &x));
        }
    }

    #[test]
    fn initial_shutdown_can_wait_for_the_end_of_a_peak() {
        // Shutting down now would prevent restarting until after the peak.
        let periods = [
            (0.05, [6, 1]),
            (1., [5, 1]),
            (1., [4, 1]),
            (1., [3, 1]),
            (0., [2, 1]),
            (0., [1, 1]),
        ];
        assert_eq!(Schedule::nearest_run(&periods), 0b011100);
        assert_eq!(Schedule::run_path(&periods, 1, 0.2), 0b111100);
        assert_eq!(Schedule::run_path(&[(0., [1, 1]); 128], 1, 0.2), 0);
        assert_eq!(Schedule::run_path(&[(1., [1, 1]); 128], 0, 0.2), u128::MAX);
    }

    #[test]
    fn penalty_trial_preserves_original_bounds_and_fixed_states() {
        let mut p = periods(0.);
        let mut guide = vec![0.; 6];
        p.cost = vec![100., -1., 0., 0., 0., 100.];
        p.integrality[0] = Integrality::Continuous;
        p.col_upper[0] = f64::INFINITY;
        let trial = penalty_trial(&p, &guide).unwrap();
        assert_eq!(trial.col_upper[0], 0.);
        assert_eq!(p.col_upper[0], f64::INFINITY);
        assert_eq!(trial.col_upper[5], p.col_upper[5]);
        guide[0] = 1.;
        assert!(penalty_trial(&p, &guide).is_none());
        guide[0] = 0.;
        p.cost[1] = 0.;
        assert!(penalty_trial(&p, &guide).is_none());
        p.cost[1] = -10.;
        assert!(penalty_trial(&p, &guide).is_none());
    }

    #[test]
    fn projected_runs_match_exhaustive_cost_with_initial_transition() {
        for initial in 0..=1 {
            for span in 1..=6 {
                let periods = [
                    (0.1, [span, 2]),
                    (0.7, [1, 2]),
                    (0.4, [2, 1]),
                    (0.98, [1, 4]),
                    (0.11, [4, 2]),
                ];
                let cost = |bits: u128| {
                    let mut prev = initial;
                    let mut until = 0;
                    let mut total = 0.;
                    for (t, (g, lens)) in periods.iter().enumerate() {
                        let state = ((bits >> (periods.len() - 1 - t)) & 1) as usize;
                        if prev != state {
                            if t < until {
                                return f64::INFINITY;
                            }
                            until = t + lens[state];
                        }
                        prev = state;
                        total += (state as f64 - *g).abs() + 0.2 * state as f64;
                    }
                    total
                };
                let best = (0..1 << periods.len())
                    .map(cost)
                    .fold(f64::INFINITY, f64::min);
                let answer = Schedule::run_path(&periods, initial, 0.2);
                assert!((cost(answer) - best).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn reconsider_runs_avoids_extending_a_marginal_start_across_certain_stops() {
        // Four periods, one unit. Starting in period two forces it on
        // through the last two periods, even if neither needs it.
        let mut p = periods(0.);
        p.num_cols = 12;
        p.num_rows = 5;
        p.a_matrix = CscMatrix::from_coo(
            &[0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4],
            &[0, 1, 2, 0, 3, 4, 5, 3, 6, 7, 8, 6, 9, 10, 11, 3, 4, 6, 9],
            &[
                1., -1., 1., -1., 1., -1., 1., -1., 1., -1., 1., -1., 1., -1., 1., 1., -3., 1., 1.,
            ],
            5,
            12,
        );
        p.col_lower = vec![0.; 12];
        p.col_upper = vec![1.; 12];
        p.cost = vec![0.; 12];
        p.integrality = vec![Integrality::Binary; 12];
        p.row_lower = vec![0.; 5];
        p.row_upper = vec![0., 0., 0., 0., f64::INFINITY];
        let a = p.a_matrix.to_csr();
        let schedule = Schedule::recognize(&p, &a).unwrap();
        for v in [0.02, 0.4] {
            let mut guide = vec![0.; 12];
            guide[3] = 0.55;
            guide[6] = v;
            guide[9] = v;
            let mut repaired = guide.clone();
            schedule.repair(&p, &a, &mut repaired, false).unwrap();
            assert_eq!(repaired[9], 1.);
            schedule.reconsider_runs(&p, &a, &guide, &mut repaired);
            if v < 0.1 {
                assert_eq!(repaired, vec![0.; 12]);
            } else {
                assert_eq!(repaired[9], 1.);
            }
            assert!(is_integer_feasible(&p, &repaired));
        }
    }

    #[test]
    fn rejected_dispatch_can_retry_once_without_leaking_rejected_prices() {
        let end = Instant::now() + Duration::from_secs(300);
        let mut attempts = Vec::new();
        let result = checked_dispatch(end, true, |goal| {
            attempts.push(goal);
            (goal == BarrierGoal::PortableDispatch).then_some((7., 11.))
        });
        assert_eq!(result, Some((7., 11.)));
        assert!(attempts == [BarrierGoal::Dispatch, BarrierGoal::PortableDispatch]);
        for (deadline, retry, success, expected) in [
            (end, true, true, 1),
            (end, false, false, 1),
            (end, true, false, 2),
            (Instant::now(), true, true, 0),
            (Instant::now() + Duration::from_secs(5), true, false, 1),
        ] {
            let mut calls = 0;
            let result = checked_dispatch(deadline, retry, |_| {
                calls += 1;
                success.then_some(5)
            });
            assert_eq!(calls, expected);
            assert_eq!(result.is_some(), expected > 0 && success);
        }
    }

    #[test]
    fn feedback_dispatch_must_match_its_proposed_binary_states() {
        let p = periods(0.);
        let y = vec![0.; 6];
        assert_eq!(checked_cost(&p, &y, &y), Some(0.));
        let mut other = y.clone();
        other[0] = 1.;
        assert_eq!(checked_cost(&p, &y, &other), None);
        other[0] = f64::NAN;
        assert_eq!(checked_cost(&p, &y, &other), None);
        assert_eq!(checked_cost(&p, &y[..5], &y), None);
        assert_eq!(checked_cost(&p, &other, &y), None);
    }

    #[test]
    fn reserve_thresholds_keep_fractional_mass_and_respect_separators() {
        for n in 4..=12 {
            for percent in 1..100 {
                let mut x = vec![percent as f64 / 100.; n];
                Schedule::spread_reserves(&vec![true; n], &mut x);
                let count = x.iter().filter(|&&v| v >= 0.5).count();
                assert!((count as f64 - n as f64 * percent as f64 / 100.).abs() <= 0.5000000001);
                assert!(x.windows(2).all(|w| w[0] >= w[1]));
            }
        }
        let mut x = [0.7, 0.7, 0.7, 0.7, 0.7, 0.2, 0.2, 0.2];
        Schedule::spread_reserves(&[true, true, false, true, true, true, true, true], &mut x);
        assert_eq!(x, [1., 0., 0.7, 1., 0., 1., 1., 0.]);
    }

    pub(super) fn periods(initial: f64) -> LpProblem {
        // Put the second transition after the minimum time constraints.
        // This makes an in-place scan see temporarily inconsistent events.
        let mut p = LpProblem {
            name: "two periods".into(),
            num_cols: 6,
            num_rows: 4,
            a_matrix: CscMatrix::from_coo(
                &[0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 3],
                &[0, 1, 2, 0, 1, 3, 0, 2, 3, 0, 3, 4, 5],
                &[1., -1., 1., 1., -2., 1., 1., 2., 1., -1., 1., -1., 1.],
                4,
                6,
            ),
            col_lower: vec![0.; 6],
            col_upper: vec![1.; 6],
            row_lower: vec![initial, 0., f64::NEG_INFINITY, 0.],
            row_upper: vec![initial, f64::INFINITY, 2., 0.],
            integrality: vec![Integrality::Binary; 6],
            cost: vec![0.; 6],
            offset: 0.,
            sense: ObjSense::Minimize,
            col_names: vec![],
            row_names: vec![],
        };
        p.integrality[0] = Integrality::Integer;
        p
    }

    #[test]
    fn split_tied_units_only_with_active_offline_response() {
        let mut p = periods(0.);
        p.num_cols = 8;
        p.col_lower = vec![0.; 8];
        p.col_upper = vec![1.; 8];
        p.integrality = vec![Integrality::Binary; 4];
        p.integrality.resize(8, Integrality::Continuous);
        p.cost = vec![0.; 8];
        p.row_upper = vec![2.; 4];
        p.row_lower = vec![f64::NEG_INFINITY; 4];
        p.a_matrix = CscMatrix::from_coo(
            &[0, 0, 1, 1, 2, 2, 3, 3],
            &[0, 4, 1, 5, 2, 6, 3, 7],
            &[2., 1., 2., 1., 2., 1., 2., 1.],
            4,
            8,
        );
        let s = Schedule {
            events: vec![],
            states: vec![true, true, true, true, false, false, false, false],
            terminal: vec![],
            discrete_rows: vec![],
        };
        let mut x = [0.4, 0.4, 0.7, 0.7, 0.3, 0., 0., 0.3];
        s.balance_reserves(&p, &p.a_matrix.to_csr(), &mut x, false);
        assert_eq!(x, [1., 0.4, 0.7, 0., 0.3, 0., 0., 0.3]);

        let mut y = [0.95, 0.95, 0., 0., 0.05, 0.05, 0., 0.];
        s.balance_reserves(&p, &p.a_matrix.to_csr(), &mut y, false);
        assert_eq!(y[1], 0.95);
        s.balance_reserves(&p, &p.a_matrix.to_csr(), &mut y, true);
        assert_eq!(y[1], 0.);
    }

    #[test]
    fn online_retry_restores_initial_unit_with_presolved_startup() {
        // The first period has no startup variable. The second can
        // transition freely and must follow the restored initial run.
        let mut p = periods(1.);
        p.num_cols = 5;
        p.num_rows = 2;
        p.a_matrix = CscMatrix::from_coo(
            &[0, 0, 1, 1, 1, 1],
            &[0, 1, 0, 2, 3, 4],
            &[1., 1., -1., 1., -1., 1.],
            2,
            5,
        );
        p.row_lower = vec![1., 0.];
        p.row_upper = p.row_lower.clone();
        p.col_lower.truncate(5);
        p.col_upper.truncate(5);
        p.cost.truncate(5);
        p.integrality.truncate(5);
        let a = p.a_matrix.to_csr();
        let s = Schedule::recognize(&p, &a).unwrap();
        let current = [0., 1., 0., 0., 0.];
        assert!(is_integer_feasible(&p, &current));
        let retry = s.extend_online_runs(&p, &a, &current).unwrap();
        assert_eq!(retry, [1., 0., 1., 0., 0.]);
        assert!(is_integer_feasible(&p, &retry));
        assert!(s.extend_online_runs(&p, &a, &retry).is_none());
    }

    #[test]
    fn auxiliary_projection_respects_metadata_and_rebuilds_events() {
        let p = periods(1.);
        let a = p.a_matrix.to_csr();
        let s = Schedule::recognize(&p, &a).unwrap();
        let mut h = StructureHints::default();
        let mut x = [0., 0., 1., 0., 0., 0.];
        assert_eq!(s.preserve_controls(&p, &a, &h, &mut x), 0);
        h.commitment.insert(0, (0, 0, 0));
        assert_eq!(s.preserve_controls(&p, &a, &h, &mut x), 0);
        h.commitment.clear();
        h.commitment.insert(3, (1, 0, 0));
        assert_eq!(s.preserve_controls(&p, &a, &h, &mut x), 1);
        assert_eq!(x, [1., 0., 0., 0., 0., 1.]);
        assert!(is_integer_feasible(&p, &x));
    }

    #[test]
    fn retry_repairs_lifted_values_before_comparison_and_preserves_the_schedule() {
        let mut p = periods(1.);
        p.cost[0] = 5.;
        let a = p.a_matrix.to_csr();
        let requested = [1., 0., 0., 1., 0., 0.];
        let mut x = requested.to_vec();
        x[0] -= 1e-9;
        assert!(!xepa_mip::heuristics::valid_incumbent(&p, &x));
        let end = Instant::now() + Duration::from_secs(1);
        assert_eq!(checked_retry(&p, &a, &mut x, &requested, end), Some(5.));
        assert_eq!(x, requested);
        let other = [0., 0., 1., 0., 0., 0.];
        assert!(checked_retry(&p, &a, &mut x, &other, end).is_none());
    }

    #[test]
    fn holding_bid_retry_keeps_existing_commitments_and_rebuilds_stops() {
        let mut p = periods(1.);
        p.cost[0] = 10.;
        p.cost[3] = 100_000.;
        let a = p.a_matrix.to_csr();
        let schedule = Schedule::recognize(&p, &a).unwrap();
        let limit = schedule.holding_tier(&p).unwrap();
        assert_eq!(limit, 10.);
        let off = [0., 0., 1., 0., 0., 0.];
        let tier = schedule
            .extend_affordable_runs(&p, &a, &off, limit)
            .unwrap();
        assert_eq!(tier, [1., 0., 0., 0., 0., 1.]);
        assert!(is_integer_feasible(&p, &tier));
        let all = schedule.extend_online_runs(&p, &a, &off).unwrap();
        assert!(
            schedule
                .extend_affordable_runs(&p, &a, &all, limit)
                .is_none()
        );
        p.cost[3] = 10.;
        assert!(schedule.holding_tier(&p).is_none());
    }

    #[test]
    fn reserve_shortfall_distinguishes_online_and_offline_awards() {
        let mut p = periods(1.);
        let mut schedule = Schedule::recognize(&p, &p.a_matrix.to_csr()).unwrap();
        // Demand 2, shortage + online award + offline award >= 2.
        // Only x0 offers online capacity. x3 offers offline response.
        p.num_cols = 9;
        p.num_rows = 7;
        p.a_matrix = CscMatrix::from_coo(
            &[0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 3, 4, 4, 5, 5, 6, 6, 6],
            &[0, 1, 2, 0, 1, 3, 0, 2, 3, 0, 3, 4, 5, 0, 6, 3, 7, 6, 7, 8],
            &[
                1., -1., 1., 1., -2., 1., 1., 2., 1., -1., 1., -1., 1., -1., 1., 1., 1., 1., 1., 1.,
            ],
            7,
            9,
        );
        p.row_lower
            .extend([f64::NEG_INFINITY, f64::NEG_INFINITY, 2.]);
        p.row_upper.extend([0., 1., f64::INFINITY]);
        p.col_lower.resize(9, 0.);
        p.col_upper.resize(9, 1.);
        p.integrality.resize(9, Integrality::Continuous);
        p.cost.extend([0., 0., 100.]);
        schedule.states.resize(9, false);
        let a = p.a_matrix.to_csr();
        let old = [0., 0., 1., 0., 0., 0., 0., 1., 1.];
        let next = schedule.restore_scarce_runs(&p, &a, &old, &old).unwrap();
        assert_eq!(&next[..6], &[1., 0., 0., 0., 0., 1.]);
        let mut free = old;
        free[8] = 0.;
        assert!(schedule.restore_scarce_runs(&p, &a, &free, &old).is_none());
    }

    #[test]
    fn lookahead_prefers_a_cut_between_balance_rows() {
        let mut p = periods(1.);
        p.num_cols = 18;
        p.num_rows = 3;
        p.col_lower.resize(18, 0.);
        p.col_upper.resize(18, 1.);
        p.integrality.fill(Integrality::Continuous);
        p.integrality.resize(18, Integrality::Continuous);
        p.a_matrix =
            CscMatrix::from_coo(&[0, 0, 1, 1, 2, 2], &[0, 8, 9, 17, 2, 16], &[1.; 6], 3, 18);
        let rows = p.a_matrix.to_csr();
        let bounds = dispatch_boundaries(&p, &rows, 8);
        assert_eq!(bounds[0].0, 9);
        assert_eq!(bounds.last().unwrap().1, 18);
    }

    #[test]
    fn dispatch_windows_carry_ramps_and_reject_infeasible_completion() {
        let mut p = periods(1.);
        p.integrality = vec![Integrality::Continuous; 6];
        p.integrality[0] = Integrality::Binary;
        p.cost.fill(1.);
        // x0 fixed at 1, x1=x0, x2=x1, x3=x2 and x4=x3, spanning two cuts.
        p.a_matrix = CscMatrix::from_coo(
            &[0, 0, 1, 1, 2, 2, 3, 3],
            &[0, 1, 1, 2, 2, 3, 3, 4],
            &[-1., 1., -1., 1., -1., 1., -1., 1.],
            4,
            6,
        );
        p.row_lower = vec![0.; 4];
        p.row_upper = vec![0.; 4];
        let a = p.a_matrix.to_csr();
        let proposal = [1., 0., 0., 0., 0., 0.];
        let deadline = Instant::now() + Duration::from_secs(3);
        let y = windowed_dispatch(&p, &a, &proposal, 2, deadline).unwrap();
        assert_eq!(y, [1., 1., 1., 1., 1., 0.]);
        p.col_upper[4] = 0.;
        assert!(windowed_dispatch(&p, &a, &proposal, 2, deadline).is_none());
        assert!(windowed_dispatch(&p, &a, &proposal, 2, Instant::now()).is_none());
    }

    #[test]
    fn barrier_storage_release_preserves_dispatch_and_prices() {
        let p = periods(1.);
        let mut ps = Presolver::default().presolve(&p);
        let x = vec![0.; ps.reduced.num_cols];
        let y = vec![1.; ps.reduced.num_rows];
        let original = ps.postsolve(&x);
        let price = ps.standard_price_hint(p.num_rows, &y);
        release_barrier_matrix(&mut ps);
        assert_eq!(ps.reduced.a_matrix.nnz(), 0);
        assert_eq!(ps.postsolve(&x), original);
        assert_eq!(ps.standard_price_hint(p.num_rows, &y), price);
    }

    #[test]
    fn online_retry_preserves_a_cold_start_and_rebuilds_shutdowns() {
        let p = periods(1.);
        let a = p.a_matrix.to_csr();
        let mut schedule = Schedule::recognize(&p, &a).unwrap();
        schedule.events.reverse();
        let current = [0., 0., 1., 0., 0., 0.];
        let next = schedule.extend_online_runs(&p, &a, &current).unwrap();
        assert_eq!(next, [1., 0., 0., 1., 0., 0.]);
        assert!(is_integer_feasible(&p, &next));
        assert!(schedule.extend_online_runs(&p, &a, &next).is_none());
        let p = periods(0.);
        let a = p.a_matrix.to_csr();
        let schedule = Schedule::recognize(&p, &a).unwrap();
        assert!(schedule.extend_online_runs(&p, &a, &[0.; 6]).is_none());
    }

    #[test]
    fn excess_epigraph_value_can_be_removed_without_changing_output() {
        let mut p = LpProblem {
            name: "expensive excess".into(),
            num_cols: 2,
            num_rows: 2,
            a_matrix: CscMatrix::from_coo(&[0, 0, 1, 1], &[0, 1, 0, 1], &[-2., 1., -1., 1.], 2, 2),
            col_lower: vec![0., 0.],
            col_upper: vec![2., f64::INFINITY],
            row_lower: vec![0., 3.],
            row_upper: vec![f64::INFINITY; 2],
            integrality: vec![Integrality::Continuous; 2],
            cost: vec![0., 2.5e-7],
            offset: 0.,
            sense: ObjSense::Minimize,
            col_names: vec![],
            row_names: vec![],
        };
        let mut x = vec![1., 1e16];
        let end = Instant::now() + Duration::from_secs(2);
        tighten_epigraphs(&p, &p.a_matrix.to_csr(), &mut x, end);
        assert_eq!(x[0], 1.);
        assert!((x[1] - 4.).abs() < 1e-12);
        assert!(is_integer_feasible(&p, &x));
        p.col_lower[1] = f64::NEG_INFINITY;
        x[1] = 1e16;
        tighten_epigraphs(&p, &p.a_matrix.to_csr(), &mut x, end);
        assert!((x[1] - 4.).abs() < 1e-12);
        assert!(is_integer_feasible(&p, &x));
        x[1] = 20.;
        p.row_upper[0] = 25.;
        tighten_epigraphs(&p, &p.a_matrix.to_csr(), &mut x, end);
        assert_eq!(x[1], 20.);
    }

    #[test]
    fn extending_an_online_run_recomputes_the_next_shutdown_floor() {
        // At 1.3 pu a single 0.725 shutdown step is impossible. The
        // online step is only 0.55, leaving 0.75 and requiring one
        // more online interval. A single rounding pass misses this.
        let p = LpProblem {
            name: "cascading ramp".into(),
            num_cols: 8,
            num_rows: 5,
            a_matrix: CscMatrix::from_coo(
                &[0, 1, 1, 1, 2, 2, 2, 3, 3, 4, 4],
                &[0, 0, 1, 3, 1, 2, 4, 1, 3, 2, 4],
                &[-1., 1., -1., 0.175, 1., -1., 0.175, 1., -2., 1., -2.],
                5,
                8,
            ),
            col_lower: vec![0.; 8],
            col_upper: vec![2., 2., 2., 1., 1., 1., 1., 1.],
            row_lower: vec![f64::NEG_INFINITY; 5],
            row_upper: vec![-1.3, 0.725, 0.725, 0., 0.],
            integrality: [
                vec![Integrality::Continuous; 3],
                vec![Integrality::Binary; 5],
            ]
            .concat(),
            cost: vec![0.; 8],
            offset: 0.,
            sense: ObjSense::Minimize,
            col_names: vec![],
            row_names: vec![],
        };
        let schedule = Schedule {
            states: vec![false, false, false, true, true, false, false, false],
            events: vec![Event {
                previous: Some(3),
                state: 4,
                start: 5,
                stop: Some(6),
                initial: 0.,
            }],
            terminal: vec![(3, 7)],
            discrete_rows: vec![],
        };
        let mut x = [0.; 8];
        schedule
            .repair_events(&p, &p.a_matrix.to_csr(), &mut x, true)
            .unwrap();
        assert_eq!(&x[3..], &[1., 1., 0., 0., 0.]);
    }

    #[test]
    fn hard_capacity_covers_positive_output_with_fixed_ramp_slacks() {
        // -p0 + 0.1 u0 - s0 <= -0.7
        // p0 - p1 + 0.1 u1 - s1 <= 0.6, p1 <= 2 u1
        let p = LpProblem {
            name: "hard capacity".into(),
            num_cols: 6,
            num_rows: 3,
            a_matrix: CscMatrix::from_coo(
                &[0, 0, 0, 1, 1, 1, 1, 2, 2],
                &[0, 2, 4, 0, 1, 3, 5, 1, 3],
                &[-1., 0.1, -1., 1., -1., 0.1, -1., 1., -2.],
                3,
                6,
            ),
            col_lower: vec![0.; 6],
            col_upper: vec![2., 2., 1., 1., 0., 0.],
            row_lower: vec![f64::NEG_INFINITY; 3],
            row_upper: vec![-0.7, 0.6, 0.],
            integrality: vec![
                Integrality::Continuous,
                Integrality::Continuous,
                Integrality::Binary,
                Integrality::Binary,
                Integrality::Continuous,
                Integrality::Continuous,
            ],
            cost: vec![0.; 6],
            offset: 0.,
            sense: ObjSense::Minimize,
            col_names: vec![],
            row_names: vec![],
        };
        let schedule = Schedule {
            states: vec![false, false, true, true, false, false],
            events: vec![],
            terminal: vec![],
            discrete_rows: vec![],
        };
        let mut x = [0., 0., 1., 0., 0., 0.];
        assert!(schedule.cover_min_output(&p, &p.a_matrix.to_csr(), &mut x));
        assert_eq!(x[3], 1.);
    }

    #[test]
    fn ramp_floor_checks_long_startup_and_shutdown_trajectories() {
        // Output, online status and eleven possible trajectory events.
        // Only the first shutdown event is active in the rounded schedule.
        let mut p = LpProblem {
            name: "slow shutdown".into(),
            num_cols: 14,
            num_rows: 3,
            a_matrix: CscMatrix::from_coo(
                &[0, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2],
                &[0, 0, 1, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13],
                &[
                    -1., 1., -1., 1., -12.05, -1.015, -0.9, -0.8, -0.7, -0.6, -0.5, -0.4, -0.3,
                    -0.2, -0.1, -0.05,
                ],
                3,
                14,
            ),
            col_lower: vec![0.; 14],
            col_upper: vec![1.; 14],
            row_lower: vec![f64::NEG_INFINITY; 3],
            row_upper: vec![-7.35, 4.70, 0.],
            integrality: vec![Integrality::Binary; 14],
            cost: vec![0.; 14],
            offset: 0.,
            sense: ObjSense::Minimize,
            col_names: vec![],
            row_names: vec![],
        };
        p.col_upper[..2].fill(12.05);
        p.integrality[..2].fill(Integrality::Continuous);
        let a = p.a_matrix.to_csr();
        let mut schedule = Schedule {
            states: vec![false; 14],
            events: vec![],
            terminal: vec![],
            discrete_rows: vec![],
        };
        schedule.states[2] = true;
        let mut x = vec![0.; 14];
        x[3] = 1.;
        // The ramp requires 2.65, above the trajectory allowance of 1.015.
        assert!(schedule.cover_min_output(&p, &a, &mut x));
        assert_eq!(x[2], 1.);
        x[2] = 0.;
        p.row_upper[1] = 6.35;
        assert!(!schedule.cover_min_output(&p, &a, &mut x));
        assert_eq!(x[2], 0.);
    }

    #[test]
    fn ramp_floor_keeps_a_unit_online_only_while_output_is_required() {
        // Initial production >= 0.19 and ramp down <= 0.1 force at
        // least 0.09 in period two. A fixed shutdown would use slack.
        let mut p = LpProblem {
            name: "shutdown".into(),
            num_cols: 4,
            num_rows: 3,
            a_matrix: CscMatrix::from_coo(
                &[0, 1, 1, 2, 2, 2],
                &[0, 0, 1, 1, 2, 3],
                &[-1., 1., -1., 1., -0.62, -1.],
                3,
                4,
            ),
            col_lower: vec![0.; 4],
            col_upper: vec![0.62, 0.62, 1., f64::INFINITY],
            row_lower: vec![f64::NEG_INFINITY; 3],
            row_upper: vec![-0.19, 0.1, 0.],
            integrality: vec![
                Integrality::Continuous,
                Integrality::Continuous,
                Integrality::Binary,
                Integrality::Continuous,
            ],
            cost: vec![0., 0.01, 0., 25.],
            offset: 0.,
            sense: ObjSense::Minimize,
            col_names: vec![],
            row_names: vec![],
        };
        let a = p.a_matrix.to_csr();
        let schedule = Schedule {
            states: vec![false, false, true, false],
            events: vec![],
            terminal: vec![],
            discrete_rows: vec![],
        };
        let mut x = vec![0.; 4];
        assert!(schedule.cover_min_output(&p, &a, &mut x));
        assert_eq!(x, [0., 0., 1., 0.]);
        assert!(!schedule.cover_min_output(&p, &a, &mut x));
        x[2] = 0.;
        p.row_upper[1] = 0.2;
        assert!(!schedule.cover_min_output(&p, &a, &mut x));
        // The first schedule uses only mandatory floors. A failed
        // dispatch may recover the guide's nonzero output on retry.
        let mut retry = x.clone();
        retry[1] = 0.2;
        assert!(!schedule.cover_min_output(&p, &a, &mut retry));
        assert!(schedule.cover_output(&p, &a, &mut retry, true));
        assert_eq!(retry[2], 1.);
        assert!(!schedule.cover_output(&p, &a, &mut retry, true));
        p.row_upper[1] = 0.1;
        // A status-dependent starting point and ramp can change
        // whether the next period requires positive production.
        p.a_matrix = CscMatrix::from_coo(
            &[0, 0, 1, 1, 1, 2, 2, 2],
            &[0, 4, 0, 1, 2, 1, 2, 3],
            &[-1., 0.07, 1., -1., 0.04, 1., -0.62, -1.],
            3,
            5,
        );
        p.num_cols = 5;
        p.cost.push(0.);
        p.col_lower.push(0.);
        p.col_upper.push(1.);
        p.integrality.push(Integrality::Binary);
        let mut schedule = schedule;
        schedule.states.push(true);
        x.push(1.);
        let a = p.a_matrix.to_csr();
        p.row_upper[0] = -0.08;
        assert!(schedule.cover_min_output(&p, &a, &mut x));
        x[2] = 0.;
        x[4] = 0.;
        assert!(!schedule.cover_min_output(&p, &a, &mut x));
        x[4] = 1.;
        p.cost[3] = 0.;
        assert!(!schedule.cover_min_output(&p, &a, &mut x));
    }

    #[test]
    fn reverse_periods_and_permuted_ramp_terms_propagate_to_capacity() {
        // u0, u2, p2, p1, p0, violation. The last row supplies the
        // initial floor. Both ramp rows precede it in reverse time.
        let p = LpProblem {
            name: "reverse ramp".into(),
            num_cols: 6,
            num_rows: 4,
            a_matrix: CscMatrix::from_coo(
                &[0, 0, 0, 1, 1, 1, 2, 2, 3, 3],
                &[1, 2, 5, 0, 2, 3, 3, 4, 0, 4],
                &[-1., 1., -1., 0.04, -1., 1., -1., 1., 0.07, -1.],
                4,
                6,
            ),
            cost: vec![0., 0., 1., 0., 0., 500.],
            offset: 0.,
            col_lower: vec![0.; 6],
            col_upper: vec![1., 1., 1., 1., 1., f64::INFINITY],
            row_lower: vec![f64::NEG_INFINITY; 4],
            row_upper: vec![0., 0.1, 0.1, -0.1],
            integrality: vec![
                Integrality::Binary,
                Integrality::Binary,
                Integrality::Continuous,
                Integrality::Continuous,
                Integrality::Continuous,
                Integrality::Continuous,
            ],
            sense: ObjSense::Minimize,
            col_names: vec![],
            row_names: vec![],
        };
        let schedule = Schedule {
            states: vec![true, true, false, false, false, false],
            events: vec![],
            terminal: vec![],
            discrete_rows: vec![],
        };
        let a = p.a_matrix.to_csr();
        let mut x = [1., 0., 0., 0., 0., 0.];
        assert!(schedule.cover_min_output(&p, &a, &mut x));
        assert_eq!(x[1], 1.);
        assert!(!schedule.cover_min_output(&p, &a, &mut [0.; 6]));
    }

    #[test]
    fn binding_demand_ramp_is_restored_before_accepting_dispatch() {
        let mut p = LpProblem {
            name: "binding demand".into(),
            num_cols: 4,
            num_rows: 1,
            a_matrix: CscMatrix::from_coo(&[0; 4], &[0, 1, 2, 3], &[1., 1., -1., -1.], 1, 4),
            col_lower: vec![0.; 4],
            col_upper: vec![4., 4., 1., 1.],
            row_lower: vec![-1.],
            row_upper: vec![1.],
            integrality: vec![Integrality::Continuous; 4],
            cost: vec![-2., -1., -1., -1.],
            offset: 0.,
            sense: ObjSense::Minimize,
            col_names: vec![],
            row_names: vec![],
        };
        let a = p.a_matrix.to_csr();
        let ramps = demand_ramps(&p, &a);
        assert_eq!(ramps, vec![0]);
        let mut fixed = p.clone();
        fixed.row_lower[0] = f64::NEG_INFINITY;
        fixed.row_upper[0] = f64::INFINITY;
        let deadline = Instant::now() + Duration::from_secs(2);
        let first = dispatch(fixed.clone(), deadline).unwrap();
        assert!(!is_integer_feasible(&p, &first));
        let x = dispatch_with_ramps(fixed, &p, &ramps, deadline).unwrap();
        assert!(is_integer_feasible(&p, &x));
        assert!((x[0] + x[1] - 3.).abs() < 1e-6);
        p.cost[0] = 1.;
        assert!(demand_ramps(&p, &a).is_empty());
        p.cost[0] = -2.;
        p.integrality[0] = Integrality::Binary;
        assert!(demand_ramps(&p, &a).is_empty());
        p.integrality[0] = Integrality::Continuous;
        p.row_upper[0] = 0.;
        assert!(demand_ramps(&p, &a).is_empty());
    }

    #[test]
    fn extend_and_rebuild_both_event_directions() {
        for (initial, states, expected) in [
            (0., [0.6, 0.4], [1., 1., 0., 1., 0., 0.]),
            (1., [0.4, 0.6], [0., 0., 1., 0., 0., 0.]),
        ] {
            let p = periods(initial);
            let a = p.a_matrix.to_csr();
            let mut x = [states[0], 0., 0., states[1], 0., 0.];
            Schedule::recognize(&p, &a)
                .unwrap()
                .repair(&p, &a, &mut x, false)
                .unwrap();
            assert_eq!(x, expected);
            assert!(is_integer_feasible(&p, &x));
        }
    }

    #[test]
    fn reject_ambiguous_states_and_nonbinary_domains() {
        let mut p = periods(0.);
        p.col_upper[3] = 2.;
        assert!(Schedule::recognize(&p, &p.a_matrix.to_csr()).is_none());
        p.col_upper[3] = 1.;
        p.row_lower[3] = 1.;
        assert!(Schedule::recognize(&p, &p.a_matrix.to_csr()).is_none());
        assert!(commitment_start(&p, Duration::ZERO).is_none());
    }

    #[test]
    fn reserve_retry_rebuilds_events_and_skips_duplicate_dispatches() {
        let p = periods(0.);
        let a = p.a_matrix.to_csr();
        let plan = Schedule::recognize(&p, &a).unwrap();
        let guide = vec![0.1, 0.1, 0., 0.1, 0., 0.];
        let old = [0.; 6];
        let next = plan
            .reserve_alternative(&p, &a, guide.clone(), &old, false)
            .unwrap();
        assert_eq!(next, [1., 1., 0., 1., 0., 0.]);
        assert!(is_integer_feasible(&p, &next));
        assert!(
            plan.reserve_alternative(&p, &a, guide, &next, false)
                .is_none()
        );
        assert!(
            plan.reserve_alternative(&p, &a, vec![0.01; 6], &old, false)
                .is_none()
        );
    }

    #[test]
    fn reject_nonfinite_or_conflicting_choices() {
        let mut p = periods(0.);
        let a = p.a_matrix.to_csr();
        let plan = Schedule::recognize(&p, &a).unwrap();
        assert!(plan.repair(&p, &a, &mut [f64::NAN; 6], false).is_none());
        p.row_upper[2] = 0.;
        assert!(plan.repair(&p, &a, &mut [1.; 6], false).is_none());
    }

    #[test]
    fn omitted_shutdown_and_terminal_start_are_reconstructed() {
        let mut p = periods(0.);
        p.row_lower = vec![0., 0., -1.];
        p.row_upper = p.row_lower.clone();
        p.num_cols = 9;
        p.num_rows = 4;
        p.a_matrix = CscMatrix::from_coo(
            &[0, 0, 0, 1, 1, 1, 2, 2, 3, 3, 3],
            &[0, 1, 2, 0, 3, 4, 3, 5, 6, 7, 8],
            &[1., -1., 1., -1., 1., -1., -1., -1., 1., -1., 1.],
            4,
            9,
        );
        p.row_lower.push(0.);
        p.row_upper.push(0.);
        p.col_lower.resize(9, 0.);
        p.col_upper.resize(9, 1.);
        p.cost.resize(9, 0.);
        p.integrality.resize(9, Integrality::Binary);
        let a = p.a_matrix.to_csr();
        let mut x = [0.8, 0., 0., 0.1, 0., 0.9, 0., 0., 0.];
        Schedule::recognize(&p, &a)
            .unwrap()
            .repair(&p, &a, &mut x, false)
            .unwrap();
        assert_eq!(x, [1., 1., 0., 1., 0., 0., 0., 0., 0.]);
        assert!(is_integer_feasible(&p, &x));
    }

    #[test]
    fn ranged_prices_use_both_sides_and_ignore_box_rows() {
        let mut p = periods(0.);
        p.row_lower[3] = -1.;
        let ps = Presolver::with_max_passes(0).presolve(&p);
        let y = ps
            .standard_price_hint(p.num_rows, &[2., 3., 4., 5., 6., 99.])
            .unwrap();
        assert_eq!(y, vec![2., -3., 4., -1.]);
        assert!(
            ps.standard_price_hint(p.num_rows, &[2., 3., 4., 5.])
                .is_none()
        );
    }

    #[test]
    fn interrupted_prices_cannot_exclude_any_original_schedule() {
        let mut p = periods(0.);
        p.offset = -19.;
        p.cost = vec![2., 3., -2., 1., 4., 1.];
        let ps = Presolver::with_max_passes(0).presolve(&p);
        let mut best = f64::INFINITY;
        for mask in 0..64 {
            let x: Vec<_> = (0..6).map(|i| ((mask >> i) & 1) as f64).collect();
            if is_integer_feasible(&p, &x) {
                best = best.min(compute_objective(&p, &x));
            }
        }
        assert!(best.is_finite());
        for price in [0., -2., 3., f64::NAN, 1e10] {
            let hint = ps.standard_price_hint(p.num_rows, &[price, 5., -4., price]);
            let y = if price.is_finite() {
                hint.unwrap()
            } else {
                // The lifter rejects a corrupt hint. Also exercise the
                // independent nonfinite guard at the support boundary.
                assert!(hint.is_none());
                vec![price, -5., -4., price]
            };
            let bound =
                xepa_mip::safe_dual::recover(&p, y, Instant::now() + Duration::from_secs(1))
                    .unwrap();
            assert!(bound <= best);
        }
    }

    #[test]
    fn dispatch_checks_deadline_and_lifts_fixed_values() {
        // Two dispatch quantities with a coupling constraint and a fixed switch.
        let p = LpProblem {
            name: "dispatch".into(),
            num_cols: 3,
            num_rows: 2,
            a_matrix: CscMatrix::from_coo(
                &[0, 0, 0, 1, 1],
                &[0, 1, 2, 1, 2],
                &[-1., 1., 2., 2., 1.],
                2,
                3,
            ),
            col_lower: vec![1., 0., 0.],
            col_upper: vec![1., 5., 5.],
            row_lower: vec![2., 3.],
            row_upper: vec![f64::INFINITY; 2],
            integrality: vec![
                Integrality::Binary,
                Integrality::Continuous,
                Integrality::Continuous,
            ],
            cost: vec![1.; 3],
            offset: 0.,
            sense: ObjSense::Minimize,
            col_names: vec![],
            row_names: vec![],
        };
        let almost = vec![1., 1. - 1e-5, 1.];
        assert!(!is_integer_feasible(&p, &almost));
        let end = Instant::now() + Duration::from_secs(2);
        assert!(
            repair_dispatch(
                &p,
                almost.clone(),
                IPMStatus::MaxIterations,
                Instant::now(),
                Duration::ZERO
            )
            .is_none()
        );
        assert!(
            repair_dispatch(
                &p,
                almost.clone(),
                IPMStatus::TimeLimit,
                end,
                Duration::ZERO
            )
            .is_none()
        );
        let reserved = Duration::from_secs(1);
        assert!(
            repair_dispatch(
                &p,
                almost.clone(),
                IPMStatus::TimeLimit,
                Instant::now(),
                reserved
            )
            .is_none()
        );
        for status in [
            IPMStatus::MaxIterations,
            IPMStatus::NumericalError,
            IPMStatus::TimeLimit,
        ] {
            let x = repair_dispatch(&p, almost.clone(), status, end, reserved).unwrap();
            assert_eq!(x[0], 1.);
            assert!(is_integer_feasible(&p, &x));
        }
        assert!(dispatch(p.clone(), Instant::now()).is_none());
        let x = dispatch(p.clone(), Instant::now() + Duration::from_secs(2)).unwrap();
        assert!(is_integer_feasible(&p, &x));
        assert!((x[1] + x[2] - 2.).abs() < 1e-7);
    }
    #[test]
    fn initial_shutdown_without_a_startup_is_a_complement() {
        let mut p = periods(1.);
        p.num_cols = 6;
        p.num_rows = 2;
        p.row_lower = vec![1., 0.];
        p.row_upper = p.row_lower.clone();
        p.a_matrix = CscMatrix::from_coo(
            &[0, 0, 1, 1, 1, 1],
            &[0, 1, 0, 2, 3, 4],
            &[1., 1., -1., 1., -1., 1.],
            2,
            6,
        );
        p.integrality[5] = Integrality::Continuous;
        p.cost.fill(-1.);
        let a = p.a_matrix.to_csr();
        for v in [0., 1.] {
            let mut x = [v, v, 1., 0., 0., 0.];
            Schedule::recognize(&p, &a)
                .unwrap()
                .repair(&p, &a, &mut x, false)
                .unwrap();
            assert_eq!(x, [v, 1. - v, 1., 1. - v, 0., 0.]);
            assert!(is_integer_feasible(&p, &x));
        }
    }

    #[test]
    fn repeated_sums_preserve_original_activities_and_mixed_bounds() {
        let mut p = periods(0.);
        let mut rows = vec![];
        let mut cols = vec![];
        let mut vals = vec![];
        for i in 0..8 {
            for j in 0..32 {
                rows.push(i);
                cols.push(j + usize::from(i >= 3) * 32);
                vals.push(if i == 6 && j == 1 {
                    1. + f64::EPSILON
                } else {
                    1.
                });
            }
            rows.push(i);
            cols.push(64 + i);
            vals.push(-3.5);
        }
        p.num_rows = 8;
        p.num_cols = 72;
        p.a_matrix = CscMatrix::from_coo(&rows, &cols, &vals, 8, 72);
        p.col_lower = vec![0.; 72];
        p.col_lower[32] = -5.;
        p.col_upper = vec![10.; 72];
        p.row_lower = vec![0.; 8];
        p.row_upper = vec![f64::INFINITY; 8];
        p.row_upper[7] = 0.;
        p.integrality = vec![Integrality::Continuous; 72];
        p.cost = vec![2.; 72];
        let a = p.a_matrix.to_csr();
        let q = factor_sums(&p, &a).unwrap();
        assert_eq!((q.num_rows, q.num_cols), (10, 74));
        assert_eq!(&q.col_lower[72..], &[0., f64::NEG_INFINITY]);
        let b = q.a_matrix.to_csr();
        assert_eq!(a.row_slice(6), b.row_slice(6));
        assert_eq!(a.row_slice(7), b.row_slice(7));
        let mut x: Vec<f64> = (0..72).map(|j| (j % 4) as f64).collect();
        x[32] = -5.;
        x.push(x[..32].iter().sum());
        x.push(x[32..64].iter().sum());
        let activity = |m: &CsrMatrix, i: usize| -> f64 {
            let (js, vs) = m.row_slice(i);
            js.iter().zip(vs).map(|(&j, &v)| x[j] * v).sum()
        };
        for i in 0..8 {
            assert_eq!(activity(&a, i), activity(&b, i));
        }
        assert_eq!(activity(&b, 8), 0.);
        assert_eq!(activity(&b, 9), 0.);
        assert_eq!(&q.cost[72..], &[0., 0.]);
        assert!(factor_sums(&q, &b).is_none());
        assert!(!grid::shared_balances(&p, &a));
        assert!(grid::shared_balances(&q, &b));
        let native = grid::reserve_model(&q, &b).unwrap();
        assert_eq!((native.num_rows, native.num_cols), (q.num_rows, q.num_cols));
        assert_eq!(native.a_matrix.values, q.a_matrix.values);
    }

    #[test]
    fn alternating_starts_and_stops_do_not_chase_each_other() {
        let mut p = periods(0.);
        let n = 36;
        let mut rows = vec![];
        let mut cols = vec![];
        let mut vals = vec![];
        p.row_lower = vec![];
        p.row_upper = vec![];
        for t in 0..n {
            let j = 3 * t;
            let mut event = vec![(j, 1.), (j + 1, -1.), (j + 2, 1.)];
            if t > 0 {
                event.push((j - 3, -1.));
            }
            let mut constraints = vec![(event, 0., 0.)];
            if t + 1 < n {
                constraints.push((vec![(j, 1.), (j + 1, -2.), (j + 3, 1.)], 0., f64::INFINITY));
                constraints.push((
                    vec![(j, 1.), (j + 2, 2.), (j + 3, 1.)],
                    f64::NEG_INFINITY,
                    2.,
                ));
            }
            for (terms, lo, hi) in constraints {
                for (k, v) in terms {
                    rows.push(p.row_lower.len());
                    cols.push(k);
                    vals.push(v);
                }
                p.row_lower.push(lo);
                p.row_upper.push(hi);
            }
        }
        p.num_rows = p.row_lower.len();
        p.num_cols = 3 * n;
        p.a_matrix = CscMatrix::from_coo(&rows, &cols, &vals, p.num_rows, p.num_cols);
        p.col_lower = vec![0.; p.num_cols];
        p.col_upper = vec![1.; p.num_cols];
        p.integrality = vec![Integrality::Binary; p.num_cols];
        p.cost = vec![0.; p.num_cols];
        let a = p.a_matrix.to_csr();
        let mut x = vec![0.; p.num_cols];
        for t in (0..n).step_by(2) {
            x[3 * t] = 1.;
        }
        Schedule::recognize(&p, &a)
            .unwrap()
            .repair(&p, &a, &mut x, false)
            .unwrap();
        assert!(is_integer_feasible(&p, &x));
        assert_eq!(&x[..4], &[1., 1., 0., 1.]);
    }

    #[test]
    fn temporal_hints_verify_scrambled_transitions_without_column_order() {
        use xepa_core::model::CommitmentHint;
        // Period 0: state=4, start=1, stop=5 (initial_on=false) -> u0 - v0 + w0 = 0
        // Period 1: state=0, start=3, stop=2                     -> u1 - u0 - v1 + w1 = 0
        // Intentionally omit exclusive start+stop<=1 rows and scramble column order.
        let rows = vec![0, 0, 0, 1, 1, 1, 1];
        let cols = vec![4, 1, 5, 0, 4, 3, 2];
        let vals = vec![1., -1., 1., 1., -1., -1., 1.];
        let p = LpProblem {
            name: "scrambled".into(),
            num_cols: 6,
            num_rows: 2,
            a_matrix: CscMatrix::from_coo(&rows, &cols, &vals, 2, 6),
            cost: vec![0.; 6],
            col_lower: vec![0.; 6],
            col_upper: vec![1.; 6],
            row_lower: vec![0., 0.],
            row_upper: vec![0., 0.],
            sense: ObjSense::Minimize,
            offset: 0.,
            integrality: vec![Integrality::Binary; 6],
            col_names: vec![],
            row_names: vec![],
        };
        let a = p.a_matrix.to_csr();
        let mut hints = StructureHints::default();
        for (col, period, role, init) in [
            (4, 0, CommitmentRole::State, Some(false)),
            (1, 0, CommitmentRole::Start, None),
            (5, 0, CommitmentRole::Stop, None),
            (0, 1, CommitmentRole::State, None),
            (3, 1, CommitmentRole::Start, None),
            (2, 1, CommitmentRole::Stop, None),
        ] {
            hints.temporal.insert(
                col,
                CommitmentHint {
                    unit: 7,
                    period,
                    role,
                    bus: 1,
                    zone: 0,
                    initial_on: init,
                },
            );
        }
        let schedule = Schedule::from_hints(&p, &a, &hints).expect("verified from hints");
        assert_eq!(schedule.events.len(), 2);
        assert_eq!(schedule.events[0].state, 4);
        assert_eq!(schedule.events[1].previous, Some(4));
        assert_eq!(schedule.events[1].state, 0);
        // Corrupt a hint -> matrix verification must reject it.
        hints.temporal.get_mut(&4).unwrap().initial_on = Some(true);
        assert!(Schedule::from_hints(&p, &a, &hints).is_none());
    }
}
