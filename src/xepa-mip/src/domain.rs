//! Node-local propagation. A literal is x >= v (even slot) or -x >= v
//! (odd slot). Learned clauses forbid simultaneous truth of their literals.
mod retention;
use super::inequality::Row;
use retention::Retention;

const CLAUSE_LIMIT: usize = 32_768;
const ROW_LIMIT: usize = 2_048;
use super::*;
use std::collections::{HashMap, VecDeque};
use std::sync::Arc;
type Lit = (usize, f64);
pub(super) type Clause = Vec<Lit>;
type BoxChange = (usize, f64, f64);
#[derive(Clone)]
struct Event {
    previous: Option<usize>,
    lit: Lit,
    old: f64,
    side: Option<usize>,
    level: usize,
    reason: Option<Vec<usize>>,
}
/// Outward enclosure of the minimum on a signed row. Infinite
/// contributors are counted separately so fixing the last one is cheap.
#[derive(Clone, Copy, Default)]
struct Activity {
    min: f64,
    infinite: usize,
}
impl Activity {
    fn add(&mut self, c: f64, v: f64) {
        if v.is_finite() {
            self.min = c.mul_add(v, self.min).next_down()
        } else {
            self.infinite += 1;
        }
    }
    fn change(&mut self, c: f64, old: f64, new: f64) {
        if old.is_finite() {
            self.min = (-c).mul_add(old, self.min).next_down()
        } else {
            self.infinite -= 1;
        }
        self.add(c, new);
    }
}
// Page by signed column. A sparse set of learned clauses needs no hash
// lookup and allocates lists only for the pages it actually watches.
const PAGE: usize = 64;
#[derive(Clone, Default)]
struct Watches(Vec<Option<Box<[Vec<usize>; PAGE]>>>);

impl Watches {
    fn list(&mut self, s: usize) -> &mut Vec<usize> {
        let page = s / PAGE;
        if page >= self.0.len() {
            self.0.resize_with(page + 1, || None);
        }
        let slots =
            self.0[page].get_or_insert_with(|| Box::new(std::array::from_fn(|_| Vec::new())));
        &mut slots[s % PAGE]
    }

    fn take(&mut self, s: usize) -> Option<Vec<usize>> {
        let slots = self.0.get_mut(s / PAGE)?.as_mut()?;
        let list = &mut slots[s % PAGE];
        (!list.is_empty()).then(|| std::mem::take(list))
    }
}

#[derive(Clone, Default)]
pub(super) struct Domain {
    csr: Option<Arc<xepa_core::sparse::CsrMatrix>>,
    baseline: Arc<Vec<Activity>>,
    pub stats: LearningStats,
    clauses: Retention,
    proofs: Retention,
    numeric: Vec<Arc<Cut>>,
    links: HashMap<usize, Vec<usize>>,
    db: Vec<Clause>,
    watches: Watches,
    cache: TrailCache,
    units: Vec<usize>,
    /// Signed pressure from separating Farkas combinations. A positive
    /// coefficient favors rounding down in the reconstructed <= row.
    pub ray_pressure: HashMap<usize, f64>,
    pub activity: HashMap<usize, f64>,
    pub deductions: usize,
    pub visits: usize,
    since: Option<Instant>,
    spent: Duration,
    calls: usize,
    rejected: usize,
}
impl Domain {
    pub fn init(&mut self, p: &LpProblem) {
        if p.a_matrix.values.len() > 3_000_000 || p.num_rows > 500000 {
            return;
        }
        let csr = p.a_matrix.to_csr();
        let mut base = vec![Activity::default(); 2 * p.num_rows];
        for i in 0..p.num_rows {
            let (js, a) = csr.row_slice(i);
            for (&j, &c) in js.iter().zip(a) {
                if c == 0. {
                    continue;
                }
                let side = 2 * i + usize::from(c < 0.);
                base[side].add(c.abs(), p.col_lower[j]);
                base[side ^ 1].add(c.abs(), -p.col_upper[j]);
            }
        }
        self.baseline = Arc::new(base);
        self.csr = Some(Arc::new(csr));
    }
    pub fn count(&self) -> usize {
        self.clauses.count()
    }
    pub fn unit_count(&self) -> usize {
        self.units.len()
    }
    pub fn export(&self, n: usize) -> Vec<Clause> {
        self.db
            .iter()
            .skip(self.clauses.since(n))
            .take(32)
            .cloned()
            .collect()
    }
    pub fn add(&mut self, p: &LpProblem, c: Clause) {
        // Imported proofs have no local decision levels. Their width
        // is an upper bound on the number of represented levels.
        let width = c.len();
        self.learn(p, c, width);
    }
    fn collect_clauses(&mut self, limit: usize) {
        let n = self.clauses.collect(&mut self.db, limit);
        if n == 0 {
            return;
        }
        self.stats.clauses_retired += n;
        self.watches = Watches::default();
        self.units.clear();
        for (id, c) in self.db.iter().enumerate() {
            if c.len() == 1 {
                self.units.push(id);
            } else {
                for &(s, _) in &c[..2] {
                    self.watches.list(s).push(id);
                }
            }
        }
    }
    fn learn(&mut self, p: &LpProblem, mut c: Clause, levels: usize) {
        if c.is_empty() || c.len() > 48 {
            return;
        }
        for (s, v) in &mut c {
            if p.integrality[*s / 2] == Integrality::Continuous || !v.is_finite() || v.abs() > 1e14
            {
                return;
            }
            *v = v.ceil();
        }
        c.retain(|&(s, v)| {
            v > if s % 2 == 0 {
                p.col_lower[s / 2]
            } else {
                -p.col_upper[s / 2]
            }
        });
        if c.is_empty() {
            return;
        }
        c.sort_by(|a, b| a.0.cmp(&b.0).then(b.1.total_cmp(&a.1)));
        c.dedup_by_key(|l| l.0);
        if self.db.iter().rev().take(16).any(|v| v == &c) {
            return;
        }
        self.collect_clauses(CLAUSE_LIMIT);
        let id = self.db.len();
        let serial = self.count();
        self.clauses.push(levels, c.len());
        // Age by learned clauses rather than clock time. Batch the decay
        // to avoid rescanning every active variable on each conflict.
        if serial > 0 && serial.is_multiple_of(32) {
            self.activity.retain(|_, value| {
                *value *= 0.5;
                *value >= 1e-8
            });
        }
        for &(s, _) in &c {
            *self.activity.entry(s / 2).or_default() += 1. / c.len() as f64;
        }
        if c.len() == 1 {
            self.units.push(id)
        } else {
            for &(s, _) in &c[..2] {
                self.watches.list(s).push(id);
            }
        }
        self.db.push(c);
    }
    pub fn propagate(&mut self, p: &LpProblem, b: &mut Vec<BoxChange>) -> bool {
        if b.is_empty() && self.units.is_empty() {
            return true;
        }
        let begin = Instant::now();
        let elapsed = begin.duration_since(*self.since.get_or_insert(begin));
        self.calls += 1;
        // Sampling preserves a path back to full propagation if the
        // character of the active subtree changes. Watches always run.
        let allowance = if self.rejected * 10 >= self.calls {
            elapsed / 3
        } else {
            elapsed / 12
        };
        let rows = p.a_matrix.nnz() <= 256
            || self.calls <= 8
            || self.spent < allowance
            || self.calls % 32 == 0;
        if !rows && self.numeric.is_empty() && self.db.is_empty() {
            return true;
        }
        let ok = self.closure(p, b, rows);
        self.spent += begin.elapsed();
        self.rejected += usize::from(!ok);
        ok
    }
    pub(super) fn closure(&mut self, p: &LpProblem, b: &mut Vec<BoxChange>, rows: bool) -> bool {
        let mut t = Trail::resume(p, std::mem::take(&mut self.cache), b);
        let valid = self.extend(&mut t, b, rows);
        self.cache = t.save();
        valid
    }

    fn extend(&mut self, t: &mut Trail<'_>, b: &mut Vec<BoxChange>, rows: bool) -> bool {
        let p = t.p;
        let mut result = Ok(());
        for (k, &change @ (j, l, u)) in b.iter().enumerate().skip(t.path.len()) {
            result = t
                .push((2 * j, l), k + 1, None)
                .and_then(|_| t.push((2 * j + 1, -u), k + 1, None));
            if result.is_err() {
                break;
            }
            t.path.push(Decision {
                change,
                original: (p.col_lower[j], p.col_upper[j]),
                end: t.events.len(),
            });
        }
        let input = t.events.len();
        if result.is_ok() {
            for &id in &self.units {
                let (s, v) = self.db[id][0];
                result = t.push((s ^ 1, 1. - v), 0, Some(vec![]));
                if result.is_err() {
                    break;
                }
            }
        }
        if result.is_ok() {
            result = t.run(self, rows);
        }
        if let Err(ids) = result {
            self.stats.propagation_conflicts += 1;
            if let Some(side) = t.source
                && (self.stats.numeric_attempts < 512
                    || self.stats.propagation_conflicts.is_multiple_of(16))
            {
                self.stats.numeric_attempts += 1;
                if let Some(c) = self.csr.as_ref().and_then(|csr| t.resolve(csr, side)) {
                    self.accept(Arc::new(c));
                }
            }
            let before = self.count();
            let (clause, levels) = t.uip(ids);
            self.learn(p, clause, levels);
            self.stats.uip_clauses += self.count() - before;
            return false;
        }
        if input < t.events.len() {
            self.deductions += t.events.len() - input;
            for (i, e) in t.events.iter().enumerate().skip(input) {
                let j = e.lit.0 / 2;
                if t.id(2 * j).max(t.id(2 * j + 1)) == Some(i) {
                    b.push((j, t.get(2 * j), -t.get(2 * j + 1)));
                }
            }
        }
        true
    }
}
struct Decision {
    change: BoxChange,
    original: (f64, f64),
    end: usize,
}

/// Only successful decisions can survive a node change. Inferences and
/// partial contradictory decisions always roll back, including their
/// links to previous bounds on the same signed column.
#[derive(Default)]
struct TrailCache {
    columns: usize,
    path: Vec<Decision>,
    events: Vec<Event>,
    dense: Vec<usize>,
    current: HashMap<usize, usize>,
    dirty: VecDeque<usize>,
    activity: HashMap<usize, (Activity, bool)>,
}

impl Clone for TrailCache {
    fn clone(&self) -> Self {
        // A worker starts its own trail. It inherits clauses separately.
        Self::default()
    }
}

struct Trail<'a> {
    path: Vec<Decision>,
    p: &'a LpProblem,
    source: Option<usize>,
    events: Vec<Event>,
    dense: Vec<usize>,
    current: HashMap<usize, usize>,
    dirty: VecDeque<usize>,
    activity: HashMap<usize, (Activity, bool)>,
}
type Conflict = Result<(), Vec<usize>>;
impl<'a> Trail<'a> {
    fn resume(p: &'a LpProblem, mut cache: TrailCache, b: &[BoxChange]) -> Self {
        if p.num_cols != cache.columns {
            cache = TrailCache::default();
            if p.num_cols <= 16384 {
                cache.dense.resize(2 * p.num_cols, usize::MAX);
            }
        }
        let shared = cache
            .path
            .iter()
            .zip(b)
            .take_while(|(prior, change)| {
                let j = prior.change.0;
                prior.change == **change && prior.original == (p.col_lower[j], p.col_upper[j])
            })
            .count();
        cache.path.truncate(shared);
        let mut t = Self {
            p,
            source: None,
            path: cache.path,
            events: cache.events,
            dense: cache.dense,
            current: cache.current,
            dirty: cache.dirty,
            activity: cache.activity,
        };
        t.rollback();
        t
    }

    fn rollback(&mut self) {
        let end = self.path.last().map_or(0, |mark| mark.end);
        for event in self.events.drain(end..).rev() {
            let s = event.lit.0;
            if !self.dense.is_empty() {
                self.dense[s] = event.previous.unwrap_or(usize::MAX);
            } else if let Some(old) = event.previous {
                self.current.insert(s, old);
            } else {
                self.current.remove(&s);
            }
        }
    }

    fn save(mut self) -> TrailCache {
        self.rollback();
        // Replay retained literals through the current watches and rows.
        // New learned constraints can change the closure of the same path.
        self.dirty.clear();
        self.activity.clear();
        TrailCache {
            columns: self.p.num_cols,
            path: self.path,
            events: self.events,
            dense: self.dense,
            current: self.current,
            dirty: self.dirty,
            activity: self.activity,
        }
    }

    fn id(&self, s: usize) -> Option<usize> {
        if self.dense.is_empty() {
            self.current.get(&s).copied()
        } else {
            let i = self.dense[s];
            (i != usize::MAX).then_some(i)
        }
    }
    fn get(&self, s: usize) -> f64 {
        self.id(s).map_or_else(
            || {
                if s % 2 == 0 {
                    self.p.col_lower[s / 2]
                } else {
                    -self.p.col_upper[s / 2]
                }
            },
            |i| self.events[i].lit.1,
        )
    }
    fn push(&mut self, (s, v): Lit, level: usize, reason: Option<Vec<usize>>) -> Conflict {
        if v <= self.get(s) || v.is_nan() {
            return Ok(());
        }
        let i = self.events.len();
        self.events.push(Event {
            previous: self.id(s),
            lit: (s, v),
            level,
            reason,
            old: self.get(s),
            side: self.source,
        });
        if self.dense.is_empty() {
            self.current.insert(s, i);
        } else {
            self.dense[s] = i;
        }
        if v > -self.get(s ^ 1) {
            let mut c = vec![i];
            c.extend(self.id(s ^ 1));
            return Err(c);
        }
        Ok(())
    }
    fn infer(&mut self, l: Lit, r: Vec<usize>) -> Conflict {
        let depth = r.iter().map(|&i| self.events[i].level).max().unwrap_or(0);
        self.push(l, depth, Some(r))
    }
    // Resolve the latest implication at the highest decision level until
    // exactly one predecessor at that level remains. Never resolve a decision.
    fn uip(&self, mut ids: Vec<usize>) -> (Clause, usize) {
        loop {
            ids.sort_unstable();
            ids.dedup();
            let level = ids.iter().map(|&i| self.events[i].level).max().unwrap_or(0);
            let mut same = ids
                .iter()
                .rev()
                .copied()
                .filter(|&i| self.events[i].level == level);
            let Some(i) = same.next() else { break };
            if same.next().is_none() {
                break;
            }
            let Some(r) = &self.events[i].reason else {
                break;
            };
            ids.retain(|&k| k != i);
            ids.extend_from_slice(r);
        }
        // Full recursive self-subsuming clause minimization (MiniSat / Sörensson–Biere):
        // drop any literal whose entire reason ancestor chain is implied by the
        // other members of `ids` (or root-level 0 deductions).
        let mut level_mask: u64 = 0;
        for &i in &ids {
            let lv = self.events[i].level;
            if lv > 0 {
                level_mask |= 1u64 << (lv & 63);
            }
        }
        // 0 = unknown, 1 = keep, 2 = redundant
        let mut mark = vec![0u8; self.events.len()];
        for &i in &ids {
            mark[i] = 1;
        }
        let mut stack: Vec<usize> = Vec::new();
        let mut visited: Vec<usize> = Vec::new();
        let mut is_redundant = |start: usize| -> bool {
            let Some(root_r) = &self.events[start].reason else {
                return false;
            };
            if root_r.is_empty() {
                return true;
            }
            stack.clear();
            visited.clear();
            for &k in root_r {
                stack.push(k);
            }
            while let Some(cur) = stack.pop() {
                let m = mark[cur];
                if m == 1 || m == 2 {
                    continue;
                }
                let ev = &self.events[cur];
                if ev.level == 0 {
                    mark[cur] = 2;
                    visited.push(cur);
                    continue;
                }
                // If this ancestor sits at a decision level absent from `ids`,
                // its decision cannot be absorbed by `ids` -> abort immediately.
                if (level_mask & (1u64 << (ev.level & 63))) == 0 {
                    for v in visited.drain(..) {
                        mark[v] = 0;
                    }
                    return false;
                }
                let Some(r) = &ev.reason else {
                    // Unabsorbed decision not in `ids`.
                    for v in visited.drain(..) {
                        mark[v] = 0;
                    }
                    return false;
                };
                mark[cur] = 2;
                visited.push(cur);
                for &k in r {
                    if k < cur && mark[k] == 0 {
                        stack.push(k);
                    }
                }
            }
            mark[start] = 2;
            true
        };

        let mut levels = Vec::new();
        let mut clause = Vec::new();
        for &i in &ids {
            if is_redundant(i) {
                continue;
            }
            let e = &self.events[i];
            levels.push(e.level);
            clause.push(e.lit);
        }
        levels.sort_unstable();
        levels.dedup();
        (clause, levels.len())
    }
    fn watch(&mut self, d: &mut Domain, s: usize) -> Conflict {
        let Some(mut list) = d.watches.take(s) else {
            return Ok(());
        };
        let mut k = 0;
        while k < list.len() {
            let id = list[k];
            let c = &mut d.db[id];
            if c[0].0 != s {
                c.swap(0, 1)
            }
            if self.get(s) < c[0].1 {
                k += 1;
                continue;
            }
            if let Some(i) = (2..c.len()).find(|&i| self.get(c[i].0) < c[i].1) {
                c.swap(0, i);
                list.swap_remove(k);
                d.watches.list(c[0].0).push(id);
                continue;
            }
            d.clauses.hit(id);
            let (other, v) = c[1];
            let r = c
                .iter()
                .enumerate()
                .filter(|(i, _)| *i != 1)
                .filter_map(|(_, l)| self.id(l.0))
                .collect();
            if let Err(ids) = self.infer((other ^ 1, 1. - v), r) {
                *d.watches.list(s) = list;
                return Err(ids);
            }
            k += 1;
        }
        if !list.is_empty() {
            *d.watches.list(s) = list;
        }
        Ok(())
    }
    fn run(&mut self, d: &mut Domain, rows: bool) -> Conflict {
        let mut k = 0;
        let mut budget: usize = if !rows {
            0
        } else if d.visits > 250_000 && d.deductions * 5000 < d.visits {
            4000
        } else {
            32000
        };
        let csr = d.csr.clone();
        let mut numeric_budget = 2048;
        loop {
            while k < self.events.len() {
                let s = self.events[k].lit.0;
                k += 1;
                self.watch(d, s)?;
                if !d.numeric.is_empty() && numeric_budget > 0 {
                    self.propagate_numeric(d, s, &mut numeric_budget)?;
                }
                if csr.is_some() && budget > 0 {
                    let e = &self.events[k - 1];
                    let (is, a) = self.p.a_matrix.col_slice(s / 2);
                    for (&i, &c) in is.iter().zip(a) {
                        if c == 0. {
                            continue;
                        }
                        let side = 2 * i + ((s % 2) ^ usize::from(c < 0.));
                        if !(if side % 2 == 0 {
                            self.p.row_upper[i]
                        } else {
                            self.p.row_lower[i]
                        })
                        .is_finite()
                        {
                            continue;
                        }
                        let (value, queued) = self
                            .activity
                            .entry(side)
                            .or_insert((d.baseline[side], false));
                        value.change(c.abs(), e.old, e.lit.1);
                        if !std::mem::replace(queued, true) {
                            self.dirty.push_back(side)
                        }
                    }
                }
            }
            if budget == 0 {
                break;
            }
            let Some(side) = self.dirty.pop_front() else {
                break;
            };
            let i = side / 2;
            let (activity, queued) = self.activity.get_mut(&side).unwrap();
            *queued = false;
            let activity = *activity;
            if activity.infinite > 1 || !activity.min.is_finite() {
                continue;
            }
            let (cols, a) = csr.as_ref().unwrap().row_slice(i);
            d.visits += a.len();
            budget = budget.saturating_sub(a.len());
            if a.len() > 512 || cols.windows(2).any(|w| w[0] >= w[1]) {
                continue;
            }
            let (sign, rhs) = if side % 2 == 0 {
                (1., self.p.row_upper[i])
            } else {
                (-1., -self.p.row_lower[i])
            };
            self.source = Some(side);
            self.row(cols, a, sign, (rhs + 1e-7).next_up(), activity)?;
            self.source = None;
        }
        Ok(())
    }
    // Accumulate one outward-rounded minimum per dirty side. Exclude a
    // term by subtracting an upper enclosure. The opposite bound is the
    // only one changed in this pass, keeping the minimum and reasons valid.
    fn row(
        &mut self,
        js: &[usize],
        a: &[f64],
        sign: f64,
        rhs: f64,
        activity: Activity,
    ) -> Conflict {
        let min = activity.min;
        let side = |k: usize| 2 * js[k] + usize::from(sign * a[k] < 0.);
        let reason = |t: &Self, skip: usize| {
            (0..a.len())
                .filter(|&k| k != skip)
                .filter_map(|k| t.id(side(k)))
                .collect()
        };
        if activity.infinite == 0 && min > rhs {
            return Err(reason(self, usize::MAX));
        }
        for k in 0..a.len() {
            if (activity.infinite > 0 && self.get(side(k)).is_finite()) || a[k] == 0. {
                continue;
            }
            let s = side(k);
            let c = a[k].abs();
            let other = if activity.infinite > 0 {
                min
            } else {
                (-c).mul_add(self.get(s), min).next_down()
            };
            let mut v = ((other - rhs).next_down() / c).next_down();
            if !v.is_finite() || v.abs() > 1e14 {
                continue;
            }
            let integer = self.p.integrality[js[k]] != Integrality::Continuous;
            if integer {
                v = v.ceil()
            }
            if v > self.get(s ^ 1) + if integer { 0. } else { 1e-6 * v.abs().max(1.) } {
                self.infer((s ^ 1, v), reason(self, k))?;
            }
        }
        Ok(())
    }
}

// A numeric reason references a global row side. Locally assumed bounds
// choose pivots and orientations but are never substituted as global facts.
impl Domain {
    pub(super) fn export_rows(&self, n: usize) -> Vec<Arc<Cut>> {
        self.numeric
            .iter()
            .skip(self.proofs.since(n))
            .take(8)
            .cloned()
            .collect()
    }

    pub(super) fn accept(&mut self, row: Arc<Cut>) {
        if row.indices.len() > 48
            || self.numeric.iter().any(|r| {
                r.rhs == row.rhs && r.indices == row.indices && r.coefficients == row.coefficients
            })
        {
            return;
        }
        let retired = self.proofs.collect(&mut self.numeric, ROW_LIMIT);
        if retired > 0 {
            self.stats.numeric_retired += retired;
            self.links.clear();
            for (id, c) in self.numeric.iter().enumerate() {
                for (&j, &a) in c.indices.iter().zip(&c.coefficients) {
                    self.links
                        .entry(2 * j + usize::from(a < 0.))
                        .or_default()
                        .push(id);
                }
            }
        }
        self.proofs.push(row.indices.len(), row.indices.len());
        let id = self.numeric.len();
        for (&j, &a) in row.indices.iter().zip(&row.coefficients) {
            let s = 2 * j + usize::from(a < 0.);
            self.links.entry(s).or_default().push(id);
        }
        self.numeric.push(row);
        self.stats.numeric_learned += 1;
    }
    /// Only global exact combinations enter the numeric store. Score
    /// them at this relaxation, and let the ordinary cut selector and
    /// duplicate filter decide which ones should enter the LP.
    pub(super) fn separate(&mut self, x: &[f64], cuts: &mut Vec<Cut>) {
        let mut violated = Vec::new();
        for (id, row) in self.numeric.iter().enumerate() {
            let score = row.normalized_efficacy(x);
            if score.is_finite() && score > 1e-6 {
                violated.push((score, id));
            }
        }
        violated.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
        for (score, id) in violated.into_iter().take(8) {
            self.proofs.hit(id);
            let mut c = (*self.numeric[id]).clone();
            c.efficacy = score;
            cuts.push(c);
            self.stats.numeric_candidates += 1;
        }
    }

    pub(super) fn numeric_count(&self) -> usize {
        self.proofs.count()
    }

    // An LP ray is a hint. Rebuild the signed combination on original
    // rows only, with no local box, cuts, or objective cutoff in the proof.
    pub(super) fn ray(&mut self, p: &LpProblem, y: &[f64], bounds: &[BoxChange]) {
        if y.len() != p.num_rows || self.csr.is_none() {
            return;
        }
        let mut sides = Vec::new();
        let mut peak = 0f64;
        for (i, &v) in y.iter().enumerate() {
            if !v.is_finite() {
                return;
            }
            if v != 0. {
                peak = peak.max(v.abs());
                sides.push((2 * i + usize::from(v > 0.), v.abs()));
                if sides.len() > 64 {
                    return;
                }
            }
        }
        if peak == 0. {
            return;
        }
        let weights = sides.into_iter().filter_map(|(i, v)| {
            let w = (v / peak * 65536.).round() as i128;
            (w > 0).then_some((i, w))
        });
        // The persistent propagation index contains only original rows.
        // Use an augmented view for a Farkas combination involving cuts.
        let cached = self.csr.as_ref().unwrap();
        let augmented;
        let csr = if cached.nrows == p.num_rows {
            &**cached
        } else {
            augmented = p.a_matrix.to_csr();
            &augmented
        };
        let Some(row) = Row::aggregate(p, csr, weights) else {
            return;
        };
        if row.terms.len() > 48 {
            return;
        }
        let endpoint = |j: usize, a: i128| {
            let mut v = if a > 0 {
                p.col_lower[j]
            } else {
                p.col_upper[j]
            };
            for &(k, l, h) in bounds {
                if k == j {
                    v = if a > 0 { v.max(l) } else { v.min(h) };
                }
            }
            v
        };
        let mut best = None;
        let mut score = 0.;
        let mut consider = |r: &Row| {
            if let Some(c) = r.cut() {
                let min = c
                    .indices
                    .iter()
                    .zip(&c.coefficients)
                    .fold(0f64, |acc, (&j, &a)| {
                        a.mul_add(endpoint(j, a as i128), acc).next_down()
                    });
                let quality = (min - c.rhs) / c.norm();
                if quality.is_finite() && quality > score + 1e-7 {
                    score = quality;
                    best = Some(c);
                }
            }
        };
        consider(&row);
        for (&j, &a) in row
            .terms
            .iter()
            .filter(|(j, _)| p.integrality[**j] != Integrality::Continuous)
            .take(4)
        {
            if let Some(c) = row.mir(p, a.abs(), |k, v| {
                if k == j {
                    return a < 0;
                }
                let z = endpoint(k, v);
                p.col_upper[k] - z < z - p.col_lower[k]
            }) {
                consider(&c)
            }
        }
        if let Some(c) = best {
            let norm = c.norm();
            for (&j, &a) in c.indices.iter().zip(&c.coefficients) {
                if p.integrality[j] != Integrality::Continuous {
                    *self.ray_pressure.entry(j).or_default() += a / norm;
                }
            }
            self.accept(Arc::new(c));
        }
    }
}

impl Trail<'_> {
    // Separate from the box immediately BEFORE the pivot implication.
    // The pre-inference trail prefix is reconstructed only on conflicts.
    fn separates(&self, row: &Row, end: usize) -> bool {
        let mut min = 0f64;
        for (&j, &a) in &row.terms {
            let slot = 2 * j + usize::from(a < 0);
            let z = self.events[..end]
                .iter()
                .rev()
                .find(|e| e.lit.0 == slot)
                .map(|e| e.lit.1)
                .unwrap_or_else(|| {
                    if a > 0 {
                        self.p.col_lower[j]
                    } else {
                        -self.p.col_upper[j]
                    }
                });
            min = (a.abs() as f64).mul_add(z, min).next_down();
        }
        min.is_finite() && min > row.rhs as f64 + 1e-7
    }

    fn resolve(&self, csr: &xepa_core::CsrMatrix, side: usize) -> Option<Cut> {
        if self.events.len() > 512 {
            return None;
        }
        let mut conflict = Row::aggregate(self.p, csr, [(side, 1)])?;
        let mut end = self.events.len();
        let mut best = None;
        for _ in 0..8 {
            let Some((id, e)) = self.events[..end].iter().enumerate().rev().find(|(_, e)| {
                e.side.is_some()
                    && conflict
                        .terms
                        .get(&(e.lit.0 / 2))
                        .is_some_and(|&a| (a < 0) == (e.lit.0 % 2 == 1))
            }) else {
                break;
            };
            let pivot = e.lit.0 / 2;
            let Some(reason) = Row::aggregate(self.p, csr, [(e.side.unwrap(), 1)]) else {
                break;
            };
            let Some(&coeff) = reason.terms.get(&pivot) else {
                break;
            };
            // Complement integral terms fixed at the opposing endpoint.
            // Try the unrounded reason when MIR cannot preserve separation.
            let mir = (self.p.integrality[pivot] != Integrality::Continuous)
                .then(|| {
                    reason.mir(self.p, coeff.abs(), |j, a| {
                        if j == pivot || self.p.integrality[j] == Integrality::Continuous {
                            return a < 0;
                        }
                        if a > 0 {
                            self.get(2 * j) >= self.p.col_upper[j]
                        } else {
                            -self.get(2 * j + 1) > self.p.col_lower[j]
                        }
                    })
                })
                .flatten();
            let combine = |r: &Row| {
                let c = conflict.resolve(r, pivot)?;
                if c.terms.len() > 48 || !self.separates(&c, id) {
                    return None;
                }
                // Saturating a binary resolvent can reduce the size of
                // the next elimination. Recheck fractional separation.
                Some(
                    c.binary_divide(self.p, 1, |_, _| false)
                        .or_else(|| c.integer_divide(self.p, 1, |_, _| false))
                        .filter(|s| self.separates(s, id))
                        .unwrap_or(c),
                )
            };
            let Some(next) = mir
                .as_ref()
                .and_then(combine)
                .or_else(|| {
                    // Remove non-divisible literals that could still satisfy
                    // the covering inequality, never the resolution pivot.
                    let d = coeff.abs();
                    if d == 0 {
                        return None;
                    }
                    let weaken = |j: usize, a: i128| {
                        j != pivot
                            && a % d != 0
                            && if a > 0 {
                                self.get(2 * j) < self.p.col_upper[j]
                            } else {
                                self.get(2 * j + 1) < -self.p.col_lower[j]
                            }
                    };
                    reason
                        .binary_divide(self.p, d, weaken)
                        .or_else(|| reason.integer_divide(self.p, d, weaken))
                        .as_ref()
                        .and_then(combine)
                })
                .or_else(|| combine(&reason))
            else {
                break;
            };
            best = next.cut().or(best);
            conflict = next;
            end = id;
        }
        best
    }

    fn propagate_numeric(&mut self, d: &mut Domain, s: usize, remaining: &mut usize) -> Conflict {
        let Some(ids) = d.links.get(&s) else {
            return Ok(());
        };
        for &id in ids {
            let c = &d.numeric[id];
            if *remaining < c.indices.len() {
                break;
            }
            *remaining -= c.indices.len();
            let mut activity = Activity::default();
            for (&j, &a) in c.indices.iter().zip(&c.coefficients) {
                activity.add(a.abs(), self.get(2 * j + usize::from(a < 0.)));
            }
            if activity.infinite > 1 || !activity.min.is_finite() {
                continue;
            }
            let before = self.events.len();
            let result = self.row(
                &c.indices,
                &c.coefficients,
                1.,
                (c.rhs + 1e-7).next_up(),
                activity,
            );
            if result.is_err() || self.events.len() > before {
                d.proofs.hit(id);
                d.stats.numeric_hits += 1;
            }
            result?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn model() -> LpProblem {
        LpProblem::from_parsed_mps(&xepa_core::mps::parse_mps_str(
        "NAME t\nROWS\n N z\n L a\n L b\n L c\nCOLUMNS\n x a 1 b 1\n y a -1 c 1\n w b -1 c 1\n z1 z 1\nRHS\n r c 1\nBOUNDS\n BV p x\n BV p y\n BV p w\n BV p z1\nENDATA\n").unwrap())
    }
    #[test]
    fn resolves_to_one_uip_and_replays_on_sibling() {
        let p = model();
        let mut d = Domain::default();
        d.init(&p);
        assert!(!d.propagate(&p, &mut vec![(3, 1., 1.), (0, 1., 1.)]));
        assert_eq!(d.db, vec![vec![(0, 1.)]]);
        let mut b = vec![(3, 0., 0.)];
        assert!(d.propagate(&p, &mut b));
        assert!(b.contains(&(0, 0., 0.)));
    }

    #[test]
    fn recursive_clause_minimization_drops_transitive_ancestors() {
        // Chain of binary implications:
        // Level 1: decide x0 = 1 (event 0) -> implies x1 = 1 (event 1, reason [0])
        //                                  -> implies x2 = 1 (event 2, reason [1])
        // Level 2: decide x3 = 1 (event 3), conflict clause contains [event 0, event 2, event 3]
        // 1-hop check wouldn't drop event 2 because its direct reason [1] is not in ids;
        // recursive minimization follows 2 -> 1 -> 0 (in ids) and drops event 2!
        let p = model();
        let mut t = Trail::resume(&p, TrailCache::default(), &[]);
        t.events = vec![
            Event {
                previous: None,
                lit: (0, 1.0),
                old: 0.0,
                side: None,
                level: 1,
                reason: None,
            },
            Event {
                previous: None,
                lit: (2, 1.0),
                old: 0.0,
                side: None,
                level: 1,
                reason: Some(vec![0]),
            },
            Event {
                previous: None,
                lit: (4, 1.0),
                old: 0.0,
                side: None,
                level: 1,
                reason: Some(vec![1]),
            },
            Event {
                previous: None,
                lit: (6, 1.0),
                old: 0.0,
                side: None,
                level: 2,
                reason: None,
            },
        ];
        let (clause, lbd) = t.uip(vec![0, 2, 3]);
        assert_eq!(clause, vec![(0, 1.0), (6, 1.0)]);
        assert_eq!(lbd, 2);
    }
    #[test]
    fn siblings_undo_repeated_sides_and_replay_new_clauses() {
        for n in [4, 20_000] {
            let mut p = model();
            p.num_cols = n;
            p.col_lower.resize(n, 0.);
            p.col_upper.resize(n, 1.);
            p.integrality.resize(n, Integrality::Binary);
            p.a_matrix = xepa_core::CscMatrix::empty(0, n);
            p.num_rows = 0;
            p.row_lower.clear();
            p.row_upper.clear();
            p.cost.resize(n, 0.);
            let j = n - 1;
            let mut d = Domain::default();
            let prefix = (j, 0.25, 1.);
            assert!(d.closure(&p, &mut vec![prefix, (j, 1., 1.)], false));
            let storage = d.cache.events.as_ptr();
            assert!(!d.closure(&p, &mut vec![prefix, (j, 1., 1.), (j, 0., 0.)], false));
            assert_eq!(d.cache.path.len(), 2);
            assert!(d.closure(&p, &mut vec![prefix, (j, 0., 0.75)], false));
            assert_eq!(d.cache.events.as_ptr(), storage);
            assert_eq!(d.cache.events[0].lit, (2 * j, 0.25));
            assert_eq!(d.cache.events[1].lit, (2 * j + 1, -0.75));
            let mut child = vec![(j, 1., 1.)];
            assert!(d.closure(&p, &mut child, false));
            d.add(&p, vec![(2 * j, 1.), (0, 1.)]);
            assert!(d.closure(&p, &mut child, false));
            assert!(child.contains(&(0, 0., 0.)));
            assert_eq!(d.cache.events.len(), 1);
            assert!(d.clone().cache.events.is_empty());
            p.col_upper[j] = 0.;
            assert!(!d.closure(&p, &mut vec![(j, 1., 1.)], false));
            assert!(d.cache.events.is_empty());
        }
    }

    #[test]
    fn incremental_trail_matches_fresh_closure_across_tree_jumps() {
        let p = model();
        let mut domain = Domain::default();
        domain.init(&p);
        let mut path = Vec::new();
        let mut rng = 35_u64;
        for step in 0..10_000 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            if step % 3 == 0 || path.len() >= 12 {
                path.truncate((rng >> 32) as usize % (path.len() + 1));
            }
            let j = (rng >> 17) as usize % p.num_cols;
            let v = ((rng >> 24) & 1) as f64;
            path.push((j, v, v));
            // Start the reference with identical watches and learned rows,
            // but without the decision path or any retained events.
            let mut reference = domain.clone();
            let (mut a, mut b) = (path.clone(), path.clone());
            let rows = step % 5 != 0;
            let ok = domain.closure(&p, &mut a, rows);
            assert_eq!(ok, reference.closure(&p, &mut b, rows), "step {step}");
            assert_eq!(a, b, "step {step}");
            assert_eq!(domain.db, reference.db, "step {step}");
            assert_eq!(domain.numeric.len(), reference.numeric.len(), "step {step}");
            if !ok {
                path.pop();
            }
        }
    }

    #[test]
    fn collection_rebuilds_unit_and_moved_watches_and_preserves_cursors() {
        let p = model();
        let mut d = Domain::default();
        d.add(&p, vec![(0, 1.)]);
        d.add(&p, vec![(0, 1.), (2, 1.), (4, 1.)]);
        d.add(&p, vec![(0, 1.), (4, 1.), (6, 1.)]);
        d.add(&p, vec![(2, 1.), (4, 1.)]);
        let cursor = d.count();
        d.collect_clauses(4);
        assert_eq!(d.stats.clauses_retired, 1);
        assert!(d.export(cursor).is_empty());
        let mut bounds = vec![(1, 1., 1.)];
        assert!(d.closure(&p, &mut bounds, false));
        assert!(bounds.contains(&(0, 0., 0.)));
        assert!(bounds.contains(&(2, 0., 0.)));
        d.add(&p, vec![(6, 1.)]);
        assert_eq!(d.export(cursor), [vec![(6, 1.)]]);
    }

    #[test]
    fn watches_move_and_survive_resets() {
        let p = model();
        let mut d = Domain::default();
        d.add(&p, vec![(2, 1.), (4, 1.), (7, 0.)]);
        for i in 0..9 {
            let mut b = vec![(1, 1., 1.), (2, 1., 1.), (3, 0., 0.)];
            let j = b.remove(i % 3).0;
            assert!(d.propagate(&p, &mut b));
            assert!(b.contains(&(j, f64::from(j == 3), f64::from(j == 3))));
            assert!(!d.propagate(&p, &mut vec![(1, 1., 1.), (2, 1., 1.), (3, 0., 0.)]));
        }
    }
    #[test]
    fn signed_activity_preserves_every_completion() {
        let mut p = model();
        for seed in 0..100usize {
            for (k, v) in p.a_matrix.values.iter_mut().enumerate() {
                *v = ((seed * 31 + k * 17 + k * seed) % 9) as f64 - 4.;
            }
            p.row_lower = vec![-2.; 3];
            p.row_upper = vec![1.; 3];
            let mut d = Domain::default();
            d.init(&p);
            for mask in 0..16 {
                let x: Vec<f64> = (0..4).map(|i| ((mask >> i) & 1) as f64).collect();
                let mut b = vec![(0, x[0], x[0]), (1, x[1], x[1])];
                let ok = d.propagate(&p, &mut b);
                if is_integer_feasible(&p, &x) {
                    assert!(ok && b.iter().all(|&(j, l, u)| l <= x[j] && x[j] <= u));
                }
            }
        }
    }
    #[test]
    fn numeric_reason_rounds_cancels_and_propagates_without_clauses() {
        let p=LpProblem::from_owned_mps(xepa_core::mps::parse_mps_str(
            "NAME m\nROWS\n N obj\n L r\n L s\nCOLUMNS\n x r 2\n y r -3 s 1\n w s 1\nRHS\n b s 1\nBOUNDS\n BV b x\n BV b y\n BV b w\nENDATA\n").unwrap());
        let mut d = Domain::default();
        d.init(&p);
        assert!(!d.propagate(&p, &mut vec![(0, 1., 1.), (2, 1., 1.)]));
        assert_eq!(d.numeric.len(), 1);
        let c = &d.numeric[0];
        assert_eq!(c.indices, vec![0, 2]);
        assert_eq!(c.coefficients, vec![1., 1.]);
        assert_eq!(c.rhs, 1.);
        let mut replay = Domain::default();
        replay.accept(c.clone());
        let mut b = vec![(2, 1., 1.)];
        assert!(replay.propagate(&p, &mut b));
        assert!(b.contains(&(0, 0., 0.)));
        assert_eq!(replay.stats.numeric_hits, 1);
        for mask in 0..8 {
            let x: Vec<_> = (0..3).map(|j| ((mask >> j) & 1) as f64).collect();
            if is_integer_feasible(&p, &x) {
                assert!(c.is_satisfied_by(&x));
            }
        }
    }

    #[test]
    fn ray_reconstruction_ignores_cut_rows_and_local_bounds_in_the_proof() {
        let p = model();
        let mut d = Domain::default();
        d.init(&p);
        let b = [(0, 1., 1.)];
        for y in [&[1., 1., 1., -1.][..], &[1., 1., 1.], &[f64::NAN, 0., 0.]] {
            d.ray(&p, y, &b);
        }
        assert!(d.numeric.is_empty());
        assert!(d.ray_pressure.is_empty());
        d.ray(&p, &[-1., -1., -1.], &b);
        assert_eq!(d.numeric.len(), 1);
        let c = &d.numeric[0];
        assert!(d.ray_pressure[&0] > 0.);
        assert!(c.is_violated_by(&[1., 0., 0., 0.]));
        assert!(c.is_satisfied_by(&[0., 1., 0., 1.]));
        let mut cuts = Vec::new();
        d.separate(&[0., 1., 0., 1.], &mut cuts);
        assert!(cuts.is_empty());
        d.separate(&[1., 0., 0., 0.], &mut cuts);
        assert_eq!(cuts.len(), 1);
        assert!(cuts[0].efficacy > 0.);
    }
    #[test]
    fn learned_rows_hold_at_both_ends_of_mixed_sibling_domains() {
        let mut state = 87u64;
        let mut draw = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((state >> 32) % 13) as f64 - 6.
        };
        let mut total = 0;
        let mut ray_rows = 0;
        for seed in 0..512 {
            let mut p = model();
            p.integrality[3] = Integrality::Continuous;
            let v: Vec<_> = (0..12).map(|_| draw()).collect();
            let is: Vec<_> = (0..12).map(|i| i / 4).collect();
            let js: Vec<_> = (0..12).map(|i| i % 4).collect();
            p.a_matrix = xepa_core::CscMatrix::from_coo(&is, &js, &v, 3, 4);
            p.row_lower = (0..3).map(|_| -draw().abs()).collect();
            p.row_upper = (0..3).map(|_| draw().abs()).collect();
            let mut feasible = vec![];
            let mut d = Domain::default();
            d.init(&p);
            for mask in 0..8 {
                let mut x = [
                    (mask & 1) as f64,
                    ((mask >> 1) & 1) as f64,
                    (mask >> 2) as f64,
                    0.,
                ];
                let mut bounds: Vec<_> = (0..3).map(|j| (j, x[j], x[j])).collect();
                let (mut lo, mut hi) = (0f64, 1f64);
                for i in 0..3 {
                    let a: f64 = (0..3).map(|j| v[i * 4 + j] * x[j]).sum();
                    let c = v[i * 4 + 3];
                    if c == 0. {
                        if a < p.row_lower[i] || a > p.row_upper[i] {
                            lo = 2.;
                        }
                    } else {
                        let l = (p.row_lower[i] - a) / c;
                        let u = (p.row_upper[i] - a) / c;
                        lo = lo.max(l.min(u));
                        hi = hi.min(l.max(u));
                    }
                }
                let ok = d.closure(&p, &mut bounds, true);
                if lo <= hi {
                    assert!(ok, "seed {seed} mask {mask}");
                    for t in [lo, hi] {
                        x[3] = t;
                        assert!(
                            bounds
                                .iter()
                                .all(|&(j, l, h)| x[j] >= l - 1e-9 && x[j] <= h + 1e-9)
                        );
                        feasible.push(x);
                    }
                }
                // Even an arbitrary invalid or wrong-sign ray may never
                // manufacture a row that excludes a feasible sibling.
                let old = d.numeric_count();
                for _ in 0..6 {
                    d.ray(&p, &[draw(), draw(), draw()], &bounds);
                }
                ray_rows += d.numeric_count() - old;
            }
            total += d.numeric_count();
            for c in d.numeric {
                assert!(
                    feasible.iter().all(|x| c.is_satisfied_by(x)),
                    "seed {seed} {c:?}"
                );
            }
        }
        assert!(
            ray_rows > 50 && total > ray_rows,
            "rows {total}, ray rows {ray_rows}"
        );
    }
}
