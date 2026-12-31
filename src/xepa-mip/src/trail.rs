//! Primal search on a private, reversible copy of variable domains.
//! Inferences are approximate. Never use them to fix or prune a tree node.
use super::{Duration, Instant, Integrality, LpProblem, compute_objective, is_integer_feasible};
use xepa_core::CsrMatrix;

mod linked;

const EPS: f64 = 1e-7;

#[inline]
fn interrupted(end: Instant) -> bool {
    xepa_core::execution::cancelled() || Instant::now() >= end
}

type Range = (f64, f64);
struct Search<'a> {
    p: &'a LpProblem,
    a: &'a CsrMatrix,
    bounds: Vec<Range>,
    target: Vec<f64>,
    x: Vec<f64>,
    act: Vec<f64>,
    min: Vec<f64>,
    max: Vec<f64>,
    span: Vec<f64>,
    free: Vec<usize>,
    bad: Vec<usize>,
    pos: Vec<usize>,
    pending: Vec<usize>,
    queued: Vec<bool>,
    trail: Vec<(usize, Range)>,
    end: Instant,
    rng: u64,
    mode: usize,
}
fn term(c: f64, (l, u): Range) -> Range {
    if c > 0. {
        (c * l, c * u)
    } else {
        (c * u, c * l)
    }
}
impl Search<'_> {
    fn random(&mut self) -> usize {
        self.rng = self.rng.wrapping_mul(6364136223846793005).wrapping_add(1);
        (self.rng >> 32) as usize
    }
    fn mark(&mut self, i: usize) {
        let bad =
            self.act[i] < self.p.row_lower[i] - EPS || self.act[i] > self.p.row_upper[i] + EPS;
        let k = self.pos[i];
        if bad && k == usize::MAX {
            self.pos[i] = self.bad.len();
            self.bad.push(i);
        }
        if !bad && k != usize::MAX {
            self.bad.swap_remove(k);
            self.pos[i] = usize::MAX;
            if k < self.bad.len() {
                self.pos[self.bad[k]] = k;
            }
        }
    }
    // Each change trails one interval, updates extrema and projects the
    // target onto the new interval. Queue a row only if its slack is
    // small enough to force some coordinate of that row.
    fn change(&mut self, j: usize, b: Range, undo: bool) {
        let old = self.bounds[j];
        if !undo {
            self.trail.push((j, old));
        }
        self.bounds[j] = b;
        let v = self.target[j].clamp(b.0, b.1);
        let d = v - self.x[j];
        self.x[j] = v;
        let (rs, cs) = self.p.a_matrix.col_slice(j);
        for (&i, &c) in rs.iter().zip(cs) {
            let (l, u) = term(c, old);
            let (nl, nu) = term(c, b);
            self.min[i] += nl - l;
            self.max[i] += nu - u;
            if old.0 != old.1 && b.0 == b.1 {
                self.free[i] -= 1;
            }
            if old.0 == old.1 && b.0 != b.1 {
                self.free[i] += 1;
            }
            if d != 0. {
                self.act[i] += c * d;
                self.mark(i);
            }
            if !undo
                && !self.queued[i]
                && (self.p.row_upper[i] - self.min[i] < self.span[i]
                    || self.max[i] - self.p.row_lower[i] < self.span[i])
            {
                self.pending.push(i);
                self.queued[i] = true;
            }
        }
    }
    fn restore(&mut self, n: usize) {
        for i in self.pending.drain(..) {
            self.queued[i] = false;
        }
        while self.trail.len() > n {
            let (j, b) = self.trail.pop().unwrap();
            self.change(j, b, true);
        }
    }
    fn propagate(&mut self) -> bool {
        while let Some(i) = self.pending.pop() {
            self.queued[i] = false;
            if interrupted(self.end) || self.trail.len() > 3_000_000 {
                return false;
            }
            let up = self.p.row_upper[i] - self.min[i];
            let down = self.max[i] - self.p.row_lower[i];
            if up < -EPS || down < -EPS {
                return false;
            }
            if up.min(down) >= self.span[i] || self.free[i] == 0 {
                continue;
            }
            for k in self.a.row_ptrs[i]..self.a.row_ptrs[i + 1] {
                let j = self.a.col_indices[k];
                let c = self.a.values[k];
                let (l, u) = self.bounds[j];
                if l == u || c == 0. {
                    continue;
                }
                let (mut lo, mut hi) = if c > 0. {
                    (u - down / c, l + up / c)
                } else {
                    (u + up / c, l - down / c)
                };
                if self.p.integrality[j] != Integrality::Continuous {
                    lo = (lo - EPS).ceil();
                    hi = (hi + EPS).floor();
                }
                lo = l.max(lo);
                hi = u.min(hi);
                if lo > hi + EPS {
                    return false;
                }
                if hi < lo {
                    continue;
                }
                if lo > l + EPS || hi < u - EPS {
                    self.change(j, (lo, hi), false);
                }
            }
        }
        true
    }
    // Sample violated rows, favor the ones with few remaining
    // choices, and score each move by the violations it repairs.
    fn choose(&mut self) -> Option<(usize, f64)> {
        let idx = self.random() % self.bad.len();
        let mut row = self.bad[idx];
        for _ in 0..12 {
            let k = self.random() % self.bad.len();
            let i = self.bad[k];
            if self.free[i] < self.free[row] {
                row = i;
            }
        }
        let r = self.act[row].clamp(self.p.row_lower[row], self.p.row_upper[row]) - self.act[row];
        let len = self.a.row_ptrs[row + 1] - self.a.row_ptrs[row];
        if len == 0 {
            return None;
        }
        let mut score = f64::NEG_INFINITY;
        let mut chosen = None;
        let start = self.random() % len;
        for t in 0..len {
            if t % 256 == 0 && interrupted(self.end) {
                return None;
            }
            let k = self.a.row_ptrs[row] + (t + start) % len;
            let j = self.a.col_indices[k];
            let c = self.a.values[k];
            let (l, u) = self.bounds[j];
            if l == u || c == 0. {
                continue;
            }
            let mut v = self.x[j] + r / c;
            if self.p.integrality[j] != Integrality::Continuous {
                v = if v > self.x[j] {
                    (v - EPS).ceil()
                } else {
                    (v + EPS).floor()
                };
            }
            v = v.clamp(l, u);
            let d = v - self.x[j];
            if d == 0. {
                continue;
            }
            let (rs, cs) = self.p.a_matrix.col_slice(j);
            let mut gain = 0.;
            for (&i, &a) in rs.iter().zip(cs) {
                let old = self.act[i];
                let next = old + a * d;
                let err = |z: f64| {
                    (self.p.row_lower[i] - z)
                        .max(z - self.p.row_upper[i])
                        .max(0.)
                };
                gain += (err(old) - err(next)) / self.span[i].max(1.);
            }
            let noise = (self.random() % 1000) as f64 * 0.001;
            let quality = match self.mode % 4 {
                0 => gain + noise * 0.3,
                1 => noise,
                2 => gain / (rs.len() as f64).sqrt() + noise * 0.1,
                _ => gain + noise * 2. - (d * self.p.cost[j]).atan(),
            };
            if quality > score {
                score = quality;
                chosen = Some((j, v));
            }
            if t >= 256 && chosen.is_some() {
                break;
            }
        }
        chosen
    }

    // Force an improving coordinate and allow a short chain of other
    // variables to move. Ties allow movement on a flat objective face.
    fn improve(&mut self) -> Option<Vec<f64>> {
        if !self.bad.is_empty() {
            return None;
        }
        let p = self.p;
        let moves: Vec<_> = (0..p.num_cols)
            .filter(|&j| p.cost[j] != 0. && self.bounds[j].0 < self.bounds[j].1)
            .collect();
        if moves.is_empty() {
            return None;
        }
        let mut changed = vec![false; p.num_cols];
        let cost = compute_objective(p, &self.x);
        let mut better = false;
        let mut last = 0;
        // Do not spend most of the budget sampling variables already
        // at their favorable bound. Refresh the list periodically since
        // a successful chain can change many more coordinates than its seed.
        let mut active = Vec::new();
        let mut cumulative = Vec::new();
        let mode = self.mode;
        // A short uniform sweep diversifies the starting point before
        // focusing on coordinates with the largest remaining gains.
        let uniform = mode < 100;
        let stale = if uniform { 4000 } else { 12000 };

        for step in 0..if uniform { 40000 } else { 200000 } {
            if interrupted(self.end) || step > last + stale {
                break;
            }
            let j = if uniform {
                moves[self.random() % moves.len()]
            } else {
                if step % (moves.len() / 32).clamp(128, 2048) == 0 {
                    active.clear();
                    cumulative.clear();
                    let mut weight = 0.;
                    for &j in &moves {
                        let (l, u) = self.bounds[j];
                        let best = if p.cost[j] > 0. { l } else { u };
                        let gain = (self.x[j] - best) * p.cost[j];
                        if gain > 1e-9 && gain.is_finite() {
                            active.push(j);
                            weight += match mode {
                                100 => 1.,
                                101 => gain.sqrt(),
                                102 => gain,
                                _ => {
                                    gain.sqrt()
                                        / (p.a_matrix.col_ptrs[j + 1] - p.a_matrix.col_ptrs[j])
                                            .max(1) as f64
                                }
                            };
                            cumulative.push(weight);
                        }
                    }
                    if active.is_empty() || !weight.is_finite() {
                        break;
                    }
                }
                let x = (self.random() as f64 / 4294967296.) * cumulative.last().unwrap();
                let k = cumulative
                    .partition_point(|&v| v <= x)
                    .min(active.len() - 1);
                active[k]
            };
            let (l, u) = self.bounds[j];
            let goal = if p.cost[j] > 0. { l } else { u };
            if goal == self.x[j] {
                continue;
            }
            let mut v = goal;
            if (goal - self.x[j]).abs() > 1. && self.random() % 3 != 0 {
                v = self.x[j] + (goal - self.x[j]).signum();
            }
            self.change(j, (v, v), false);
            if self
                .complete(if uniform {
                    96
                } else if mode == 103 {
                    512
                } else {
                    128
                })
                .is_some()
            {
                let mut d = 0.;
                for &(t, _) in &self.trail {
                    if !changed[t] {
                        changed[t] = true;
                        d += p.cost[t] * (self.x[t] - self.target[t]);
                    }
                }
                let accept = d < -1e-7 || (d.abs() < 1e-10 && self.random() % 2 == 1);
                for &(t, _) in &self.trail {
                    changed[t] = false;
                    if accept {
                        self.target[t] = self.x[t];
                    }
                }
                if accept && d < -1e-7 {
                    better = true;
                    last = step;
                }
            }
            self.restore(0);
            if step % 97 == 96 {
                self.mode = self.random() % 4;
            }
        }
        (better && compute_objective(p, &self.x) < cost && is_integer_feasible(p, &self.x))
            .then(|| self.x.clone())
    }
    // Depth-first repair. A failed choice rolls back the entire chain.
    // The alternative domain need not cover every other possibility.
    fn complete(&mut self, limit: usize) -> Option<()> {
        let mut stack = vec![];
        let mut ok = self.propagate();
        for _ in 0..limit {
            if interrupted(self.end) {
                return None;
            }
            if ok && self.bad.is_empty() {
                return Some(());
            }
            if ok && let Some((j, v)) = self.choose() {
                let (l, u) = self.bounds[j];
                let other = if self.p.integrality[j] != Integrality::Continuous {
                    if v > self.x[j] {
                        (l, v - 1.)
                    } else {
                        (v + 1., u)
                    }
                } else {
                    (self.x[j], self.x[j])
                };
                if other.0 <= other.1 {
                    stack.push((self.trail.len(), j, other));
                }
                self.change(j, (v, v), false);
            } else {
                let (mark, j, other) = stack.pop()?;
                self.restore(mark);
                self.change(j, other, false);
            }
            ok = self.propagate();
        }
        None
    }
}

enum Task {
    Linked,
    Repair,
    Polish,
    CheapestFace,
}

// Reuse only the immutable row view between attempts. Domains, activity
// and the rollback trail all belong to a single seed and scoring rule.
type Rows = std::cell::OnceCell<CsrMatrix>;
fn search(
    rows: &Rows,
    p: &LpProblem,
    seed: Option<&[f64]>,
    end: Instant,
    mode: usize,
    task: Task,
) -> Option<Vec<f64>> {
    let m = p.num_rows;
    let n = p.num_cols;
    if interrupted(end) {
        return None;
    }
    if seed.is_some_and(|x| x.len() != n || x.iter().any(|v| !v.is_finite()))
        || p.row_lower.iter().zip(&p.row_upper).any(|(l, u)| !(l <= u))
    {
        return None;
    }
    // Finite windows keep incremental sums usable even for free columns.
    // Excluding a point outside this box can only lose a primal suggestion.
    let mut bounds = vec![];
    let mut target = vec![];
    for j in 0..n {
        if j % 2048 == 0 && interrupted(end) {
            return None;
        }
        let mut l = p.col_lower[j].max(-1e6);
        let mut u = p.col_upper[j].min(1e6);
        let discrete = p.integrality[j] != Integrality::Continuous;
        if discrete {
            l = l.ceil();
            u = u.floor();
        }
        if !(l <= u) {
            return None;
        }
        bounds.push((l, u));
        let x = seed.map_or(0., |s| s[j]);
        target.push((if discrete { x.round() } else { x }).clamp(l, u));
    }
    let mut s = Search {
        p,
        a: rows.get_or_init(|| p.a_matrix.to_csr()),
        bounds,
        x: target.clone(),
        target,
        act: vec![0.; m],
        min: vec![0.; m],
        max: vec![0.; m],
        span: vec![0.; m],
        free: vec![0; m],
        bad: vec![],
        pos: vec![usize::MAX; m],
        pending: Vec::new(),
        queued: vec![false; m],
        trail: vec![],
        end,
        rng: 17
            + mode as u64
            + if mode < 100 && matches!(task, Task::Polish) {
                100
            } else {
                0
            },
        mode,
    };
    for i in 0..m {
        if i % 2048 == 0 && interrupted(end) {
            return None;
        }
        let (js, cs) = s.a.row_slice(i);
        for (&j, &c) in js.iter().zip(cs) {
            let (l, u) = term(c, s.bounds[j]);
            s.min[i] += l;
            s.max[i] += u;
            s.span[i] = s.span[i].max(u - l);
            s.act[i] += c * s.x[j];
            if s.bounds[j].0 != s.bounds[j].1 {
                s.free[i] += 1;
            }
        }
        s.mark(i);
    }
    if matches!(task, Task::Linked) {
        return s.linked_start();
    }
    if matches!(task, Task::CheapestFace) {
        // Keep all priced variables at their best independent bounds.
        // A failed dive proves nothing about the face or the full model.
        for j in 0..n {
            if p.cost[j] != 0. {
                let v = if p.cost[j] > 0. {
                    s.bounds[j].0
                } else {
                    s.bounds[j].1
                };
                s.change(j, (v, v), false);
            }
        }
    }
    if matches!(task, Task::Polish) {
        return s.improve();
    }
    s.complete(200000)?;
    is_integer_feasible(p, &s.x).then_some(s.x)
}

pub(super) fn linked(p: &LpProblem, end: Instant) -> Option<Vec<f64>> {
    if interrupted(end)
        || p.a_matrix.nnz() > 2_000_000
        || p.num_rows > 500_000
        || p.num_cols > 500_000
        || !p
            .row_lower
            .iter()
            .zip(&p.row_upper)
            .any(|(&l, &u)| l == u && l != 0.)
        || !p.integrality.iter().enumerate().any(|(j, &kind)| {
            kind != Integrality::Continuous && p.col_upper[j] - p.col_lower[j] > 1.
        })
    {
        return None;
    }
    search(&Rows::new(), p, None, end, 0, Task::Linked)
}

pub(super) fn portfolio(
    p: &LpProblem,
    seed: Option<&[f64]>,
    budget: Duration,
    cutoff: f64,
) -> Option<Vec<f64>> {
    if xepa_core::execution::cancelled() {
        return None;
    }
    let nnz = p.a_matrix.values.len();
    if p.num_cols < 96 || nnz > 4_500_000 || p.num_rows > 1_000_000 || budget.is_zero() {
        return None;
    }
    let end = Instant::now().checked_add(budget)?;
    let mut best = None;
    let rows = Rows::new();
    let mut cost = cutoff;
    // An LP at the box bound can have a large fractional face. Try to
    // complete the zero-cost part first, with the same global deadline.
    if let Some(x) = seed
        && x.len() == p.num_cols
        && p.cost.iter().any(|&c| c != 0.)
        && p.cost.iter().enumerate().all(|(j, &c)| {
            c == 0.
                || (x[j]
                    - if c > 0. {
                        p.col_lower[j]
                    } else {
                        p.col_upper[j]
                    })
                .abs()
                    < 1e-6
        })
    {
        for mode in 200..204 {
            let stop = end.min(Instant::now() + Duration::from_millis(75));
            if let Some(v) = search(&rows, p, seed, stop, mode, Task::CheapestFace)
                && compute_objective(p, &v) < cutoff
            {
                return Some(v);
            }
        }
    }
    let modes: &[usize] = if seed.is_some() {
        &[0, 3, 1, 2]
    } else {
        &[1, 3, 0, 2, 8, 9, 18]
    };
    for &mode in modes {
        let now = Instant::now();
        if now >= end || xepa_core::execution::cancelled() {
            break;
        }
        let quantum = if nnz > 1_000_000 {
            220
        } else if nnz > 300000 {
            120
        } else if mode < 4 {
            75
        } else {
            42
        };
        let deadline = (now + Duration::from_millis(quantum)).min(end);
        if let Some(x) = search(&rows, p, seed, deadline, mode, Task::Repair) {
            let v = compute_objective(p, &x);
            if v.is_finite() && v < cost {
                cost = v;
                best = Some(x);
            }
        }
    }
    best
}

pub(super) fn finish(
    p: &LpProblem,
    seed: Option<&[f64]>,
    guide: Option<&[f64]>,
    end: Instant,
    walk_time: Duration,
) -> Option<Vec<f64>> {
    let walk_end = end;
    let reserve = walk_time.min(end.saturating_duration_since(Instant::now()) / 3);
    let end = end - reserve;
    let left = end.saturating_duration_since(Instant::now());
    if left.is_zero() {
        return None;
    }
    let rows = Rows::new();
    // The constructor shares the original repair window with local search.
    let mut best = guide
        .filter(|_| super::DIAGNOSTIC)
        .and_then(|g| {
            let cap = (left / 3).min(Duration::from_millis(300));
            super::cover_start::construct(p, g, end.min(Instant::now() + cap))
        })
        .filter(|x| seed.is_none_or(|s| compute_objective(p, x) < compute_objective(p, s)));
    if seed.is_none() && best.is_none() {
        let remaining = end.saturating_duration_since(Instant::now());
        best = portfolio(
            p,
            None,
            remaining.min(Duration::from_millis(650)),
            f64::INFINITY,
        );
    }
    // Spend the last slice on coordinated moves only when a point and
    // enough time remain. Neither heuristic can extend the solve deadline.
    let deadline = end;
    let now = Instant::now();
    let remaining = deadline.saturating_duration_since(now);
    let end = if remaining >= Duration::from_millis(100) && super::restricted::eligible(p) {
        deadline - (remaining / 3).min(Duration::from_millis(300))
    } else {
        deadline
    };
    let sweep_end = now + remaining / 4;
    for (k, mode) in [1, 0, 2, 3].into_iter().enumerate() {
        let now = Instant::now();
        if now >= sweep_end {
            break;
        }
        let inc = best.as_deref().or(seed)?;
        if let Some(v) = search(
            &rows,
            p,
            Some(inc),
            now + (sweep_end - now) / (4 - k as u32),
            mode,
            Task::Polish,
        ) {
            best = Some(v);
        }
    }
    // Independent deterministic starts, changing the scoring rule and
    // keeping the best validated point between attempts.
    for (k, mode) in [101, 100, 102, 103].into_iter().enumerate() {
        let now = Instant::now();
        if now >= end || xepa_core::execution::cancelled() {
            break;
        }
        let inc = best.as_deref().or(seed)?;
        let budget = (end - now) / (4 - k as u32);
        if let Some(v) = search(&rows, p, Some(inc), now + budget, mode, Task::Polish) {
            best = Some(v);
        }
    }
    if Instant::now() < deadline
        && let Some(x) = best.as_deref().or(seed)
        && let Some(v) = super::restricted::improve(p, x, guide, deadline)
    {
        best = Some(v);
    }
    if Instant::now() < walk_end
        && let Some(x) = best.as_deref().or(seed)
        && let Some(v) =
            super::walk::improve(p, rows.get_or_init(|| p.a_matrix.to_csr()), x, walk_end)
    {
        best = Some(v);
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn polish_finds_sparse_high_penalties_and_preserves_seed() {
        let mut p = matching();
        p.cost = vec![1000., 1., 100., 2., 0.];
        let seed = vec![1., 0., 1., 0., 0.];
        assert!(is_integer_feasible(&p, &seed));
        let end = Instant::now() + Duration::from_secs(1);
        let x = finish(&p, Some(&seed), None, end, Duration::ZERO).unwrap();
        assert!(is_integer_feasible(&p, &x));
        assert!(compute_objective(&p, &x) < compute_objective(&p, &seed));
        assert!(finish(&p, Some(&seed), None, Instant::now(), Duration::ZERO).is_none());
    }
    fn matching() -> LpProblem {
        LpProblem::from_parsed_mps(
            &xepa_core::mps::parse_mps_str(
                "NAME choices
ROWS
 N cost
 E row_a
 E row_b
 L red
 L blue
 G demand
COLUMNS
 a row_a 1 red 1
 a cost 6
 b row_a 1 blue 1
 b demand -1
 c row_b 1 blue 1
 d row_b 1 red 1
 y demand 2
RHS
 r row_a 1 row_b 1
 r red 1 blue 1
BOUNDS
 BV b a
 BV b b
 BV b c
 BV b d
 UP b y 1
ENDATA
",
            )
            .unwrap(),
        )
    }
    #[test]
    fn propagate_an_exchange_and_recover_continuous_recourse() {
        let mut p = matching();
        let x = [1., 0., 1., 0., 0.];
        assert!(is_integer_feasible(&p, &x));
        let end = Instant::now() + Duration::from_secs(2);
        let v = search(&Rows::new(), &p, Some(&x), end, 100, Task::Polish).unwrap();
        assert_eq!(v, [0., 1., 0., 1., 0.5]);
        assert!(is_integer_feasible(&p, &v));
        p.col_lower[2] = 1.;
        assert!(search(&Rows::new(), &p, Some(&x), end, 100, Task::Polish).is_none());
        assert_eq!(p.col_lower, [0., 0., 1., 0., 0.]);
    }
    #[test]
    fn complete_a_cheapest_face_or_fall_back_without_fixings() {
        let mut p = matching();
        p.cost[3] = -2.;
        let end = Instant::now() + Duration::from_secs(2);
        let v = search(&Rows::new(), &p, None, end, 200, Task::CheapestFace).unwrap();
        assert_eq!(v, [0., 1., 0., 1., 0.5]);
        // The face is empty once both blue and red choices are priced.
        p.cost[1] = 1.;
        assert!(search(&Rows::new(), &p, None, end, 201, Task::CheapestFace).is_none());
        let v = search(&Rows::new(), &p, None, end, 0, Task::Repair).unwrap();
        assert!(is_integer_feasible(&p, &v));
    }
    #[test]
    fn cancelled_repair_does_not_materialize_rows() {
        let p = matching();
        let rows = Rows::new();
        let end = Instant::now() + Duration::from_secs(2);
        let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(true));
        xepa_core::execution::with_stop(Some(stop), || {
            assert!(search(&rows, &p, None, end, 0, Task::Repair).is_none());
        });
        assert!(rows.get().is_none());
        assert!(search(&rows, &p, None, end, 0, Task::Repair).is_some());
    }

    #[test]
    fn reject_empty_domains_and_invalid_targets() {
        let mut p = matching();
        let end = Instant::now() + Duration::from_secs(1);
        assert!(search(&Rows::new(), &p, None, Instant::now(), 0, Task::Repair).is_none());
        assert!(search(&Rows::new(), &p, Some(&[0.]), end, 0, Task::Repair).is_none());
        assert!(search(&Rows::new(), &p, Some(&[f64::NAN; 5]), end, 0, Task::Repair).is_none());
        p.col_lower[0] = 0.2;
        p.col_upper[0] = 0.9;
        assert!(search(&Rows::new(), &p, None, end, 0, Task::Repair).is_none());
        p.col_lower[0] = 0.;
        p.row_upper[0] = 0.;
        assert!(search(&Rows::new(), &p, None, end, 0, Task::Repair).is_none());
    }
    #[test]
    fn private_domains_do_not_leak_on_failed_branches() {
        let mut p = matching();
        p.col_upper[4] = 0.25;
        let end = Instant::now() + Duration::from_secs(1);
        for i in 0..20 {
            // b=1 forces y>=1/2. The other color must remain available.
            let x = search(
                &Rows::new(),
                &p,
                Some(&[0., 0., 0., 0., 0.]),
                end,
                i,
                Task::Repair,
            )
            .unwrap();
            assert_eq!(x, [1., 0., 1., 0., 0.]);
            assert!(is_integer_feasible(&p, &x));
        }
        assert_eq!(p.col_upper, [1., 1., 1., 1., 0.25]);
    }
    #[test]
    fn repair_never_returns_an_invalid_point_on_signed_integer_rows() {
        let mut rng = 123u64;
        let mut random = || {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            (rng >> 32) as i64
        };
        let end = Instant::now() + Duration::from_secs(5);
        let mut found = 0;
        for mode in 0..150 {
            let mut p = matching();
            for v in &mut p.a_matrix.values {
                *v = (random() % 7 - 3) as f64;
            }
            p.integrality.fill(Integrality::Integer);
            p.col_lower.fill(-2.);
            p.col_upper.fill(2.);
            let target: Vec<_> = (0..5).map(|_| (random() % 5 - 2) as f64).collect();
            let mut ax = vec![0.; 5];
            p.a_matrix.matvec(&target, &mut ax);
            for i in 0..5 {
                p.row_lower[i] = ax[i] - (random() % 2) as f64;
                p.row_upper[i] = ax[i] + (random() % 2) as f64;
            }
            if let Some(x) = search(&Rows::new(), &p, None, end, mode, Task::Repair) {
                assert!(is_integer_feasible(&p, &x));
                found += 1;
            }
        }
        assert!(found > 0);
    }
}
