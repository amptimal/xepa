//! Exchange two binary choices while repairing the penalty variables they affect.
//! All moves are primal suggestions. No inference survives this search.
use super::{Instant, LpProblem, ObjSense, compute_objective, is_integer_feasible};

struct State<'a> {
    p: &'a LpProblem,
    x: Vec<f64>,
    ax: Vec<f64>,
    // A free indicator capped by one row can help pay a deficit in another.
    indicator: Vec<Option<usize>>,
    // A positive-cost column occurring only in this covering row.
    penalty: Vec<Option<usize>>,
    changes: Vec<(usize, f64)>,
    touched: Vec<usize>,
}

impl State<'_> {
    fn set(&mut self, j: usize, v: f64) {
        if self.x[j] == v {
            return;
        }
        self.changes.push((j, self.x[j]));
        let (rows, vals) = self.p.a_matrix.col_slice(j);
        for (&i, &a) in rows.iter().zip(vals) {
            self.ax[i] += a * (v - self.x[j]);
            self.touched.push(i);
        }
        self.x[j] = v;
    }

    fn repair(&mut self) -> bool {
        let p = self.p;
        for k in 0..self.touched.len() {
            let i = self.touched[k];
            if let Some(j) = self.indicator[i] {
                let hi = (p.row_upper[i] - self.ax[i] + self.x[j]).floor();
                self.set(j, hi.clamp(p.col_lower[j], p.col_upper[j]));
            }
        }
        for k in 0..self.touched.len() {
            let i = self.touched[k];
            if let Some(j) = self.penalty[i] {
                let lo = (p.row_lower[i] - self.ax[i] + self.x[j]).ceil();
                self.set(j, lo.clamp(p.col_lower[j], p.col_upper[j]));
            }
        }
        self.touched
            .iter()
            .all(|&i| self.ax[i] >= p.row_lower[i] && self.ax[i] <= p.row_upper[i])
    }

    fn exchange(
        &mut self,
        from: usize,
        to: usize,
        pair: Option<(usize, usize)>,
        commit: bool,
    ) -> f64 {
        let mut moves = [(from, to); 2];
        let count = if let Some(m) = pair {
            moves[1] = m;
            2
        } else {
            1
        };
        self.move_set(&moves[..count], commit)
    }
    fn move_set(&mut self, moves: &[(usize, usize)], commit: bool) -> f64 {
        self.touched.clear();
        self.changes.clear();
        for &(j, h) in moves {
            self.set(j, 0.);
            self.set(h, 1.);
        }
        let valid = self.repair();
        if commit && valid {
            return 0.;
        }
        let mut delta = 0.;
        for &(j, old) in self.changes.iter().rev() {
            let d = self.x[j] - old;
            let (rows, vals) = self.p.a_matrix.col_slice(j);
            for (&i, &a) in rows.iter().zip(vals) {
                self.ax[i] -= a * d;
            }
            self.x[j] = old;
            delta += self.p.cost[j] * d;
        }
        if valid { delta } else { f64::INFINITY }
    }
}

pub(super) fn improve(p: &LpProblem, seed: &[f64], end: Instant) -> Option<Vec<f64>> {
    if p.sense != ObjSense::Minimize
        || p.num_cols > 100_000
        || p.num_rows > 200_000
        || seed.len() != p.num_cols
        || p.a_matrix.values.len() > 2_000_000
        || Instant::now() >= end
        || p.num_integers() != p.num_cols
    {
        return None;
    }
    if p.col_lower.iter().zip(&p.col_upper).any(|(l, u)| !(l <= u)) {
        return None;
    }
    let mut penalty = vec![None; p.num_rows];
    let mut indicator = vec![None; p.num_rows];
    for j in 0..p.num_cols {
        let (rows, v) = p.a_matrix.col_slice(j);
        if rows.len() == 1 && v[0] == 1. && p.cost[j] > 0. && p.row_lower[rows[0]].is_finite() {
            penalty[rows[0]] = Some(j);
        } else if rows.len() == 2
            && v == [1., 1.]
            && p.cost[j] == 0.
            && p.col_lower[j] == 0.
            && p.col_upper[j] == 1.
        {
            for k in 0..2 {
                let (i, h) = (rows[k], rows[1 - k]);
                if p.row_upper[i].is_finite()
                    && !p.row_lower[i].is_finite()
                    && !p.row_upper[h].is_finite()
                    && p.row_lower[h].is_finite()
                {
                    indicator[i] = Some(j);
                }
            }
        }
    }
    if !penalty.iter().any(Option::is_some) || !indicator.iter().any(Option::is_some) {
        return None;
    }
    let a = p.a_matrix.to_csr();
    let mut groups = vec![];
    for i in 0..p.num_rows {
        if p.row_lower[i] != p.row_upper[i] || p.row_lower[i] < 1. {
            continue;
        }
        let (js, vs) = a.row_slice(i);
        if (2..=128).contains(&js.len())
            && vs.iter().all(|&v| v == 1.)
            && js
                .iter()
                .all(|&j| p.col_lower[j] >= 0. && p.col_upper[j] <= 1.)
        {
            groups.push(js);
        }
    }
    if groups.is_empty() {
        return None;
    }
    let mut owner = vec![None; p.num_cols];
    for &group in &groups {
        for &j in group {
            owner[j] = Some(group);
        }
    }
    let mut state = State {
        p,
        x: seed.to_vec(),
        ax: vec![0.; p.num_rows],
        indicator,
        penalty,
        changes: vec![],
        touched: (0..p.num_rows).collect(),
    };
    p.a_matrix.matvec(&state.x, &mut state.ax);
    if !state.repair() {
        return None;
    }
    let mut best = None;
    let mut cost = compute_objective(p, seed);
    let mut rng = 4731u32;
    let mut random = || {
        rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
        rng as usize
    };
    // Eliminate infeasible destinations before touching the activity vector.
    // Two distinct blockers require a larger move than we consider here.
    let mut conflicts = vec![vec![]; p.num_cols];
    let mut arcs = 0;
    for i in 0..p.num_rows {
        if arcs >= 500_000 || Instant::now() >= end {
            break;
        }
        if p.row_upper[i] != 1. {
            continue;
        }
        let (js, vs) = a.row_slice(i);
        if js.len() > 16 || vs.iter().any(|&v| v != 1.) {
            continue;
        }
        arcs += js.len() * js.len();
        for &j in js {
            for &h in js {
                if j != h {
                    conflicts[j].push(h);
                }
            }
        }
    }
    // Allow occasional uphill moves during a stall. Keep the best verified
    // point separately and return to it after 25 unproductive sweeps.
    let mut stalls = 0;
    for pass in 0..1024 {
        let next = compute_objective(p, &state.x);
        if next < cost && is_integer_feasible(p, &state.x) {
            cost = next;
            best = Some(state.x.clone());
            stalls = 0;
        } else {
            stalls += 1;
        }
        // Greedy exchanges are productive early. Once they plateau, follow
        // the conflicts recursively, alternating between the two components
        // of the initial move or choosing a fresh destination at each link.
        if pass == 45 && groups.len() >= 8 && arcs > 0 {
            let mut component = vec![usize::MAX; p.num_cols];
            for root in 0..p.num_cols {
                if component[root] != usize::MAX || owner[root].is_none() {
                    continue;
                }
                component[root] = root;
                let mut queue = vec![root];
                while let Some(v) = queue.pop() {
                    for &h in &conflicts[v] {
                        if component[h] == usize::MAX && owner[h].is_some() {
                            component[h] = root;
                            queue.push(h);
                        }
                    }
                }
            }
            let mut moves = Vec::new();
            let mut now = next;
            // Restart each cooling cycle from the best verified point.
            let mut anchor = best.clone().unwrap_or_else(|| seed.to_vec());
            let length = 2_000_000;
            let temp = 1.15;
            let mut selected = vec![];
            'trial: for step in 0..20_000_000 {
                if step % 256 == 0 && Instant::now() >= end {
                    break;
                }
                if step % length == 0 {
                    state.x.clone_from(&anchor);
                    p.a_matrix.matvec(&state.x, &mut state.ax);
                    now = compute_objective(p, &state.x);
                }
                let group = groups[(random() >> 8) % groups.len()];
                selected.clear();
                selected.extend(group.iter().copied().filter(|&j| state.x[j] == 1.));
                if selected.is_empty() {
                    continue;
                }
                let j = selected[(random() >> 8) % selected.len()];
                let dest = (random() >> 8) % group.len();
                let h = group[dest];
                if state.x[h] != 0. || p.col_lower[j] > 0. || p.col_upper[h] < 1. {
                    continue;
                }
                moves.clear();
                moves.push((j, h));
                let mut cursor = 0;
                let chain = (random() >> 8) % 2 == 0;
                while cursor < moves.len() {
                    let (from, to) = moves[cursor];
                    cursor += 1;
                    for &b in &conflicts[to] {
                        if state.x[b] != 1. || moves.iter().any(|&(old, _)| old == b) {
                            continue;
                        }
                        if p.col_lower[b] > 0. || moves.len() >= 12 {
                            continue 'trial;
                        }
                        let Some(options) = owner[b] else {
                            continue 'trial;
                        };
                        let t = if chain {
                            let Some(&t) =
                                options.iter().find(|&&t| component[t] == component[from])
                            else {
                                continue 'trial;
                            };
                            t
                        } else {
                            options[(random() >> 8) % options.len()]
                        };
                        if state.x[t] != 0.
                            || p.col_upper[t] < 1.
                            || moves.iter().any(|&(_, a)| t == a)
                        {
                            continue 'trial;
                        }
                        moves.push((b, t));
                    }
                }
                let delta = state.move_set(&moves, false);
                let heat = temp * (1. - (step % length) as f64 / length as f64) + 0.05;
                if delta <= 0.
                    || delta.is_finite()
                        && ((random() as f64) / 4294967296.) < (-delta / heat).exp()
                {
                    state.move_set(&moves, true);
                    now += delta;
                    if now < cost {
                        now = compute_objective(p, &state.x);
                        if now < cost && is_integer_feasible(p, &state.x) {
                            cost = now;
                            anchor.clone_from(&state.x);
                            best = Some(anchor.clone());
                        }
                    }
                }
            }
            return best;
        }
        if stalls > 24 {
            if let Some(x) = &best {
                state.x.clone_from(x);
                p.a_matrix.matvec(&state.x, &mut state.ax);
            }
            stalls = 0;
        }
        let shake = pass > 4 && stalls % 8 == 7;
        for k in 0..groups.len() {
            if Instant::now() >= end {
                return best;
            }
            let idx = k + random() % (groups.len() - k);
            groups.swap(k, idx);
            let mut least = if shake && random() % 5 == 0 { 5. } else { 0. };
            let mut chosen = None;
            let mut ties = 1;
            for &j in groups[k] {
                if state.x[j] != 1. || p.col_lower[j] > 0. {
                    continue;
                }
                if Instant::now() >= end {
                    return best;
                }
                'dest: for &h in groups[k] {
                    if state.x[h] != 0. || p.col_upper[h] < 1. {
                        continue;
                    }
                    let mut blocker = None;
                    for &b in &conflicts[h] {
                        if b != j && state.x[b] == 1. {
                            if blocker.replace(b).is_some_and(|prior| prior != b) {
                                continue 'dest;
                            }
                        }
                    }
                    let mut score = |state: &mut State, pair, draw: usize| {
                        let delta = state.exchange(j, h, pair, false);
                        if delta < least {
                            ties = 0;
                            least = delta;
                        }
                        if delta == least {
                            ties += 1;
                            if draw % ties == 0 {
                                chosen = Some((j, h, pair));
                            }
                        }
                    };
                    if let Some(b) = blocker {
                        if pass < 2 || p.col_lower[b] > 0. {
                            continue;
                        }
                        let Some(options) = owner[b] else {
                            continue;
                        };
                        let start = random() % options.len();
                        for i in 0..options.len().min(8) {
                            let t = options[(i + start) % options.len()];
                            if t == h
                                || state.x[t] != 0.
                                || p.col_upper[t] < 1.
                                || conflicts[t]
                                    .iter()
                                    .any(|&l| l == h || (l != j && l != b && state.x[l] == 1.))
                            {
                                continue;
                            }
                            score(&mut state, Some((b, t)), random() >> 8);
                        }
                    } else {
                        score(&mut state, None, random() >> 8);
                    }
                }
            }
            if let Some((j, h, pair)) = chosen {
                state.exchange(j, h, pair, true);
            }
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;
    #[test]
    fn coupled_swap_releases_penalty_and_respects_a_locked_blocker() {
        let mut p = LpProblem::from_parsed_mps(
            &xepa_core::mps::parse_mps_str(
                "NAME swap
ROWS
 N cost
 E g1
 E g2
 L left
 L right
 L cap
 G pay
COLUMNS
 a g1 1 left 1
 b g1 1 right 1
 b cap -1
 c g2 1 right 1
 d g2 1 left 1
 flag cap 1 pay 1
 penalty cost 5 pay 1
RHS
 r g1 1 g2 1
 r left 1 right 1
 r pay 1
BOUNDS
 BV b a
 BV b b
 BV b c
 BV b d
 BV b flag
 BV b penalty
ENDATA
",
            )
            .unwrap(),
        );
        let x = [1., 0., 1., 0., 0., 1.];
        let end = Instant::now() + Duration::from_secs(1);
        assert!(is_integer_feasible(&p, &x));
        assert!(improve(&p, &x, Instant::now()).is_none());
        let y = improve(&p, &x, end).unwrap();
        assert_eq!(y, [0., 1., 0., 1., 1., 0.]);
        assert!(is_integer_feasible(&p, &y));
        p.col_lower[2] = 1.;
        assert!(improve(&p, &x, end).is_none());
    }

    #[test]
    fn three_group_rotation_is_atomic() {
        let p = LpProblem::from_parsed_mps(
            &xepa_core::mps::parse_mps_str(
                "NAME rotation
ROWS
 N cost
 E first
 E second
 E third
 L red
 L blue
 L green
COLUMNS
 a first 1 red 1
 a cost 7
 b first 1 blue 1
 c second 1 blue 1
 d second 1 green 1
 e third 1 green 1
 f third 1 red 1
RHS
 r first 1 second 1
 r third 1 red 1
 r blue 1 green 1
BOUNDS
 BV b a
 BV b b
 BV b c
 BV b d
 BV b e
 BV b f
ENDATA
",
            )
            .unwrap(),
        );
        let seed = vec![1., 0., 1., 0., 1., 0.];
        let mut state = State {
            p: &p,
            x: seed.clone(),
            ax: vec![1.; 6],
            indicator: vec![None; 6],
            penalty: vec![None; 6],
            changes: vec![],
            touched: vec![],
        };
        let moves = [(0, 1), (2, 3), (4, 5)];
        assert!(state.move_set(&moves[..2], true).is_infinite());
        assert_eq!(state.x, seed);
        assert_eq!(state.move_set(&moves, false), -7.);
        assert_eq!(state.x, seed);
        assert_eq!(state.ax, vec![1.; 6]);
        state.move_set(&moves, true);
        assert!(is_integer_feasible(&p, &state.x));
        assert_eq!(compute_objective(&p, &state.x), 0.);
    }
}
