//! Local commitment cuts. Recognize transitions by incidence and literal
//! signs only. Unrelated integer rows and arbitrary network rows can coexist
//! with a unit chain. A partial match is enough to prove each inequality.
use crate::{
    Cut, Integrality, LpProblem,
    cuts::{CutSense, CutType},
};
use std::{
    collections::{BTreeMap, BTreeSet},
    time::Instant,
};
use xepa_core::{CsrMatrix, execution};

fn binary(p: &LpProblem, j: usize) -> bool {
    p.integrality[j] != Integrality::Continuous && p.col_lower[j] >= 0. && p.col_upper[j] <= 1.
}

#[derive(Default)]
struct Events {
    // When event e fires, each listed state must have the given value.
    forces: BTreeMap<usize, BTreeMap<usize, bool>>,
    // (on state, off state) -> startup or shutdown
    switches: BTreeMap<(usize, usize), usize>,
}

fn pair(j: usize, k: usize) -> (usize, usize) {
    (j.min(k), j.max(k))
}

impl Events {
    fn detect(p: &LpProblem, a: &CsrMatrix, end: Instant) -> Option<Self> {
        let mut exclusive = BTreeSet::new();
        let mut transitions = Vec::new();
        for i in 0..p.num_rows {
            if i % 1024 == 0 && (Instant::now() >= end || execution::cancelled()) {
                return None;
            }
            let (js, vs) = a.row_slice(i);
            if !matches!(js.len(), 2..=4) || !js.iter().all(|&j| binary(p, j)) {
                continue;
            }
            if let ([u, v], [1., 1.]) = (js, vs)
                && p.row_upper[i] <= 1.
            {
                exclusive.insert(pair(*u, *v));
            } else if p.row_lower[i] == p.row_upper[i]
                && vs.iter().all(|v| v.abs() == 1.)
                && matches!((js.len(), p.row_upper[i]), (4, 0.) | (3, 0. | 1.))
            {
                transitions.push(i);
            }
        }
        if exclusive.is_empty() {
            return None;
        }
        let mut events = Self::default();
        for i in transitions {
            let (js, vs) = a.row_slice(i);
            let rhs = p.row_upper[i];
            // Even if several event pairs are possible, every exclusive
            // opposite-sign pair implies its own conditional state fixings.
            for (&up, &c) in js.iter().zip(vs) {
                if c != -1. {
                    continue;
                }
                for (&down, &d) in js.iter().zip(vs) {
                    if d != 1. || !exclusive.contains(&pair(up, down)) {
                        continue;
                    }
                    let mut others = js
                        .iter()
                        .copied()
                        .zip(vs.iter().copied())
                        .filter(|&(j, _)| j != up && j != down);
                    let Some((j, v)) = others.next() else {
                        continue;
                    };
                    if let Some((k, w)) = others.next() {
                        if v == w {
                            continue;
                        }
                        let (now, prev) = if v > 0. { (j, k) } else { (k, j) };
                        for (e, on, off) in [(up, now, prev), (down, prev, now)] {
                            let map = events.forces.entry(e).or_default();
                            map.insert(on, true);
                            map.insert(off, false);
                            events.switches.insert((on, off), e);
                        }
                    } else if v == 1. {
                        let e = if rhs == 0. { up } else { down };
                        events.forces.entry(e).or_default().insert(j, rhs == 0.);
                    }
                }
            }
        }
        (!events.forces.is_empty()).then_some(events)
    }

    // sum(state) >= n start, or sum(state) + n stop <= n.
    // The order of the columns is immaterial.
    fn window(&mut self, p: &LpProblem, a: &CsrMatrix, i: usize) {
        let (js, vs) = a.row_slice(i);
        if !(2..=192).contains(&js.len()) {
            return;
        }
        let n = (js.len() - 1) as f64;
        for (h, (&event, &v)) in js.iter().zip(vs).enumerate() {
            if v.abs() != n || !(v < 0. && p.row_lower[i] >= 0. || v > 0. && p.row_upper[i] <= n) {
                continue;
            }
            let Some(map) = self.forces.get_mut(&event) else {
                continue;
            };
            if js
                .iter()
                .zip(vs)
                .enumerate()
                .all(|(t, (&j, &a))| t == h || a == 1. && binary(p, j))
            {
                for &j in js {
                    if j != event {
                        map.insert(j, v < 0.);
                    }
                }
            }
        }
    }

    fn cliques(&self, out: &mut Vec<Cut>, x: &[f64], end: Instant) {
        let mut sets = BTreeMap::<(usize, bool), Vec<usize>>::new();
        for (&e, map) in &self.forces {
            if x[e] <= 1e-9 {
                continue;
            }
            for (&j, &v) in map {
                sets.entry((j, v)).or_default().push(e);
            }
        }
        for ((j, on), mut events) in sets {
            if Instant::now() >= end || out.len() >= 128 || execution::cancelled() {
                break;
            }
            events.sort_unstable_by(|&a, &b| x[b].total_cmp(&x[a]));
            let mut clique = Vec::new();
            for &e in events.iter().take(192) {
                if e == j {
                    continue;
                }
                // Pairwise contradictory forced literals certify exclusivity.
                if clique.iter().all(|k| {
                    self.forces[&e]
                        .iter()
                        .any(|(s, v)| self.forces[k].get(s) == Some(&!v))
                }) {
                    clique.push(e);
                }
            }
            if clique.is_empty() {
                continue;
            }
            let mut coeff = vec![1.; clique.len()];
            clique.push(j);
            coeff.push(if on { -1. } else { 1. });
            emit(
                out,
                x,
                clique,
                coeff,
                if on { 0. } else { 1. },
                CutType::Clique,
            );
        }
    }
}

fn emit(
    out: &mut Vec<Cut>,
    x: &[f64],
    indices: Vec<usize>,
    coefficients: Vec<f64>,
    rhs: f64,
    cut_type: CutType,
) {
    let mut cut = Cut {
        indices,
        coefficients,
        rhs,
        sense: CutSense::Le,
        efficacy: 0.,
        cut_type,
        age: 0,
    };
    cut.efficacy = cut.normalized_efficacy(x);
    if cut.efficacy > 1e-6 {
        out.push(cut);
    }
}

// P_j <= M_j y_j. Keep one proven upper envelope per dispatch column.
type Caps = BTreeMap<usize, (usize, f64)>;

fn capacity(p: &LpProblem, a: &CsrMatrix, i: usize, caps: &mut Caps) {
    let (js, vs) = a.row_slice(i);
    if js.len() != 2 || p.row_upper[i] > 0. {
        return;
    }
    for h in 0..2 {
        let j = js[h];
        let state = js[1 - h];
        let m = -vs[1 - h];
        if vs[h] == 1.
            && p.integrality[j] == Integrality::Continuous
            && binary(p, state)
            && m > 0.
            && m.is_finite()
        {
            caps.insert(j, (state, m));
        }
    }
}

// P_j - P_k <= R and event=1 implies y_j=1, y_k=0. Thus
// P_j <= M_j y_j - (M_j-R) event. Swapping j,k gives shutdown.
fn ramp(out: &mut Vec<Cut>, x: &[f64], caps: &Caps, events: &Events, j: usize, k: usize, r: f64) {
    if let (Some(&(on, m)), Some(&(off, _))) = (caps.get(&j), caps.get(&k))
        && let Some(&event) = events.switches.get(&(on, off))
        && r >= 0.
        && r < m
    {
        let delta = (m - r).next_down();
        if delta > 1e-9 {
            emit(
                out,
                x,
                vec![j, on, event],
                vec![1., -m, delta],
                0.,
                CutType::MIR,
            );
        }
    }
}

// If all units outside S supply their upper envelopes, S must cover
// residual demand D. Each coefficient inside S can be capped at D.
fn reserve(out: &mut Vec<Cut>, x: &[f64], caps: &Caps, js: &[usize], demand: f64) {
    if !demand.is_finite() || demand <= 0. || !(2..=1024).contains(&js.len()) {
        return;
    }
    let mut grouped = BTreeMap::new();
    for j in js {
        let Some(&(s, m)) = caps.get(j) else {
            return;
        };
        let v = grouped.entry(s).or_insert(0f64);
        *v = (*v + m).next_up();
    }
    let mut units: Vec<_> = grouped.into_iter().collect();
    units.sort_unstable_by(|&(j, _), &(k, _)| x[k].total_cmp(&x[j]));
    let mut residual = demand;
    for h in 0..units.len().min(32) {
        if residual <= 1e-8 {
            break;
        }
        let (indices, coeff) = units[h..]
            .iter()
            .map(|&(s, m)| (s, -m.min(residual)))
            .unzip();
        emit(out, x, indices, coeff, -residual, CutType::Cover);
        residual = (residual - units[h].1).next_down();
    }
}

pub(crate) fn separate(p: &LpProblem, a: &CsrMatrix, x: &[f64], end: Instant) -> Vec<Cut> {
    let Some(mut events) = Events::detect(p, a, end) else {
        return vec![];
    };
    let mut caps = Caps::new();
    for i in 0..p.num_rows {
        if i % 1024 == 0 && (Instant::now() >= end || execution::cancelled()) {
            return vec![];
        }
        events.window(p, a, i);
        capacity(p, a, i, &mut caps);
    }
    let mut out = vec![];
    events.cliques(&mut out, x, end);
    for i in 0..p.num_rows {
        if out.len() >= 256 || i % 512 == 0 && (Instant::now() >= end || execution::cancelled()) {
            break;
        }
        let (js, vs) = a.row_slice(i);
        if let ([j, k], [v, w]) = (js, vs)
            && v.abs() == 1.
            && w == &-v
        {
            let (j, k) = if *v > 0. { (*j, *k) } else { (*k, *j) };
            ramp(&mut out, x, &caps, &events, j, k, p.row_upper[i]);
            ramp(&mut out, x, &caps, &events, k, j, -p.row_lower[i]);
        } else if p.row_lower[i] > 0. && vs.iter().all(|&v| v == 1.) {
            reserve(&mut out, x, &caps, js, p.row_lower[i]);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decomposition::Rows;
    use std::time::Duration;

    #[test]
    fn embedded_windows_ramps_reserves_survive_permutations() {
        for perm in [[0, 1, 2, 3, 4, 5, 6, 7, 8], [7, 5, 2, 0, 6, 1, 8, 3, 4]] {
            let [a, b, u, v, d, e, g, h, z] = perm;
            let mut rows = Rows::default();
            let inf = f64::INFINITY;
            rows.add([(b, 1.), (a, -1.), (v, -1.), (e, 1.)], 0., 0.);
            rows.add([(a, 1.), (u, -1.), (d, 1.)], 0., 0.);
            rows.add([(u, 1.), (d, 1.)], -inf, 1.);
            rows.add([(e, 1.), (v, 1.)], -inf, 1.);
            rows.add([(b, 1.), (u, -2.), (a, 1.)], 0., inf);
            rows.add([(g, 1.), (a, -10.)], -inf, 0.);
            rows.add([(h, 1.), (b, -10.)], -inf, 0.);
            rows.add([(g, 1.), (h, -1.)], -2., 2.);
            rows.add([(g, 1.), (h, 1.)], 2., inf);
            // An unrelated equality must not prevent detection.
            rows.add([(z, 1.), (b, 1.)], 1., 1.);
            let mut p = rows.model(vec![0.; 9], vec![0.; 9], vec![1.; 9]);
            p.integrality.fill(Integrality::Binary);
            for j in [g, h] {
                p.integrality[j] = Integrality::Continuous;
                p.col_upper[j] = 10.;
            }
            let csr = p.a_matrix.to_csr();
            let mut all = vec![];
            for f in [0.5, 0.2] {
                let mut x = vec![0.; 9];
                for (j, val) in perm.into_iter().zip([f, f, f, f, 0., f, 0., 2., 1. - f]) {
                    x[j] = val;
                }
                all.extend(separate(
                    &p,
                    &csr,
                    &x,
                    Instant::now() + Duration::from_secs(2),
                ));
            }
            for family in [CutType::Clique, CutType::Cover, CutType::MIR] {
                assert!(
                    all.iter().any(|c| c.cut_type == family),
                    "{family:?}: {all:?}"
                );
            }
            let mut count = 0;
            for mask in 0u64..128 {
                let mut x = vec![0.; 9];
                for (i, j) in [a, b, u, v, d, e, z].into_iter().enumerate() {
                    x[j] = ((mask >> i) & 1) as f64;
                }
                for y in 0..=10 {
                    for w in 0..=10 {
                        x[g] = y as f64;
                        x[h] = w as f64;
                        if !crate::heuristics::valid_incumbent(&p, &x) {
                            continue;
                        }
                        count += 1;
                        assert!(all.iter().all(|c| c.violation(&x) < 1e-10), "{x:?} {all:?}");
                    }
                }
            }
            assert!(count > 20);
        }
    }
}
