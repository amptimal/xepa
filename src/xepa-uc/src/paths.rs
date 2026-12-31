//! Lagrangian pricing for long commitment chains without enumerating paths.
//! All coupling rows remain dualized. A chain contributes a lower support
//! over a relaxation of its feasible on/off paths. Each local restriction
//! is checked against the input matrix independently of the guide's labels.
use super::{CsrMatrix, Event, Instant, LpProblem, Schedule};
use rayon::prelude::*;
use std::collections::{BTreeMap, BTreeSet};
use xepa_core::{execution, lp::Integrality};

fn binary(p: &LpProblem, j: usize) -> bool {
    p.integrality[j] != Integrality::Continuous && p.col_lower[j] >= 0. && p.col_upper[j] <= 1.
}

fn columns(e: &Event) -> impl Iterator<Item = usize> {
    [Some(e.state), Some(e.start), e.stop].into_iter().flatten()
}

// Require an exact transition equality. Simultaneous start and stop
// cannot be eliminated unless the row system explicitly forbids them.
fn verified(p: &LpProblem, a: &CsrMatrix, e: &Event) -> bool {
    if !columns(e).all(|j| binary(p, j)) || !matches!(e.initial, 0. | 1.) {
        return false;
    }
    let mut terms = vec![(e.state, 1.), (e.start, -1.)];
    if let Some(j) = e.previous {
        terms.push((j, -1.));
    }
    if let Some(j) = e.stop {
        terms.push((j, 1.));
    }
    terms.sort_unstable_by_key(|&(j, _)| j);
    if terms.windows(2).any(|w| w[0].0 == w[1].0) {
        return false;
    }
    let mut equality = false;
    let mut exclusive = e.stop.is_none();
    let rhs = if e.previous.is_some() { 0. } else { e.initial };
    for &i in p.a_matrix.col_slice(e.start).0 {
        let (js, vs) = a.row_slice(i);
        if p.row_lower[i] == rhs
            && p.row_upper[i] == rhs
            && js
                .iter()
                .copied()
                .zip(vs.iter().copied())
                .eq(terms.iter().copied())
        {
            equality = true;
        }
        if let Some(stop) = e.stop
            && js.len() == 2
            && js.contains(&stop)
            && vs == [1., 1.]
            && p.row_upper[i] <= 1.
        {
            exclusive = true;
        }
    }
    equality && exclusive
}

// Holds for a switch are inferred from explicit windows only. Missing
// periods shorten a hold rather than assuming the intervening states.
fn hold(p: &LpProblem, a: &CsrMatrix, steps: &[&Event], switch: usize, on: bool) -> usize {
    let mut forced = BTreeSet::new();
    for &i in p.a_matrix.col_slice(switch).0 {
        let (js, vs) = a.row_slice(i);
        if js.len() < 2 || js.len() > 192 {
            continue;
        }
        let n = (js.len() - 1) as f64;
        if on && p.row_lower[i] < 0. || !on && p.row_upper[i] > n {
            continue;
        }
        if js.iter().zip(vs).all(|(&j, &v)| {
            if j == switch {
                v == if on { -n } else { n }
            } else {
                v == 1. && binary(p, j)
            }
        }) {
            forced.extend(js.iter().copied().filter(|&j| j != switch));
        }
    }
    steps
        .iter()
        .take_while(|s| forced.contains(&s.state))
        .count()
        .max(1)
}

fn price(p: &LpProblem, a: &CsrMatrix, y: &[f64], steps: &[&Event], end: Instant) -> Option<f64> {
    // States are (online, next permitted switching period). All expired
    // locks collapse into a single state for each direction.
    let mut prev = BTreeMap::from([((steps[0].initial == 1., 0usize), 0f64)]);
    let mut next = BTreeMap::new();
    for (t, &event) in steps.iter().enumerate() {
        if Instant::now() >= end || execution::cancelled() {
            return None;
        }
        let mut cost = [0.; 3];
        for (k, j) in columns(event).enumerate() {
            let mut c = p.cost[j];
            let (ids, values) = p.a_matrix.col_slice(j);
            for (&i, &v) in ids.iter().zip(values) {
                if y[i] != 0. {
                    c = (-v).mul_add(y[i], c).next_down();
                }
            }
            if !c.is_finite() {
                return None;
            }
            cost[k] = c;
        }
        let up = hold(p, a, &steps[t..], event.start, true);
        let down = event.stop.map_or(1, |j| hold(p, a, &steps[t..], j, false));
        next.clear();
        for (&(was, release), &base) in &prev {
            'choice: for on in [false, true] {
                if was != on && (release > t || !on && event.stop.is_none()) {
                    continue;
                }
                let values = [on, !was && on, was && !on];
                let mut value = base;
                for (k, j) in columns(event).enumerate() {
                    let b = u8::from(values[k]) as f64;
                    if b < p.col_lower[j] || b > p.col_upper[j] {
                        continue 'choice;
                    }
                    if values[k] {
                        value = (value + cost[k]).next_down();
                    }
                }
                if !value.is_finite() {
                    return None;
                }
                let release = if on == was {
                    release.max(t + 1)
                } else {
                    t + if on { up } else { down }
                };
                let item = next.entry((on, release)).or_insert(f64::INFINITY);
                *item = item.min(value);
            }
        }
        std::mem::swap(&mut prev, &mut next);
    }
    prev.values().copied().min_by(f64::total_cmp)
}

pub(super) fn bound(
    p: &LpProblem,
    a: &CsrMatrix,
    s: &Schedule,
    y: &[f64],
    end: Instant,
) -> Option<f64> {
    if y.len() != p.num_rows
        || p.sense != xepa_core::ObjSense::Minimize
        || Instant::now() >= end
        || execution::cancelled()
    {
        return None;
    }
    let mut successors = BTreeMap::new();
    let mut starts = Vec::new();
    for e in &s.events {
        if let Some(j) = e.previous {
            successors.insert(j, e);
        } else {
            starts.push(e);
        }
    }
    let mut used = vec![false; p.num_cols];
    let mut paths = Vec::new();
    for first in starts {
        let mut chain = vec![];
        let mut step = Some(first);
        while let Some(e) = step {
            if Instant::now() >= end || execution::cancelled() {
                return None;
            }
            if columns(e).any(|j| used[j]) || !verified(p, a, e) {
                break;
            }
            for j in columns(e) {
                used[j] = true;
            }
            chain.push(e);
            step = successors.get(&e.state).copied();
        }
        if !chain.is_empty() {
            paths.push(chain);
        }
    }
    if paths.is_empty() {
        return None;
    }
    let token = execution::token();
    let scores: Vec<_> = paths
        .par_iter()
        .map(|steps| execution::with_stop(token.clone(), || price(p, a, y, steps, end)))
        .collect();
    let mut offset = 0.;
    for v in scores {
        offset = (offset + v?).next_down();
    }
    if Instant::now() >= end || execution::cancelled() {
        return None;
    }
    let (mut lo, mut hi) = xepa_mip::relaxation::implied_box(p);
    for (j, priced) in used.into_iter().enumerate() {
        if priced {
            lo[j] = 0.;
            hi[j] = 0.;
        }
    }
    let base = xepa_mip::relaxation::enclosed_bound(p, y, &lo, &hi)?;
    let value = (base + offset).next_down();
    value.is_finite().then_some(value)
}
