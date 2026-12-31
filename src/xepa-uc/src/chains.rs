//! Recover transition chains from incidences. An exclusive
//! startup/shutdown pair distinguishes events from on/off states, even
//! after rows and columns have been independently permuted.
use super::{CsrMatrix, Event, LpProblem, Schedule, int};
use std::collections::HashSet;

fn pair(a: usize, b: usize) -> (usize, usize) {
    (a.min(b), a.max(b))
}

fn transition(
    cols: &[usize],
    vals: &[f64],
    rhs: f64,
    exclusive: &HashSet<(usize, usize)>,
) -> Option<Event> {
    if !matches!((cols.len(), rhs), (3, 0. | 1.) | (4, 0.)) || vals.iter().any(|v| v.abs() != 1.) {
        return None;
    }
    // state - previous - start + stop = 0. At the first period
    // the initial state replaces previous on the right hand side.
    let mut events = None;
    for (&start, &v) in cols.iter().zip(vals) {
        if v != -1. {
            continue;
        }
        for (&stop, &w) in cols.iter().zip(vals) {
            if w == 1.
                && exclusive.contains(&pair(start, stop))
                && events.replace((start, stop)).is_some()
            {
                return None;
            }
        }
    }
    let (start, stop) = events?;
    let mut state = None;
    let mut previous = None;
    for (&j, &v) in cols.iter().zip(vals) {
        if j == start || j == stop {
            continue;
        }
        let role = if v == 1. { &mut state } else { &mut previous };
        if role.replace(j).is_some() {
            return None;
        }
    }
    if previous.is_some() != (cols.len() == 4) {
        return None;
    }
    Some(Event {
        previous,
        state: state?,
        start,
        stop: Some(stop),
        initial: rhs,
    })
}

// After fixed events have been substituted out, a state links two
// equalities, while each remaining start or stop belongs to only one.
// This distinguishes the same-sign pair in a truncated transition.
fn linked(a: usize, b: usize, degree: &[u8]) -> Option<(usize, usize)> {
    match (degree[a], degree[b]) {
        (2, 1) => Some((a, b)),
        (1, 2) => Some((b, a)),
        _ => None,
    }
}

fn without_stop(cols: &[usize], vals: &[f64], rhs: f64, degree: &[u8]) -> Option<Event> {
    if !matches!((cols.len(), rhs), (2, 0. | 1.) | (3, 0.)) {
        return None;
    }
    let state = cols[vals.iter().position(|&v| v == 1.)?];
    let mut minus = cols
        .iter()
        .zip(vals)
        .filter_map(|(&j, &v)| (v == -1.).then_some(j));
    let first = minus.next()?;
    let (previous, start) = if cols.len() == 2 {
        (None, first)
    } else {
        let (prev, start) = linked(first, minus.next()?, degree)?;
        (Some(prev), start)
    };
    Some(Event {
        previous,
        state,
        start,
        stop: None,
        initial: rhs,
    })
}

pub(super) fn recognize(p: &LpProblem, a: &CsrMatrix) -> Option<Schedule> {
    let mut discrete_rows = Vec::new();
    let mut exclusive = HashSet::new();
    let mut degree = vec![0u8; p.num_cols];
    for row in 0..p.num_rows {
        let (cols, vals) = a.row_slice(row);
        if cols.is_empty() || !cols.iter().all(|&j| int(p, j)) {
            continue;
        }
        discrete_rows.push(row);
        if p.row_lower[row] == p.row_upper[row] {
            for &j in cols {
                degree[j] = degree[j].saturating_add(1);
            }
        }
        if let ([u, v], [1., 1.]) = (cols, vals)
            && p.row_upper[row] == 1.
            && p.row_lower[row] <= 0.
        {
            exclusive.insert(pair(*u, *v));
        }
    }
    if exclusive.is_empty() {
        return None;
    }
    let mut used = vec![false; p.num_cols];
    let mut states = vec![false; p.num_cols];
    let mut events = Vec::new();
    let mut terminal = Vec::new();
    let mut initial = Vec::new();
    let mut next = std::collections::HashMap::new();
    for &row in &discrete_rows {
        if p.row_lower[row] != p.row_upper[row] {
            continue;
        }
        let (cols, vals) = a.row_slice(row);
        let rhs = p.row_lower[row];
        match (cols, vals, rhs) {
            ([j], [1.], 1.) => {
                if std::mem::replace(&mut used[*j], true) {
                    return None;
                }
                states[*j] = true;
                initial.push(*j);
                continue;
            }
            ([j, k], [1., 1.], 1.) | ([j, k], [-1., -1.], -1.) => {
                let (state, event) = linked(*j, *k, &degree)?;
                if std::mem::replace(&mut used[event], true) {
                    return None;
                }
                if rhs == 1. {
                    if std::mem::replace(&mut used[state], true) {
                        return None;
                    }
                    states[state] = true;
                    initial.push(state);
                }
                terminal.push((state, event));
                continue;
            }
            _ => {}
        }
        let e = transition(cols, vals, rhs, &exclusive)
            .or_else(|| without_stop(cols, vals, rhs, &degree))?;
        for j in [Some(e.state), Some(e.start), e.stop].into_iter().flatten() {
            if std::mem::replace(&mut used[j], true) {
                return None;
            }
        }
        states[e.state] = true;
        if let Some(prev) = e.previous {
            if next.insert(prev, e).is_some() {
                return None;
            }
        } else {
            events.push(e);
        }
    }
    // Traverse from initial states to reject cycles, forks and missing
    // predecessors. A fixed initial state can also be a root.
    for j in initial {
        if let Some(child) = next.remove(&j) {
            events.push(child);
        }
    }
    let mut i = 0;
    while i < events.len() {
        if let Some(child) = next.remove(&events[i].state) {
            events.push(child);
        }
        i += 1;
    }
    if !next.is_empty()
        || !events.iter().any(|e| e.stop.is_some())
        || used.iter().filter(|&&v| v).count() != p.num_integers()
        || terminal.iter().any(|&(state, _)| !states[state])
    {
        return None;
    }
    Some(Schedule {
        events,
        states,
        terminal,
        discrete_rows,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use xepa_core::CscMatrix;

    #[test]
    fn a_missing_shutdown_does_not_make_column_order_significant() {
        let degree = [1, 1, 2];
        for cols in [[0, 1, 2], [2, 1, 0], [1, 0, 2]] {
            let values = cols.map(|j| if j == 0 { 1. } else { -1. });
            let e = without_stop(&cols, &values, 0., &degree).unwrap();
            assert_eq!(
                (e.state, e.start, e.previous, e.stop),
                (0, 1, Some(2), None)
            );
        }
        assert!(without_stop(&[0, 1, 2], &[1., -1., -1.], 0., &[1, 1, 1]).is_none());
    }

    #[test]
    fn every_column_order_preserves_exclusive_chains_and_repair() {
        let mut p = crate::tests::periods(0.);
        // Reverse both transitions and their corresponding event cliques.
        p.num_rows = 6;
        p.row_lower = vec![
            0.,
            f64::NEG_INFINITY,
            0.,
            f64::NEG_INFINITY,
            f64::NEG_INFINITY,
            0.,
        ];
        p.row_upper = vec![0., 1., f64::INFINITY, 2., 1., 0.];
        let mut cols = [0, 1, 2, 3, 4, 5];
        let mut count = 0;
        loop {
            p.a_matrix = CscMatrix::from_coo(
                &[0, 0, 0, 0, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 5, 5, 5],
                &[0, 3, 4, 5, 4, 5, 0, 1, 3, 0, 2, 3, 1, 2, 0, 1, 2].map(|j| cols[j]),
                &[
                    -1., 1., -1., 1., 1., 1., 1., -2., 1., 1., 2., 1., 1., 1., 1., -1., 1.,
                ],
                6,
                6,
            );
            let a = p.a_matrix.to_csr();
            let schedule = Schedule::recognize(&p, &a).unwrap();
            assert_eq!(schedule.events[0].state, cols[0]);
            assert_eq!(schedule.events[1].previous, Some(cols[0]));
            let mut x = [0.; 6];
            x[cols[0]] = 0.6;
            x[cols[3]] = 0.4;
            schedule.repair(&p, &a, &mut x, false).unwrap();
            assert_eq!(cols.map(|j| x[j]), [1., 1., 0., 1., 0., 0.]);
            assert!(xepa_mip::heuristics::is_integer_feasible(&p, &x));
            count += 1;
            let Some(i) = (0..5).rfind(|&i| cols[i] < cols[i + 1]) else {
                break;
            };
            let j = (i + 1..6).rfind(|&j| cols[j] > cols[i]).unwrap();
            cols.swap(i, j);
            cols[i + 1..].reverse();
        }
        assert_eq!(count, 720);
    }
}
