use super::{CsrMatrix, LpProblem, Schedule};

// For each state, collect starts that force it on and stops that force
// it off. Such events are mutually exclusive when the earlier window
// also forces the state immediately preceding every later event.
pub(super) fn windows(p: &LpProblem, a: &CsrMatrix, s: &Schedule) -> Option<LpProblem> {
    let mut exclusive = std::collections::HashSet::new();
    let mut origin = std::collections::HashMap::new();
    let mut previous = std::collections::HashMap::new();
    for &i in &s.discrete_rows {
        let (js, vs) = a.row_slice(i);
        if let ([j, k], [1., 1.]) = (js, vs)
            && p.row_upper[i] <= 1.
        {
            exclusive.insert(((*j).min(*k), (*j).max(*k)));
        }
    }
    for e in &s.events {
        if let Some(d) = e.stop {
            if !exclusive.contains(&(d.min(e.start), d.max(e.start))) {
                continue;
            }
            origin.insert(d, (e.state, false));
        }
        if let Some(prev) = e.previous {
            previous.insert(e.state, prev);
        }
        origin.insert(e.start, (e.state, true));
    }
    let mut forced = std::collections::BTreeMap::<(usize, bool), Vec<(usize, usize)>>::new();
    for &i in &s.discrete_rows {
        let (js, vs) = a.row_slice(i);
        if !(3..=96).contains(&js.len()) {
            continue;
        }
        let Some(k) = vs.iter().position(|&v| v != 1.) else {
            continue;
        };
        let Some(&(first, on)) = origin.get(&js[k]) else {
            continue;
        };
        let n = (js.len() - 1) as f64;
        if !(if on {
            vs[k] == -n && p.row_lower[i] >= 0.
        } else {
            vs[k] == n && p.row_upper[i] <= n
        }) {
            continue;
        }
        if js
            .iter()
            .enumerate()
            .any(|(l, &j)| l != k && (vs[l] != 1. || !s.states[j]))
        {
            continue;
        }
        let span: Vec<_> = js.iter().copied().filter(|&j| j != js[k]).collect();
        if span.windows(2).any(|pair| pair[0] >= pair[1]) || span.first() != Some(&first) {
            continue;
        }
        for (h, &j) in span.iter().enumerate() {
            if h > 0 && previous.get(&j) != Some(&span[h - 1]) {
                break;
            }
            forced.entry((j, on)).or_default().push((first, js[k]));
        }
    }
    for (&event, &(state, on)) in &origin {
        forced.entry((state, on)).or_default().push((state, event));
    }
    if forced.values().all(|v| v.len() < 2) {
        return None;
    }
    let mut q = p.clone();
    let mut b = a.clone();
    for ((j, on), mut events) in forced {
        events.sort_unstable();
        events.dedup();
        if events.len() < 2 {
            continue;
        }
        for (_, v) in events {
            b.col_indices.push(v);
            b.values.push(1.);
        }
        b.col_indices.push(j);
        b.values.push(if on { -1. } else { 1. });
        b.row_ptrs.push(b.values.len());
        b.nrows += 1;
        q.row_lower.push(f64::NEG_INFINITY);
        q.row_upper.push(if on { 0. } else { 1. });
    }
    if b.nrows == q.num_rows {
        return None;
    }
    q.num_rows = b.nrows;
    q.row_names.clear();
    q.a_matrix = b.to_csc();
    Some(q)
}

#[cfg(test)]
mod tests {
    use super::*;
    use xepa_core::{CscMatrix, Integrality};

    // Three periods. Both the first and second transitions have
    // two-period minimums. The initial state can be on or off.
    fn model(initial: f64, exclusive: bool) -> LpProblem {
        let mut p = crate::tests::periods(initial);
        let mut r = vec![];
        let mut c = vec![];
        let mut v = vec![];
        let mut lower = vec![];
        let mut upper = vec![];
        let mut add = |terms: &[(usize, f64)], lo: f64, hi: f64| {
            for &(j, w) in terms {
                r.push(lower.len());
                c.push(j);
                v.push(w);
            }
            lower.push(lo);
            upper.push(hi);
        };
        for t in 0..3 {
            let mut row = vec![(t, 1.), (3 + t, -1.), (6 + t, 1.)];
            if t > 0 {
                row.insert(0, (t - 1, -1.));
            }
            let rhs = if t == 0 { initial } else { 0. };
            add(&row, rhs, rhs);
            if exclusive {
                add(&[(3 + t, 1.), (6 + t, 1.)], f64::NEG_INFINITY, 1.);
            }
            if t < 2 {
                add(&[(t, 1.), (t + 1, 1.), (3 + t, -2.)], 0., f64::INFINITY);
                add(&[(t, 1.), (t + 1, 1.), (6 + t, 2.)], f64::NEG_INFINITY, 2.);
            }
        }
        p.num_rows = lower.len();
        p.num_cols = 9;
        p.row_lower = lower;
        p.row_upper = upper;
        p.a_matrix = CscMatrix::from_coo(&r, &c, &v, p.num_rows, 9);
        p.col_lower = vec![0.; 9];
        p.col_upper = vec![1.; 9];
        p.cost = vec![0.; 9];
        p.integrality = vec![Integrality::Binary; 9];
        p
    }
    #[test]
    fn event_cuts_preserve_all_binary_schedules() {
        for initial in [0., 1.] {
            let p = model(initial, true);
            let a = p.a_matrix.to_csr();
            let s = Schedule::recognize(&p, &a).unwrap();
            let q = windows(&p, &a, &s).unwrap();
            assert!(q.num_rows > p.num_rows);
            let b = q.a_matrix.to_csr();
            let mut checked = 0;
            for mask in 0..512u32 {
                let holds = |i| {
                    let (js, vs) = b.row_slice(i);
                    let v = js
                        .iter()
                        .zip(vs)
                        .filter(|(j, _)| mask & (1 << **j) != 0)
                        .map(|(_, w)| w)
                        .sum::<f64>();
                    q.row_lower[i] <= v && v <= q.row_upper[i]
                };
                if (0..p.num_rows).all(holds) {
                    assert!((p.num_rows..q.num_rows).all(holds));
                    checked += 1;
                }
            }
            assert!(checked >= 3);
        }
    }
    #[test]
    fn simultaneous_start_and_stop_invalidate_event_cliques() {
        let p = model(1., false);
        let a = p.a_matrix.to_csr();
        let s = Schedule::recognize(&p, &a).unwrap();
        assert!(windows(&p, &a, &s).is_none());
    }
    #[test]
    fn path_prices_enclose_enumerated_schedules() {
        use std::time::{Duration, Instant};
        let end = Instant::now() + Duration::from_secs(10);
        for initial in [0., 1.] {
            let mut p = model(initial, true);
            let a = p.a_matrix.to_csr();
            let s = Schedule::recognize(&p, &a).unwrap();
            for trial in 0..80 {
                for (j, c) in p.cost.iter_mut().enumerate() {
                    *c = ((17 * trial + j * (15 + trial)) % 23) as f64 - 11.;
                }
                p.offset = trial as f64 - 33.;
                let optimum = (0..512u32)
                    .filter_map(|m| {
                        let x: Vec<_> = (0..9).map(|j| ((m >> j) & 1) as f64).collect();
                        xepa_mip::heuristics::valid_incumbent(&p, &x)
                            .then(|| xepa_mip::heuristics::compute_objective(&p, &x))
                    })
                    .fold(f64::INFINITY, f64::min);
                let mut y = vec![0.; p.num_rows];
                let bound = crate::paths::bound(&p, &a, &s, &y, end).unwrap();
                assert!(
                    bound <= optimum && optimum - bound < 1e-9,
                    "{trial} {initial} {optimum} {bound}"
                );
                for (i, v) in y.iter_mut().enumerate() {
                    *v = if p.row_upper[i].is_finite() {
                        -0.751
                    } else {
                        1.2
                    };
                }
                let bound = crate::paths::bound(&p, &a, &s, &y, end).unwrap();
                assert!(bound <= optimum, "{trial} {initial} {optimum} {bound}");
            }
        }
        let p = model(0., false);
        let a = p.a_matrix.to_csr();
        let s = Schedule::recognize(&p, &a).unwrap();
        assert!(crate::paths::bound(&p, &a, &s, &vec![0.; p.num_rows], end).is_none());
    }
}
