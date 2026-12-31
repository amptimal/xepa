//! Project mixed covering rows onto their integer support.
//!
//! For Ax + By >= d with x nonnegative continuous, y nonnegative
//! integer and d positive, a nonnegative combination with lambda A <= 0
//! implies that at least one positive column of lambda B must be used.
//! An auxiliary LP proposes sparse combinations. Its status, objective
//! and numerical residuals have no authority to add a cut.
use super::*;
use std::collections::BTreeSet;
use xepa_core::{CscMatrix, CsrMatrix};
use xepa_simplex::{SimplexConfig, SimplexStatus, session::LpSession};

struct Side {
    i: usize,
    sign: f64,
    ids: Vec<usize>,
}

fn certify(
    p: &LpProblem,
    a: &CsrMatrix,
    sides: &[Side],
    weights: &[f64],
    x: &[f64],
) -> Option<Cut> {
    if weights.len() != sides.len() || weights.iter().any(|w| !w.is_finite()) {
        return None;
    }
    let peak = weights.iter().copied().fold(0., f64::max);
    if !peak.is_finite() || peak <= 0. {
        return None;
    }
    // Each proposed weight is replaced by a nonnegative integer. Round
    // each signed matrix coefficient toward +infinity on a dyadic grid.
    // The recomputed sum upper bounds the true coefficient for x >= 0.
    let smallest = weights
        .iter()
        .copied()
        .filter(|&v| v > peak * 1e-6)
        .fold(peak, f64::min);
    let base = (1..=32)
        .map(|d| d as f64 / smallest)
        .find(|f| {
            weights
                .iter()
                .all(|&v| (v * f - (v * f).round()).abs() < 1e-6)
        })
        .unwrap_or(1048576. / peak);
    let mut sum = vec![0i128; p.num_cols];
    let mut active = false;
    for (s, &w) in sides.iter().zip(weights) {
        let q = (w * base).round() as i128;
        if q <= 0 {
            continue;
        }
        if s.sign.abs() != 1. {
            return None;
        }
        let rhs = if s.sign > 0. {
            p.row_lower[s.i]
        } else {
            -p.row_upper[s.i]
        };
        if !rhs.is_finite() || rhs <= 0. {
            return None;
        }
        active = true;
        let (js, vs) = a.row_slice(s.i);
        for (&j, &v) in js.iter().zip(vs) {
            if !p.col_lower[j].is_finite()
                || p.col_lower[j] < 0.
                || !v.is_finite()
                || v.abs() > 1e10
            {
                return None;
            }
            let c = (v * s.sign * 4294967296.).ceil() as i128;
            sum[j] = sum[j].checked_add(c.checked_mul(q)?)?;
        }
    }
    if !active {
        return None;
    }
    let mut indices = vec![];
    for (j, c) in sum.into_iter().enumerate() {
        if c <= 0 || p.col_upper[j] == 0. {
            continue;
        }
        if p.integrality[j] == Integrality::Continuous {
            return None;
        }
        indices.push(j);
    }
    if indices.is_empty() || indices.len() > 64 {
        return None;
    }
    let violation = 1. - indices.iter().map(|&j| x[j]).sum::<f64>();
    let n = indices.len();
    (violation > 1e-5).then(|| Cut {
        indices,
        coefficients: vec![1.; n],
        rhs: 1.,
        sense: cuts::CutSense::Ge,
        efficacy: violation / (n as f64).sqrt(),
        cut_type: cuts::CutType::Cover,
        age: 0,
    })
}

pub(super) fn projected(p: &LpProblem, a: &CsrMatrix, x: &[f64], end: Instant) -> Vec<Cut> {
    if p.num_rows > 12000
        || p.num_cols > 16000
        || p.a_matrix.nnz() > 150000
        || p.num_integers() == p.num_cols
        || Instant::now() >= end
    {
        return vec![];
    }
    // Seek lambda >= 0, sum(lambda)=1, A^T lambda <= 0. A low
    // support cost favors integer columns close to zero in the LP.
    // The cap bounds the size of the auxiliary simplex basis.
    let mut sides = vec![];
    let mut map = vec![usize::MAX; p.num_cols];
    let mut m = 1;
    for i in 0..p.num_rows {
        if i % 256 == 0 && (Instant::now() >= end || xepa_core::execution::cancelled()) {
            return vec![];
        }
        let (js, vs) = a.row_slice(i);
        if js.len() < 2 || js.len() > 80 || js.iter().any(|&j| p.col_lower[j] < 0.) {
            continue;
        }
        for (sign, d) in [(1., p.row_lower[i]), (-1., -p.row_upper[i])] {
            if d <= 1e-9 || !d.is_finite() {
                continue;
            }
            let mut ids = vec![];
            let mut cont = vec![];
            let mut mass = 0.;
            for (&j, &v) in js.iter().zip(vs) {
                if p.col_upper[j] == 0. {
                    continue;
                }
                if p.integrality[j] != Integrality::Continuous {
                    if v * sign > 0. {
                        ids.push(j);
                        mass += x[j]
                    }
                } else {
                    if v * sign > 0. && p.a_matrix.col_slice(j).0.len() == 1 {
                        mass = 1.;
                        break;
                    }
                    cont.push(j)
                }
            }
            if mass >= 0.99999 || cont.is_empty() || ids.len() > 8 {
                continue;
            }
            for j in cont {
                if map[j] == usize::MAX {
                    map[j] = m;
                    m += 1;
                }
            }
            if m > 256 || sides.len() >= 4096 {
                return vec![];
            }
            sides.push(Side { i, sign, ids })
        }
    }
    let n = sides.len();
    if n < 4 || n < m || sides.iter().filter(|s| !s.ids.is_empty()).count() < 3 {
        return vec![];
    }
    let (mut row, mut col, mut val) = (vec![], vec![], vec![]);
    let mut cost = vec![];
    for (k, s) in sides.iter().enumerate() {
        let (js, vs) = a.row_slice(s.i);
        for (&j, &v) in js.iter().zip(vs) {
            if map[j] != usize::MAX {
                row.push(map[j]);
                col.push(k);
                val.push(s.sign * v)
            }
        }
        row.push(0);
        col.push(k);
        val.push(1.);
        cost.push(1e-4 + cost_at(s, x));
    }
    let mut lo = vec![f64::NEG_INFINITY; m];
    lo[0] = 1.;
    let mut hi = vec![0.; m];
    hi[0] = 1.;
    let q = LpProblem {
        name: String::new(),
        num_cols: n,
        num_rows: m,
        cost,
        offset: 0.,
        sense: ObjSense::Minimize,
        a_matrix: CscMatrix::from_coo(&row, &col, &val, m, n),
        row_lower: lo,
        row_upper: hi,
        col_lower: vec![0.; n],
        col_upper: vec![f64::INFINITY; n],
        integrality: vec![Integrality::Continuous; n],
        col_names: vec![],
        row_names: vec![],
    };
    let mut lp = LpSession::new(q);
    let mut seen = BTreeSet::new();
    let mut result = vec![];
    for turn in 0..96 {
        if result.len() >= 32 {
            break;
        }
        let remaining = end.saturating_duration_since(Instant::now());
        if remaining.is_zero() || xepa_core::execution::cancelled() {
            break;
        }
        let r = lp.solve(SimplexConfig {
            max_iterations: 500,
            time_limit: remaining.as_secs_f64(),
            use_perturbation: false,
            ..Default::default()
        });
        if r.status != SimplexStatus::Optimal {
            break;
        }
        if let Some(c) = certify(p, a, &sides, &r.x, x)
            && seen.insert(c.indices.clone())
        {
            result.push(c)
        }
        // Retire a contributor only in this auxiliary model. Alternate
        // high-weight and low-weight contributors to vary the support.
        let Some((k, _)) =
            r.x.iter()
                .enumerate()
                .filter(|(_, v)| **v > 1e-8)
                .max_by(|(i, a), (j, b)| {
                    let penalty = |i: usize, v: f64| {
                        v * (0.01 + cost_at(&sides[i], x))
                            * if turn % 3 != 0 { 1. } else { 1. / (v * v) }
                    };
                    penalty(*i, **a).total_cmp(&penalty(*j, **b))
                })
        else {
            break;
        };
        if r.x[k] <= 0. {
            break;
        }
        lp.set_col_bounds(k, 0., 0.);
    }
    result
}

fn cost_at(s: &Side, x: &[f64]) -> f64 {
    s.ids.iter().map(|&j| x[j].max(0.)).sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn model() -> LpProblem {
        // Pairing one lower side and one negated upper side eliminates t.
        // The four possible pairs require one nonzero member in each.
        LpProblem::from_owned_mps(xepa_core::mps::parse_mps_str(
            "NAME t\nROWS\n N obj\n G a\n G b\n L c\n L d\nCOLUMNS\n x obj 1 a 5\n y obj 1 b 5\n z obj 1 c -5\n w obj 1 d -5\n t a 1 b 1\n t c 1 d 1\nRHS\n r a 1 b 1\n r c -1 d -1\nBOUNDS\n BV b x\n BV b y\n BV b z\n BV b w\n UP b t 4\nENDATA\n"
        ).unwrap())
    }

    #[test]
    fn auxiliary_support_cuts_separate_and_preserve_every_integer_completion() {
        let p = model();
        let a = p.a_matrix.to_csr();
        let x = [0., 0., 0.4, 0.4, 1.];
        let cuts = projected(&p, &a, &x, Instant::now() + Duration::from_secs(2));
        assert!(!cuts.is_empty());
        for c in cuts {
            assert!(c.is_violated_by(&x));
            assert_eq!(c.indices.len(), 2);
            for bits in 0..16 {
                let mut point = [0.; 5];
                for (k, v) in point[..4].iter_mut().enumerate() {
                    *v = ((bits >> k) & 1) as f64;
                }
                for v in [0., 1., 4.] {
                    point[4] = v;
                    if is_integer_feasible(&p, &point) {
                        assert!(c.is_satisfied_by(&point))
                    }
                }
            }
        }
        assert!(projected(&p, &a, &x, Instant::now()).is_empty());
    }

    #[test]
    fn a_tiny_residual_cannot_be_discarded_on_an_unbounded_column() {
        let mut p = model();
        let s = [
            Side {
                i: 0,
                sign: 1.,
                ids: vec![0],
            },
            Side {
                i: 2,
                sign: -1.,
                ids: vec![2],
            },
        ];
        let x = [0.; 5];
        let check = |p: &LpProblem, w: &[f64]| certify(p, &p.a_matrix.to_csr(), &s, w, &x);
        p.col_upper[4] = f64::INFINITY;
        assert!(check(&p, &[1., 1.]).is_some());
        assert!(check(&p, &[f64::NAN, 1.]).is_none());
        assert!(check(&p, &[1., 0.]).is_none());
        let i = p.a_matrix.col_ptrs[4];
        p.a_matrix.values[i] = 1.0_f64.next_up();
        assert!(check(&p, &[1., 1.]).is_none());
        p.a_matrix.values[i] = 1.;
        p.col_lower[4] = -1.;
        assert!(check(&p, &[1., 1.]).is_none());
        p.col_lower[4] = 0.;
        p.row_lower[0] = 0.;
        assert!(check(&p, &[1., 1.]).is_none());
    }

    #[test]
    fn root_proof_matches_enumeration_and_respects_cut_switch() {
        for enabled in [true, false] {
            let mut solver = MipSolver::with_config(
                model(),
                MipConfig {
                    cuts_enabled: enabled,
                    heuristics_enabled: false,
                    ..Default::default()
                },
            );
            let result = solver.solve();
            assert_eq!(result.status, MipStatus::Optimal);
            assert!((result.solution.unwrap().objective - 2.).abs() < 1e-7);
            assert!(result.lower_bound <= 2. + 1e-7);
            assert_eq!(result.stats.root_relaxation.is_some(), enabled);
            if !enabled {
                assert_eq!(result.stats.projected_covers, 0)
            }
        }
    }
}

// Aggregate balance rows with nonnegative lower sides into a positive-demand
// inequality. Every positive term left in the sum must either be integral
// or have a proven implication x_j > 0 => y_k >= 1. Then sum y_k >= 1,
// counting a shared switch once. Growth scores only choose rows. The sign
// of each coefficient is computed exactly, independently of those scores.
pub(super) fn activation_covers(p: &LpProblem, a: &CsrMatrix, x: &[f64], end: Instant) -> Vec<Cut> {
    let n = p.num_cols;
    if n > 30000
        || p.num_rows > 30000
        || p.a_matrix.nnz() > 300000
        || p.num_integers() == 0
        || p.num_integers() == n
        || Instant::now() >= end
    {
        return Vec::new();
    }
    let integral = |j: usize| p.integrality[j] != Integrality::Continuous;
    let mut switch: Vec<_> = (0..n).map(|j| integral(j).then_some(j)).collect();
    let mut any = false;
    for i in 0..p.num_rows {
        let (js, vs) = a.row_slice(i);
        if js.len() != 2 {
            continue;
        }
        for t in 0..2 {
            let (j, k) = (js[t], js[1 - t]);
            if integral(j)
                || !integral(k)
                || p.col_lower[k].is_nan()
                || p.col_lower[k] < 0.
                || !vs[0].is_finite()
                || !vs[1].is_finite()
            {
                continue;
            }
            if (vs[t] > 0. && vs[1 - t] < 0. && p.row_upper[i] <= 0.)
                || (vs[t] < 0. && vs[1 - t] > 0. && p.row_lower[i] >= 0.)
            {
                switch[j] = Some(k);
                any = true;
            }
        }
    }
    if !any {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut seen = BTreeSet::new();
    for sign in [1., -1.] {
        let mut sources = vec![];
        let mut cancel = vec![None; n];
        for i in 0..p.num_rows {
            let d = if sign > 0. {
                p.row_lower[i]
            } else {
                -p.row_upper[i]
            };
            if !d.is_finite() || d < 0. {
                continue;
            }
            let (js, vs) = a.row_slice(i);
            // 300,000 entries times 2^30 stays strictly below i64::MAX.
            if js.len() < 2
                || js.len() > 128
                || js
                    .iter()
                    .any(|&j| p.col_lower[j].is_nan() || p.col_lower[j] < 0.)
                || vs
                    .iter()
                    .any(|&v| v.abs() > 1_073_741_824. || v.fract() != 0.)
            {
                continue;
            }
            if d >= 1e-5 {
                sources.push(i);
            }
            if p.row_lower[i] == p.row_upper[i] {
                for (&j, &v) in js.iter().zip(vs) {
                    if v * sign < 0. && !integral(j) {
                        cancel[j] = Some(i);
                    }
                }
            }
        }
        if sources.is_empty() || !cancel.iter().any(Option::is_some) {
            continue;
        }
        let mut sum = vec![0i64; n];
        let mut used = vec![false; p.num_rows];
        // Grow from each demand until a positive term cannot be
        // eliminated. Share residual costs across sources to expose
        // overlaps. Later passes contract high-LP-value terms first.
        for pass in 0..10 {
            let mut weights: Vec<_> = (0..n)
                .map(|j| {
                    if x[j] >= 1. - 1e-7 {
                        0.
                    } else {
                        let c = p.cost[j].max(1.);
                        match pass {
                            2 => 1.,
                            3 => c * (1. - x[j].clamp(0., 1.)),
                            4 => 1. - x[j].clamp(0., 1.),
                            5 => c.sqrt(),
                            6..=9 if x[j] > [1e-7, 0.1, 0.33, 0.66][pass - 6] => 0.,
                            _ => c,
                        }
                    }
                })
                .collect();
            if pass % 2 == 1 {
                sources.reverse();
            }
            for &source in sources.iter().take(64) {
                used.fill(false);
                sum.fill(0);
                let mut frontier = BTreeSet::new();
                let mut pending = vec![source];
                for _ in 0..256 {
                    if out.len() >= 256
                        || Instant::now() >= end
                        || xepa_core::execution::cancelled()
                    {
                        return out;
                    }
                    for i in pending.drain(..) {
                        if used[i] {
                            continue;
                        }
                        used[i] = true;
                        let (js, vs) = a.row_slice(i);
                        for (&j, &v) in js.iter().zip(vs) {
                            sum[j] += (v * sign) as i64;
                            if sum[j] > 0 && p.col_upper[j] > 0. {
                                frontier.insert(j);
                            } else {
                                frontier.remove(&j);
                            }
                        }
                    }
                    let mut ids = BTreeSet::new();
                    for &j in &frontier {
                        if let Some(k) = switch[j]
                            && weights[k] > 0.
                        {
                            ids.insert(k);
                        } else if let Some(i) = cancel[j]
                            && !used[i]
                        {
                            pending.push(i);
                        } else {
                            ids.clear();
                            pending.clear();
                            break;
                        }
                    }
                    if !pending.is_empty() {
                        continue;
                    }
                    if ids.is_empty() {
                        break;
                    }
                    let step = ids
                        .iter()
                        .map(|&j| weights[j])
                        .fold(f64::INFINITY, f64::min);
                    for &j in &ids {
                        weights[j] -= step;
                    }
                    if ids.len() > 128 {
                        continue;
                    }
                    let violation = 1. - ids.iter().map(|&j| x[j]).sum::<f64>();
                    if violation > 1e-5 && seen.insert(ids.clone()) {
                        let len = ids.len();
                        out.push(Cut {
                            indices: ids.into_iter().collect(),
                            coefficients: vec![1.; len],
                            sense: cuts::CutSense::Ge,
                            rhs: 1.,
                            efficacy: violation / (len as f64).sqrt(),
                            cut_type: cuts::CutType::Cover,
                            age: 0,
                        });
                    }
                }
            }
        }
    }
    out
}

// Opening a partially used switch can make the cut LP point feasible.
// Near integrality, rounding can instead strand a small amount of flow.
// Reoptimize continuous recourse on the uncut matrix in that case. This
// trial neither replaces the tree basis nor contributes a dual bound.
pub(super) fn recover(p: &LpProblem, x: &[f64], best: f64, end: Instant) -> Option<Vec<f64>> {
    if Instant::now() >= end || xepa_core::execution::cancelled() {
        return None;
    }
    let mut rounded = x.to_vec();
    let mut near = true;
    for (j, v) in rounded.iter_mut().enumerate() {
        if p.integrality[j] == Integrality::Continuous {
            continue;
        }
        if (*v - v.round()).abs() <= 1e-6 {
            *v = v.round();
        } else {
            near = false;
            *v = v.ceil();
        }
        if *v < p.col_lower[j] || *v > p.col_upper[j] {
            return None;
        }
    }
    if compute_objective(p, &rounded) >= best {
        return None;
    }
    if let Some(point) = heuristics::refine_recourse(p, &rounded, true) {
        return Some(point);
    }
    if !near
        || p.num_cols > 30000
        || p.num_rows > 30000
        || p.a_matrix.nnz() > 300000
        || Instant::now() >= end
    {
        return None;
    }
    let mut q = p.clone();
    for (j, &v) in rounded.iter().enumerate() {
        if p.integrality[j] != Integrality::Continuous {
            q.col_lower[j] = v;
            q.col_upper[j] = v;
        }
    }
    let mut lp = LpSession::new(q);
    let remaining = end.saturating_duration_since(Instant::now());
    if remaining.is_zero() {
        return None;
    }
    let r = lp.solve(SimplexConfig {
        time_limit: remaining.as_secs_f64(),
        max_iterations: 1000,
        use_perturbation: false,
        ..Default::default()
    });
    if r.status != SimplexStatus::Optimal {
        return None;
    }
    heuristics::refine_recourse(p, &r.x, false)
}

#[cfg(test)]
mod activation_tests {
    use super::*;

    // Either a + b supplies the demand through t, or c supplies it directly.
    // An equality transfers demand with no RHS of its own.
    fn instance(shared: bool, sign: f64) -> LpProblem {
        let mut p=LpProblem::from_owned_mps(xepa_core::mps::parse_mps_str(
            "NAME t\nROWS\n N obj\n G demand\n E balance\n L ua\n L ub\n L uc\nCOLUMNS\n a balance 1 ua 1\n b balance 1 ub 1\n c demand 1 uc 1\n t demand 1 balance -1\n y obj 2 ua -2\n z obj 4 ub -2\n w obj 6 uc -2\nRHS\n r demand 1\nBOUNDS\n BV b y\n BV b z\n BV b w\nENDATA\n"
        ).unwrap());
        if shared {
            // Use y as the common switch for a and b.
            p.a_matrix = CscMatrix::from_coo(
                &[1, 2, 1, 3, 0, 4, 0, 1, 2, 3, 4],
                &[0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 6],
                &[1., 1., 1., 1., 1., 1., 1., -1., -2., -2., -2.],
                5,
                7,
            );
        }
        if sign < 0. {
            for v in &mut p.a_matrix.values {
                *v = -*v;
            }
            for (lo, hi) in p.row_lower.iter_mut().zip(&mut p.row_upper) {
                (*lo, *hi) = (-*hi, -*lo);
            }
        }
        p
    }
    fn separate(p: &LpProblem) -> Vec<Cut> {
        activation_covers(
            p,
            &p.a_matrix.to_csr(),
            &[0.; 7],
            Instant::now() + Duration::from_secs(2),
        )
    }

    #[test]
    fn balance_covers_preserve_every_completion_in_both_orientations() {
        for sign in [1., -1.] {
            for shared in [false, true] {
                let p = instance(shared, sign);
                let cuts = separate(&p);
                assert_eq!(cuts.len(), 1);
                assert_eq!(
                    cuts[0].indices,
                    if shared { vec![4, 6] } else { vec![4, 5, 6] }
                );
                for code in 0..8 * 27 {
                    let (a, b, c) = (
                        (code % 3) as f64,
                        (code / 3 % 3) as f64,
                        (code / 9 % 3) as f64,
                    );
                    let v = code / 27;
                    let x = [
                        a,
                        b,
                        c,
                        a + b,
                        (v & 1) as f64,
                        ((v >> 1) & 1) as f64,
                        (v >> 2) as f64,
                    ];
                    if is_integer_feasible(&p, &x) {
                        assert!(cuts.iter().all(|cut| cut.is_satisfied_by(&x)));
                    }
                }
                assert!(
                    activation_covers(&p, &p.a_matrix.to_csr(), &[0.; 7], Instant::now())
                        .is_empty()
                );
            }
        }
    }

    #[test]
    fn activation_proof_rejects_unlinked_terms_and_inexact_cancellation() {
        let mut p = instance(false, 1.);
        p.row_upper[2] = 1e-12;
        assert!(separate(&p).is_empty());
        p.row_upper[2] = 0.;
        p.col_lower[4] = -1.;
        assert!(separate(&p).is_empty());
        p.col_lower[4] = 0.;
        let start = p.a_matrix.col_ptrs[3];
        p.a_matrix.values[start] = 1.0_f64.next_up();
        assert!(separate(&p).is_empty());
    }

    #[test]
    fn repair_can_reroute_a_stranded_flow_without_mutating_the_model() {
        let p = instance(false, 1.);
        // The tiny flow on b becomes impossible after z is rounded to
        // zero. Both a and b must change while the balance stays tight.
        let x = [1. - 1.5e-6, 1.5e-6, 0., 1., 1., 0.75e-6, 0.];
        let end = Instant::now() + Duration::from_secs(2);
        assert!(heuristics::refine_recourse(&p, &x, true).is_none());
        let fixed = recover(&p, &x, f64::INFINITY, end).unwrap();
        assert!(is_integer_feasible(&p, &fixed));
        assert_eq!(&fixed[4..], &[1., 0., 0.]);
        assert_eq!(compute_objective(&p, &fixed), 2.);
        assert_eq!(p.col_upper[5], 1.);
        assert!(recover(&p, &x, 1., end).is_none());
        assert!(recover(&p, &x, f64::INFINITY, Instant::now()).is_none());
        // With all switches rounded off no repair is possible.
        assert!(recover(&p, &[0.; 7], f64::INFINITY, end).is_none());
    }
}
