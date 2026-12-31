//! A security round can insert rows and priced slack columns throughout
//! the horizon. Retain *suggestions* only. Neither a fingerprint match
//! nor a surviving integer assignment establishes a bound on a new model.
use super::*;
use std::collections::hash_map::DefaultHasher;
use std::hash::Hasher;

/// State for repeated commitment solves. No caller-owned buffers survive a solve.
#[derive(Default)]
pub struct CommitmentMemory {
    prices: Vec<(u64, f64)>,
    transfer_prices: Vec<(u64, f64)>,
    decisions: Vec<f64>,
    previous_cost: f64,
    previous_dispatch: Vec<f64>,
    pub(super) reduced: Option<LpSession>,
    hits: usize,
}

fn signatures(p: &LpProblem, a: &CsrMatrix) -> Vec<u64> {
    // Number nonsingletons independently of inserted local penalties.
    // The hash is only a lookup hint. A collision can spoil a start, but
    // prices are always re-evaluated on every original row and column.
    let mut ordinal = 0;
    let labels: Vec<_> = p
        .a_matrix
        .col_ptrs
        .windows(2)
        .map(|pair| {
            if pair[1] - pair[0] <= 1 {
                0
            } else {
                ordinal += 1;
                ordinal
            }
        })
        .collect();
    (0..p.num_rows)
        .map(|i| {
            let mut key = DefaultHasher::new();
            let (js, vs) = a.row_slice(i);
            for (&j, &v) in js.iter().zip(vs) {
                key.write_usize(labels[j]);
                key.write_u64(v.to_bits());
            }
            key.finish()
        })
        .collect()
}

impl CommitmentMemory {
    /// Try a guide-based repair only while the commitment search would
    /// still handle this model. Denser rounds need a fresh root LP.
    pub fn can_redispatch(&self, p: &LpProblem) -> bool {
        !self.prices.is_empty() && super::eligible(p)
    }

    /// Recompute a lower bound on the unrestricted current model using
    /// commitment guide prices when security rows and penalties move.
    /// Consume these hints once. Repeatedly skipping the guide can defer
    /// the next full LP until the security matrix is much more expensive.
    pub fn take_transfer_bound(&mut self, p: &LpProblem) -> Option<f64> {
        if self.transfer_prices.is_empty() || p.validate().is_err() {
            return None;
        }
        xepa_mip::transfer::reprice(p, &std::mem::take(&mut self.transfer_prices))
    }

    pub fn hits(&self) -> usize {
        self.hits
    }

    pub(super) fn record(&mut self, p: &LpProblem, a: &CsrMatrix, x: &[f64], prices: &[f64]) {
        self.transfer_prices.clear();
        self.prices.clear();
        self.decisions.clear();
        self.previous_dispatch.clear();
        if prices.len() < p.num_rows || !xepa_mip::heuristics::valid_incumbent(p, x) {
            return;
        }
        self.transfer_prices = xepa_mip::transfer::hints(p, prices);
        self.previous_dispatch.extend_from_slice(x);
        self.previous_cost = xepa_mip::heuristics::compute_objective(p, x);
        self.decisions
            .extend((0..p.num_cols).filter(|&j| int(p, j)).map(|j| x[j]));
        self.prices
            .extend(signatures(p, a).into_iter().zip(prices.iter().copied()));
        // Stable sorting preserves the relative order of duplicate rows.
        self.prices.sort_by_key(|v| v.0);
    }

    fn reprice(&self, p: &LpProblem, a: &CsrMatrix) -> Option<f64> {
        if self.prices.is_empty() || p.sense != ObjSense::Minimize {
            return None;
        }
        let keys = signatures(p, a);
        let mut order: Vec<_> = (0..p.num_rows).collect();
        order.sort_by_key(|&i| keys[i]);
        let mut prices = vec![0.; p.num_rows];
        let mut old = self.prices.iter().copied().peekable();
        for i in order {
            while old.next_if(|v| v.0 < keys[i]).is_some() {}
            if let Some((_, v)) = old.next_if(|v| v.0 == keys[i])
                && v.is_finite()
                && (v <= 0. || p.row_lower[i].is_finite())
                && (v >= 0. || p.row_upper[i].is_finite())
            {
                prices[i] = v;
            }
        }
        let (lo, hi) = xepa_mip::relaxation::implied_box(p);
        xepa_mip::relaxation::enclosed_bound(p, &prices, &lo, &hi)
    }

    pub(super) fn retry(
        &mut self,
        p: &LpProblem,
        a: &CsrMatrix,
        end: Instant,
        gap: f64,
    ) -> Option<(Vec<f64>, usize, Option<f64>)> {
        if Instant::now() >= end
            || xepa_core::execution::cancelled()
            || self.decisions.len() != p.num_integers()
            || !gap.is_finite()
            || gap <= 0.
        {
            return None;
        }
        let bound = self.reprice(p, a)?;
        // A demand, price or security change can invalidate either side
        // of the gap. Check the old point against the new model and pair
        // it only with a newly enclosed support on the unrestricted MIP.
        let x = &self.previous_dispatch;
        if x.len() == p.num_cols
            && (0..p.num_cols)
                .filter(|&j| int(p, j))
                .map(|j| x[j])
                .eq(self.decisions.iter().copied())
            && xepa_mip::heuristics::valid_incumbent(p, x)
        {
            let cost = xepa_mip::heuristics::compute_objective(p, x);
            if cost.is_finite()
                && bound <= cost
                && cost - bound <= gap * cost.abs()
                && Instant::now() < end
                && !xepa_core::execution::cancelled()
            {
                self.previous_cost = cost;
                self.hits += 1;
                return Some((x.clone(), 0, Some(bound)));
            }
        }
        // Skip expensive fixed dispatches when prices have become stale.
        if self.previous_cost - bound > self.previous_cost.abs() * gap || Instant::now() >= end {
            return None;
        }
        let mut fixed = if use_grid_guide(p) {
            grid::reserve_model(p, a).unwrap_or_else(|| p.clone())
        } else {
            p.clone()
        };
        for (j, &v) in (0..p.num_cols).filter(|&j| int(p, j)).zip(&self.decisions) {
            if v < p.col_lower[j] || v > p.col_upper[j] {
                return None;
            }
            fixed.col_lower[j] = v;
            fixed.col_upper[j] = v;
        }
        // An earlier primal exit can change subsequent security rows and
        // the final pricing basis. Keep this explicit until whole-cycle
        // gains are consistent across repeated security solves.
        let target = (std::env::var("XEPA_EARLY_DISPATCH").as_deref() == Ok("1")).then_some(
            DispatchTarget {
                original: p,
                rows: a,
                lower: bound,
                gap,
            },
        );
        let mut x = priced_dispatch_reusing(
            fixed,
            end,
            None,
            false,
            target,
            Some(&mut self.reduced),
            false,
        )?;
        x.truncate(p.num_cols);
        if !xepa_mip::heuristics::valid_incumbent(p, &x) {
            x = xepa_mip::heuristics::project_with_rows(p, a, &x, end)?;
        }
        if !xepa_mip::heuristics::valid_incumbent(p, &x) {
            return None;
        }
        let cost = xepa_mip::heuristics::compute_objective(p, &x);
        if !cost.is_finite() || bound > cost || cost - bound > gap * cost.abs() {
            return None;
        }
        if Instant::now() >= end || xepa_core::execution::cancelled() {
            return None;
        }
        self.previous_dispatch.clone_from(&x);
        self.previous_cost = cost;
        self.hits += 1;
        Some((x, 0, Some(bound)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use xepa_core::CscMatrix;

    fn demand() -> LpProblem {
        // Minimize x with x >= 2 and a binary commitment.
        LpProblem {
            name: String::new(),
            num_rows: 1,
            num_cols: 2,
            a_matrix: CscMatrix::from_raw(vec![0, 1, 1], vec![0], vec![1.], 1, 2),
            col_lower: vec![0.; 2],
            col_upper: vec![8., 1.],
            row_lower: vec![2.],
            row_upper: vec![f64::INFINITY],
            integrality: vec![Integrality::Continuous, Integrality::Binary],
            col_names: vec![],
            row_names: vec![],
            cost: vec![1., 0.],
            offset: 0.,
            sense: ObjSense::Minimize,
        }
    }

    #[test]
    fn guide_prices_recheck_the_new_objective_and_clear_on_bad_records() {
        let mut p = demand();
        let mut memory = CommitmentMemory::default();
        let a = p.a_matrix.to_csr();
        assert!(memory.take_transfer_bound(&p).is_none());
        memory.record(&p, &a, &[2., 1.], &[1.]);
        p.row_lower[0] = 4.;
        p.offset = 10.;
        let b = memory.take_transfer_bound(&p).unwrap();
        assert!(b <= 14. && b > 13.999);
        // An old price can be too high after a cost change. It must
        // be charged the entire reduced-cost residual on the new box.
        assert!(memory.take_transfer_bound(&p).is_none());
        memory.record(&p, &a, &[4., 1.], &[1.]);
        p.cost[0] = 0.;
        assert!(memory.take_transfer_bound(&p).unwrap() <= 10.);
        memory.record(&p, &a, &[4., 1.], &[1.]);
        p.col_upper[0] = f64::INFINITY;
        assert!(memory.take_transfer_bound(&p).is_none());
        p.col_upper[0] = 8.;
        memory.record(&p, &a, &[4., 1.], &[1.]);
        memory.record(&p, &a, &[4., 1.], &[]);
        assert!(memory.take_transfer_bound(&p).is_none());
    }

    #[test]
    fn early_dispatch_requires_original_rows_integer_values_and_a_valid_gap() {
        let p = demand();
        let a = p.a_matrix.to_csr();
        let end = Instant::now() + Duration::from_secs(2);
        let target = DispatchTarget {
            original: &p,
            rows: &a,
            lower: 1.99,
            gap: 0.01,
        };
        assert_eq!(target.accept(vec![2., 1., 99.], end), Some(vec![2., 1.]));
        for invalid in [
            vec![2.],
            vec![2., 0.5],
            vec![2.1, 1.],
            vec![1.995, 1.],
            vec![f64::NAN, 1.],
        ] {
            assert!(target.accept(invalid, end).is_none());
        }
        assert!(target.accept(vec![2., 1.], Instant::now()).is_none());
        let stale = DispatchTarget {
            lower: 2.1,
            ..target
        };
        assert!(stale.accept(vec![2., 1.], end).is_none());
    }

    #[test]
    fn repeated_dispatch_rechecks_both_sides_and_respects_the_deadline() {
        let mut p = demand();
        let a = p.a_matrix.to_csr();
        let mut cache = CommitmentMemory::default();
        cache.record(&p, &a, &[2., 1.], &[1.]);
        let end = Instant::now() + Duration::from_secs(2);
        assert!(cache.retry(&p, &a, Instant::now(), 0.01).is_none());
        p.offset = 10.;
        let (x, _, bound) = cache.retry(&p, &a, end, 0.01).unwrap();
        assert_eq!(x, [2., 1.]);
        assert!((bound.unwrap() - 12.).abs() < 1e-9);
        assert!(cache.reduced.is_none());
        p.row_lower[0] = 2.1;
        let (x, _, bound) = cache.retry(&p, &a, end, 0.01).unwrap();
        assert_eq!(x, [2.1, 1.]);
        assert!((bound.unwrap() - 12.1).abs() < 1e-9);
        p.cost[0] = -1.;
        assert!(cache.retry(&p, &a, end, 0.01).is_none());
        assert_eq!(cache.hits(), 2);
    }

    #[test]
    fn redispatch_keeps_a_reduced_basis_but_rechecks_changed_demands() {
        let mut p = LpProblem {
            name: String::new(),
            num_cols: 3,
            num_rows: 2,
            a_matrix: CscMatrix::from_raw(
                vec![0, 2, 4, 4],
                vec![0, 1, 0, 1],
                vec![1., 2., 2., 1.],
                2,
                3,
            ),
            cost: vec![1., 1., 0.],
            col_lower: vec![0.; 3],
            col_upper: vec![8., 8., 1.],
            row_lower: vec![2., 2.],
            row_upper: vec![f64::INFINITY; 2],
            sense: ObjSense::Minimize,
            offset: 0.,
            integrality: vec![
                Integrality::Continuous,
                Integrality::Continuous,
                Integrality::Binary,
            ],
            col_names: vec![],
            row_names: vec![],
        };
        let a = p.a_matrix.to_csr();
        let mut cache = CommitmentMemory::default();
        cache.record(&p, &a, &[2. / 3., 2. / 3., 1.], &[1. / 3.; 2]);
        let end = Instant::now() + Duration::from_secs(2);
        for load in [2.1, 2.2] {
            p.row_lower[0] = load;
            let (x, _, bound) = cache.retry(&p, &a, end, 0.01).unwrap();
            assert!((x[0] + x[1] - (load + 2.) / 3.).abs() < 1e-8);
            assert!((bound.unwrap() - x[0] - x[1]).abs() < 1e-8);
            assert!(cache.reduced.as_ref().unwrap().has_basis());
        }
    }

    #[test]
    fn inserted_security_penalties_move_columns_and_require_a_new_bound() {
        let mut p = demand();
        let mut cache = CommitmentMemory::default();
        cache.record(&p, &p.a_matrix.to_csr(), &[2., 1.], &[1.]);
        p.num_cols += 1;
        p.num_rows += 1;
        p.integrality.insert(0, Integrality::Continuous);
        p.col_lower.insert(0, 0.);
        p.col_upper.insert(0, 3.);
        p.cost.insert(0, 0.);
        p.row_lower.insert(0, -f64::INFINITY);
        p.row_upper.insert(0, 1.);
        p.a_matrix = CscMatrix::from_raw(vec![0, 1, 2, 2], vec![0, 1], vec![2., 1.], 2, 3);
        let a = p.a_matrix.to_csr();
        let end = Instant::now() + Duration::from_secs(2);
        let (x, _, bound) = cache.retry(&p, &a, end, 0.01).unwrap();
        assert!(xepa_mip::heuristics::valid_incumbent(&p, &x));
        assert_eq!(x[2], 1.);
        assert!((1.99999..=2.).contains(&bound.unwrap()));
        assert_eq!(cache.hits(), 1);
        // A cost edit and relaxed demand preserve the signatures. Even
        // a deliberate collision must not reuse the previous certificate.
        p.row_lower[1] = 0.5;
        p.cost[1] = 0.5;
        assert!(cache.reprice(&p, &a).unwrap() <= 0.25);
        assert!(cache.retry(&p, &a, end, 0.01).is_none());
        p.row_lower[1] = 2.;
        p.cost[1] = 1.;
        p.col_upper[2] = 0.;
        assert!(cache.retry(&p, &a, end, 0.01).is_none());
        assert_eq!(cache.hits(), 1);
    }
}
