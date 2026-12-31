use xepa_bindings::*;

fn allocation() -> XepaModel {
    XepaModel {
        name: "allocation".into(),
        num_cols: 2,
        num_rows: 1,
        a_matrix: CscMatrix::from_raw(vec![0, 1, 2], vec![0, 0], vec![1.; 2], 1, 2),
        row_lower: vec![4.],
        row_upper: vec![4.],
        col_lower: vec![0.; 2],
        col_upper: vec![3., 4.],
        cost: vec![1., 2.],
        integrality: vec![Integrality::Continuous; 2],
        offset: 0.,
        sense: ObjSense::Minimize,
        row_names: vec![],
        col_names: vec![],
    }
}

fn close(a: f64, b: f64) {
    assert!((a - b).abs() < 1e-7, "{a} != {b}");
}

#[test]
fn lp_reprice_append_and_restore() {
    let mut lp = XepaLpSession::new(allocation()).unwrap();
    let first = lp.solve(Default::default()).unwrap();
    close(first.objective, 5.);
    close(first.row_dual[0], 2.);
    close(first.col_dual[0], -1.);
    let (cols, rows) = first.basis.unwrap();
    let mut other = XepaLpSession::new(allocation()).unwrap();
    assert!(other.set_basis(&cols, &rows));
    other.change_cost(0, 3.).unwrap();
    close(other.solve(Default::default()).unwrap().objective, 8.);
    lp.change_bounds(0, 0., 2.).unwrap();
    close(lp.solve(Default::default()).unwrap().objective, 6.);
    let row = CscMatrix::from_raw(vec![0, 1, 1], vec![0], vec![1.], 1, 2);
    lp.add_rows(&row, &[f64::NEG_INFINITY], &[1.]).unwrap();
    close(lp.solve(Default::default()).unwrap().objective, 7.);
    assert!(lp.change_bounds(2, 0., 1.).is_err());
    assert!(lp.change_cost(0, f64::NAN).is_err());
}

#[test]
fn qp_shift_flip_and_free_column_prices() {
    for (lo, hi) in [
        (0., 6.),
        (1., 5.),
        (f64::NEG_INFINITY, 6.),
        (f64::NEG_INFINITY, f64::INFINITY),
    ] {
        let mut p = allocation();
        p.col_lower[0] = lo;
        p.col_upper[0] = hi;
        p.cost.fill(0.);
        p.offset = 7.;
        let r = quadratic::solve_diagonal(p, &[1., 3.], Default::default()).unwrap();
        close(r.x[0], 3.);
        close(r.x[1], 1.);
        close(r.objective, 13.);
        close(r.row_dual[0], 3.);
        close(r.bound, 13.);
        assert!(r.basis.is_none());
    }
}

#[test]
fn qp_fixed_and_invalid_domains() {
    let mut p = allocation();
    p.col_lower[0] = 3.;
    let opts = XepaOptions::default();
    assert!(quadratic::solve_diagonal(p.clone(), &[-1., 1.], opts).is_err());
    assert!(quadratic::solve_diagonal(p.clone(), &[1.], opts).is_err());
    let r = quadratic::solve_diagonal(p, &[1., 3.], opts).unwrap();
    close(r.objective, 11.);
    close(r.row_dual[0], 5.);
}

#[test]
fn mip_maximize_recomputes_start_and_bound_with_offset() {
    let mut p = allocation();
    p.sense = ObjSense::Maximize;
    p.offset = -2.;
    p.integrality.fill(Integrality::Integer);
    let r = solve(
        p,
        Default::default(),
        Some(&[3., 1.]),
        Some(&mut |_, _, _| false),
    )
    .unwrap();
    assert_eq!(r.status, Status::Optimal);
    close(r.objective, 6.);
    close(r.bound, 6.);
    assert!(r.row_dual.is_empty());
}

#[test]
fn delayed_rows_are_atomic_and_invalidate_old_integer_starts() {
    let mut p = allocation();
    p.integrality.fill(Integrality::Integer);
    let mut session = XepaMipSession::new(p).unwrap();
    session.set_start(vec![3., 1.]).unwrap();
    let cut = LinearRow {
        entries: vec![(0, 1.)],
        lower: f64::NEG_INFINITY,
        upper: 1.,
    };
    let invalid = LinearRow {
        entries: vec![(2, 1.)],
        ..cut.clone()
    };
    assert!(session.add_rows(&[cut.clone(), invalid]).is_err());
    assert_eq!(session.model().num_rows, 1);
    let result = session
        .solve_with_separation(Default::default(), |x| {
            Ok(if x[0] > 1. { vec![cut.clone()] } else { vec![] })
        })
        .unwrap();
    close(result.objective, 7.);
    assert_eq!(session.model().num_rows, 2);
    session.change_coeff(1, 0, 0.5).unwrap();
    close(session.solve(Default::default()).unwrap().objective, 6.);
    assert!(
        session
            .solve_with_separation(Default::default(), |_| Ok(vec![LinearRow {
                upper: 9.,
                ..cut.clone()
            }]))
            .is_err()
    );
}

#[test]
fn weakly_active_quadratic_bound_requires_original_kkt_check() {
    let mut p = allocation();
    p.cost.fill(0.);
    let r = quadratic::solve_diagonal(p, &[1., 3.], Default::default()).unwrap();
    close(r.x[0], 3.);
    close(r.row_dual[0], 3.);
}

#[test]
fn mixed_quadratic_tangents_match_exhaustive_integer_optimum() {
    for c in -8..=8 {
        let mut p = allocation();
        p.col_lower[0] = -3.;
        p.col_upper[1] = 7.;
        p.integrality[0] = Integrality::Integer;
        p.cost = vec![c as f64, 1.];
        p.offset = -9.;
        let expected = (-3..=3)
            .map(|i| {
                let x = i as f64;
                let y = 4. - x;
                (c as f64 + x) * x + (1. + 0.5 * y) * y - 9.
            })
            .fold(f64::INFINITY, f64::min);
        let result = quadratic::solve_mixed_diagonal(
            p,
            &[2., 1.],
            XepaOptions {
                gap: 0.,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(
            matches!(result.status, Status::Optimal | Status::Feasible),
            "c={c}, {result:?}"
        );
        assert_eq!(
            result.status == Status::Optimal,
            result.objective - result.bound <= 1e-8
        );
        close(result.objective, expected);
        close(result.bound, expected);
        assert_eq!(result.x.len(), 2);
        assert!(result.row_dual.is_empty());
    }
}

#[test]
fn rejected_singular_basis_keeps_factors_and_pending_rows() {
    let mut lp = XepaLpSession::new(allocation()).unwrap();
    let opts = XepaOptions::default();
    lp.solve(opts).unwrap();
    // Both structural columns would be basic for two duplicate rows.
    // Cardinality is correct, but the proposed basis has rank one.
    let row = CscMatrix::from_coo(&[0, 0], &[0, 1], &[1., 1.], 1, 2);
    lp.add_rows(&row, &[4.], &[4.]).unwrap();
    let old = lp.basis_codes().unwrap();
    assert!(lp.set_basis_codes(&[0, 0], &[3, 3]).is_err());
    assert_eq!(lp.basis_codes().unwrap(), old);
    let result = lp.solve(opts).unwrap();
    close(result.objective, 5.);
    assert_eq!(result.iterations, 0);
    let old = lp.basis_codes().unwrap();
    assert!(lp.set_basis_codes(&[0, 0], &[3, 3]).is_err());
    assert_eq!(lp.basis_codes().unwrap(), old);
    assert_eq!(lp.solve(opts).unwrap().iterations, 0);
}

#[test]
fn basis_codes_follow_bounds_and_signed_row_sides() {
    let mut p = allocation();
    p.row_upper[0] = f64::INFINITY;
    let mut lp = XepaLpSession::new(p).unwrap();
    lp.set_basis_codes(&[2, 0], &[1]).unwrap();
    assert!(lp.set_basis_codes(&[2, 0], &[2]).is_err());
    assert_eq!(lp.basis_codes().unwrap(), (vec![2, 0], vec![1]));
    assert_eq!(lp.solve(Default::default()).unwrap().iterations, 0);
    for (lo, hi, code) in [
        (3., 3., 3),
        (f64::NEG_INFINITY, 3., 2),
        (f64::NEG_INFINITY, f64::INFINITY, 4),
        (0., f64::INFINITY, 1),
    ] {
        lp.change_bounds(0, lo, hi).unwrap();
        let (c, r) = lp.basis_codes().unwrap();
        assert_eq!(c[0], code);
        lp.set_basis_codes(&c, &r).unwrap();
    }
}

fn integer_session() -> XepaMipSession {
    let mut p = allocation();
    p.integrality.fill(Integrality::Integer);
    XepaMipSession::new(p).unwrap()
}

fn cap_first(upper: f64) -> LinearRow {
    LinearRow {
        entries: vec![(0, 1.)],
        lower: f64::NEG_INFINITY,
        upper,
    }
}

#[test]
fn callback_separates_rejected_start_and_checks_terminal_incumbent() {
    #[derive(Default)]
    struct Security {
        costs: Vec<f64>,
        elapsed: f64,
    }
    impl XepaCallback for Security {
        fn on_mip_progress(&mut self, e: MipProgressEvent) -> CallbackAction {
            assert!(e.seconds >= self.elapsed);
            assert_ne!(e.incumbent, 5.);
            self.elapsed = e.seconds;
            CallbackAction::Continue
        }

        fn on_mip_incumbent(&mut self, x: &[f64], z: f64) -> Result<Vec<LinearRow>, String> {
            close(x[0] + 2. * x[1], z);
            self.costs.push(z);
            Ok(if x[0] > 1. {
                vec![cap_first(1.)]
            } else {
                vec![]
            })
        }
    }
    let mut session = integer_session();
    session.set_start(vec![3., 1.]).unwrap();
    let mut callback = Security::default();
    let answer = session
        .solve_with_callback(Default::default(), &mut callback)
        .unwrap();
    assert_eq!(callback.costs.first(), Some(&5.));
    assert_eq!(callback.costs.last(), Some(&7.));
    assert_eq!(answer.status, Status::Optimal);
    close(answer.objective, 7.);
    close(answer.bound, 7.);
    assert_eq!(session.model().num_rows, 2);
}

#[test]
fn callback_adds_integer_valid_cut_from_fractional_node() {
    struct RoundDown(bool);
    impl XepaCallback for RoundDown {
        fn on_mip_node_lp(&mut self, x: &[f64]) -> Result<Vec<LinearRow>, String> {
            if x[0] > 2. {
                self.0 = true;
                return Ok(vec![cap_first(2.)]);
            }
            Ok(vec![])
        }
    }
    let mut p = allocation();
    p.integrality[0] = Integrality::Integer;
    p.col_upper[0] = 2.5;
    let mut session = XepaMipSession::new(p).unwrap();
    let mut callback = RoundDown(false);
    let result = session
        .solve_with_callback(
            XepaOptions {
                threads: 2,
                ..Default::default()
            },
            &mut callback,
        )
        .unwrap();
    assert!(callback.0);
    assert_eq!(session.model().num_rows, 2);
    assert_eq!(result.status, Status::Optimal);
    close(result.objective, 6.);
}

#[test]
fn callback_interrupt_and_injection_respect_original_maximize_units() {
    struct Handler(CallbackAction);
    impl XepaCallback for Handler {
        fn on_mip_progress(&mut self, e: MipProgressEvent) -> CallbackAction {
            assert!(e.incumbent <= e.bound);
            if matches!(self.0, CallbackAction::Interrupt) {
                close(e.incumbent, 6.);
            }
            std::mem::take(&mut self.0)
        }
    }
    let mut p = allocation();
    p.sense = ObjSense::Maximize;
    p.offset = -2.;
    p.integrality.fill(Integrality::Integer);
    let mut session = XepaMipSession::new(p).unwrap();
    let action = CallbackAction::InjectIncumbent(vec![0., 4.]);
    let result = session
        .solve_with_callback(Default::default(), &mut Handler(action))
        .unwrap();
    close(result.objective, 6.);
    let result = session
        .solve_with_callback(Default::default(), &mut Handler(CallbackAction::Interrupt))
        .unwrap();
    assert_eq!(result.status, Status::Feasible);
    close(result.objective, 6.);
}

#[test]
fn callback_invalid_inputs_never_change_the_model() {
    struct Invalid(bool);
    impl XepaCallback for Invalid {
        fn on_mip_progress(&mut self, _: MipProgressEvent) -> CallbackAction {
            CallbackAction::InjectIncumbent(vec![f64::NAN])
        }
        fn on_mip_incumbent(&mut self, _: &[f64], _: f64) -> Result<Vec<LinearRow>, String> {
            if self.0 {
                Ok(vec![cap_first(1.), cap_first(f64::NAN)])
            } else {
                Ok(vec![])
            }
        }
    }
    let mut s = integer_session();
    for invalid_cut in [false, true] {
        s.set_start(vec![3., 1.]).unwrap();
        assert!(
            s.solve_with_callback(Default::default(), &mut Invalid(invalid_cut))
                .is_err()
        );
        assert_eq!(s.model().num_rows, 1);
    }
    close(s.solve(Default::default()).unwrap().objective, 5.);
}

#[test]
fn rejected_callback_point_cannot_escape_when_cancelled() {
    use std::sync::atomic::Ordering;
    use xepa_core::execution;

    struct Reject;
    impl XepaCallback for Reject {
        fn on_mip_incumbent(&mut self, _: &[f64], _: f64) -> Result<Vec<LinearRow>, String> {
            execution::token().unwrap().store(true, Ordering::Relaxed);
            Ok(vec![cap_first(1.)])
        }
    }
    let mut s = integer_session();
    s.set_start(vec![3., 1.]).unwrap();
    let answer = execution::with_stop(Some(execution::Stop::default()), || {
        s.solve_with_callback(Default::default(), &mut Reject)
            .unwrap()
    });
    assert_eq!(answer.status, Status::Limit);
    assert!(answer.x.is_empty());
    assert!(answer.bound.is_nan() && answer.objective.is_nan());
    close(s.solve(Default::default()).unwrap().objective, 7.);
}

#[test]
fn mip_restrictions_reuse_only_surviving_certificates() {
    let mut s = integer_session();
    let original = s.solve(Default::default()).unwrap();
    close(original.objective, 5.);
    s.add_rows(&[cap_first(3.)]).unwrap();
    s.change_bounds(1, 1., 4.).unwrap();
    let cached = s.solve(Default::default()).unwrap();
    assert_eq!(cached.nodes, 0);
    assert_eq!(cached.x, original.x);
    close(cached.bound, original.bound);
    assert_eq!(s.shape(), (2, 2));
    assert_eq!(
        s.solve(XepaOptions {
            seconds: 0.,
            ..Default::default()
        })
        .unwrap()
        .status,
        Status::Limit
    );
    s.change_bounds(0, 0., 1.).unwrap();
    close(s.solve(Default::default()).unwrap().objective, 7.);
    // The previous point still satisfies the expanded box, but its
    // objective cannot serve as a lower bound on the larger feasible set.
    s.change_bounds(0, 0., 3.).unwrap();
    close(s.solve(Default::default()).unwrap().objective, 5.);
    s.change_cost(0, 3.).unwrap();
    close(s.solve(Default::default()).unwrap().objective, 8.);
}

#[test]
fn mip_snapshot_reload_checks_suffix_before_reusing_proof() {
    let mut s = integer_session();
    close(s.solve(Default::default()).unwrap().objective, 5.);
    let mut updated = integer_session();
    updated.add_rows(&[cap_first(3.)]).unwrap();
    assert!(s.reload(updated.model().clone()).unwrap());
    assert_eq!(s.solve(Default::default()).unwrap().nodes, 0);
    updated.add_rows(&[cap_first(1.)]).unwrap();
    assert!(s.reload(updated.model().clone()).unwrap());
    close(s.solve(Default::default()).unwrap().objective, 7.);
    // The first incremental edit must see all rows of the latest snapshot.
    s.change_coeff(2, 0, 0.).unwrap();
    close(s.solve(Default::default()).unwrap().objective, 5.);
}

#[test]
fn mip_invalid_sparse_batch_is_atomic_for_the_model_and_bound() {
    let mut s = integer_session();
    s.solve(Default::default()).unwrap();
    let a = CscMatrix::from_raw(vec![0, 2, 2], vec![0, 0], vec![1., 1.], 1, 2);
    assert!(s.add_csc_rows(&a, &[0.], &[1.]).is_err());
    assert!(s.add_csc_rows(&a, &[], &[1.]).is_err());
    assert!(s.change_coeff(2, 0, 1.).is_err());
    assert_eq!(s.shape(), (1, 2));
    let r = s.solve(Default::default()).unwrap();
    assert_eq!(r.nodes, 0);
    close(r.objective, 5.);
}

#[test]
fn editing_and_removing_rows_preserves_model_order_and_objective_sense() {
    let mut p = allocation();
    p.row_names.push("balance".into());
    p.sense = ObjSense::Maximize;
    p.offset = -1.;
    let mut s = XepaLpSession::new(p).unwrap();
    let a = CscMatrix::from_raw(vec![0, 1, 2], vec![0, 1], vec![1., 1.], 2, 2);
    s.add_rows(&a, &[0., 0.], &[3., 2.]).unwrap();
    assert_eq!(s.model().num_rows, 3);
    close(s.solve(Default::default()).unwrap().objective, 5.);
    assert!(s.remove_rows(&[2, 1]).is_err());
    assert!(s.remove_rows(&[0, 0]).is_err());
    assert!(s.change_row_bounds(2, 0., f64::NAN).is_err());
    assert_eq!(s.shape(), (3, 2));
    s.change_row_bounds(2, 0., 3.).unwrap();
    close(s.solve(Default::default()).unwrap().objective, 6.);
    s.remove_rows(&[0, 1]).unwrap();
    assert_eq!(s.model().row_names, ["row_2"]);
    assert_eq!(s.model().a_matrix.row_indices, [0]);
    assert_eq!(s.model().a_matrix.col_ptrs, [0, 0, 1]);
    close(s.solve(Default::default()).unwrap().objective, 8.);
    s.remove_rows(&[0]).unwrap();
    s.model().validate().unwrap();
    close(s.solve(Default::default()).unwrap().objective, 10.);
}

#[test]
fn mip_row_restriction_can_keep_the_proof_but_expansion_cannot() {
    let mut p = allocation();
    p.integrality[0] = Integrality::Integer;
    p.row_names.push("balance".into());
    let mut s = XepaMipSession::new(p).unwrap();
    s.add_rows(&[cap_first(3.), cap_first(1.)]).unwrap();
    close(s.solve(Default::default()).unwrap().objective, 7.);
    s.change_row_bounds(1, 0., 2.).unwrap();
    assert!(s.change_row_bounds(1, 3., 1.).is_err());
    assert!(s.remove_rows(&[1, 3]).is_err());
    assert!(s.remove_rows(&[0, 0]).is_err());
    assert_eq!(s.solve(Default::default()).unwrap().nodes, 0);
    s.change_row_bounds(2, 0., 3.).unwrap();
    close(s.solve(Default::default()).unwrap().objective, 6.);
    s.remove_rows(&[1]).unwrap();
    assert_eq!(s.model().row_names, ["balance", "added_2"]);
    close(s.solve(Default::default()).unwrap().objective, 5.);
    s.remove_rows(&[0, 1]).unwrap();
    s.model().validate().unwrap();
    close(s.solve(Default::default()).unwrap().objective, 0.);
}

#[test]
fn sparse_hessian_signs_fixed_variables_and_box_only() {
    let q = SparseHessian::from_upper(&CscMatrix::from_raw(
        vec![0, 1, 3],
        vec![0, 0, 1],
        vec![2., -1., 2.],
        2,
        2,
    ))
    .unwrap();
    let mut p = allocation();
    p.cost = vec![0., 0.];
    p.col_lower = vec![1., f64::NEG_INFINITY];
    p.offset = 3.;
    let check = |p: XepaModel, x: f64, y: f64| {
        let r = quadratic::solve_sparse(p, &q, Default::default()).unwrap();
        close(r.x[0], x);
        close(r.x[1], y);
        close(r.objective, 3. + x * x + y * y - x * y);
        close(r.bound, r.objective);
        r
    };
    let a = check(p.clone(), 2., 2.);
    close(a.row_dual[0], 2.);
    p.col_upper[0] = 1.;
    check(p.clone(), 1., 3.);
    p.col_lower[1] = 3.;
    check(p.clone(), 1., 3.);
    p.col_lower = vec![1., -3.];
    p.col_upper = vec![5., 4.];
    p.row_lower[0] = f64::NEG_INFINITY;
    p.row_upper[0] = f64::INFINITY;
    let b = check(p, 1., 0.5);
    close(b.col_dual[0], 1.5);
}

#[test]
fn full_lp_reload_retains_only_compatible_matrix_prefixes() {
    fn assert_send<T: Send>() {}
    assert_send::<XepaLpSession>();
    let p = allocation();
    let mut lp = XepaLpSession::new(p.clone()).unwrap();
    let opts = XepaOptions::default();
    close(lp.solve(opts).unwrap().objective, 5.);
    assert!(lp.reload(p.clone()).unwrap());
    assert_eq!(lp.solve(opts).unwrap().iterations, 0);
    let mut enlarged = p.clone();
    enlarged.num_rows = 2;
    enlarged.row_lower.push(0.);
    enlarged.row_upper.push(1.);
    enlarged.a_matrix = CscMatrix::from_raw(vec![0, 2, 3], vec![1, 0, 0], vec![1.; 3], 2, 2);
    assert!(lp.reload(enlarged.clone()).unwrap());
    close(lp.solve(opts).unwrap().objective, 7.);
    enlarged.row_upper[1] = 2.;
    enlarged.cost[0] = 0.5;
    assert!(lp.reload(enlarged.clone()).unwrap());
    close(lp.solve(opts).unwrap().objective, 5.);
    assert!(lp.reload(p.clone()).unwrap());
    close(lp.solve(opts).unwrap().objective, 5.);
    let mut bad = p.clone();
    bad.row_lower[0] = f64::NAN;
    assert!(lp.reload(bad).is_err());
    close(lp.solve(opts).unwrap().objective, 5.);
    let mut changed = p;
    changed.a_matrix.values[0] = 2.;
    assert!(!lp.reload(changed).unwrap());
    assert!(lp.basis().is_none());
    close(lp.solve(opts).unwrap().objective, 2.);
}

#[test]
fn boxed_barrier_returns_reusable_basis_and_signed_prices() {
    let options = XepaOptions {
        barrier: true,
        ..Default::default()
    };
    for (sense, scale) in [(ObjSense::Minimize, 1.), (ObjSense::Maximize, -1.)] {
        let mut p = allocation();
        p.sense = sense;
        p.cost = vec![scale, 2. * scale];
        let mut lp = XepaLpSession::new(p.clone()).unwrap();
        let first = lp.solve(options).unwrap();
        assert_eq!(first.status, Status::Optimal);
        close(first.objective, 5. * scale);
        close(first.row_dual[0], 2. * scale);
        close(first.col_dual[0], -scale);
        let (cols, rows) = first.basis.unwrap();
        let mut restored = XepaLpSession::new(p).unwrap();
        assert!(restored.set_basis(&cols, &rows));
        for mut session in [lp, restored] {
            session.change_cost(0, 0.5 * scale).unwrap();
            let result = session.solve(options).unwrap();
            assert_eq!(result.status, Status::Optimal);
            assert_eq!(result.iterations, 0);
            close(result.objective, 3.5 * scale);
            close(result.col_dual[0], -1.5 * scale);
        }
    }
}

#[test]
fn mixed_sparse_convex_costs_check_both_signs_and_limits() {
    let mut p = allocation();
    p.integrality[0] = Integrality::Integer;
    p.cost.fill(0.);
    let hessian = |a| {
        SparseHessian::from_upper(&CscMatrix::from_raw(
            vec![0, 1, 3],
            vec![0, 0, 1],
            vec![1., a, 1.],
            2,
            2,
        ))
        .unwrap()
    };
    let options = XepaOptions {
        gap: 0.,
        ..Default::default()
    };
    for (a, target) in [(-1., 0.), (1., 8.), (-0.5, 2.), (0.5, 6.)] {
        let r = quadratic::solve_mixed_sparse(p.clone(), &hessian(a), options).unwrap();
        assert_eq!(r.status, Status::Optimal);
        close(r.objective, target);
        close(r.bound, target);
        close(r.x[0].round(), r.x[0]);
        close(r.x.iter().sum(), 4.);
        assert!(r.row_dual.is_empty() && r.col_dual.is_empty() && r.basis.is_none());
    }
    let q = hessian(-1.);
    let expired = XepaOptions {
        seconds: 0.,
        ..options
    };
    let r = quadratic::solve_mixed_sparse(p.clone(), &q, expired).unwrap();
    assert!(r.x.is_empty() && r.status == Status::Limit);
    p.integrality[1] = Integrality::Integer;
    p.row_lower[0] = 4.25;
    p.row_upper[0] = 4.75;
    let r = quadratic::solve_mixed_sparse(p.clone(), &q, options).unwrap();
    assert!(r.x.is_empty() && r.status == Status::Infeasible);
    p.sense = ObjSense::Maximize;
    assert!(quadratic::solve_mixed_sparse(p.clone(), &q, options).is_err());
    p.sense = ObjSense::Minimize;
    p.col_upper[0] = f64::INFINITY;
    assert!(quadratic::solve_mixed_sparse(p, &q, options).is_err());
}

#[test]
fn mixed_branching_preserves_continuous_couplings() {
    let mut p = allocation();
    // x + y + z = 4 with integer z. At z = 0, the cost is
    // x^2 - xy + y^2, and each extra unit of z costs ten.
    p.num_cols = 3;
    p.a_matrix = CscMatrix::from_raw(vec![0, 1, 2, 3], vec![0; 3], vec![1.; 3], 1, 3);
    p.col_lower.push(0.);
    p.col_upper.push(3.);
    p.integrality.push(Integrality::Integer);
    p.cost = vec![0., 0., 10.];
    let q = SparseHessian::from_upper(&CscMatrix::from_raw(
        vec![0, 1, 3, 3],
        vec![0, 0, 1],
        vec![2., -1., 2.],
        3,
        3,
    ))
    .unwrap();
    let r = quadratic::solve_mixed_sparse(
        p,
        &q,
        XepaOptions {
            gap: 0.,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(r.status, Status::Optimal);
    close(r.objective, 4.);
    close(r.bound, 4.);
    close(r.x[2], 0.);
}

#[test]
fn commitment_snapshots_append_cuts_and_drop_invalid_proofs() {
    let mut session = integer_session();
    let old = session.model().clone();
    let opts = XepaOptions::default();
    let first = session.solve_commitment(opts, None, None).unwrap();
    close(first.objective, 5.);
    let mut next = old.clone();
    next.a_matrix = CscMatrix::from_raw(vec![0, 2, 3], vec![1, 0, 0], vec![1., 1., 1.], 2, 2);
    next.num_rows = 2;
    next.row_lower.push(f64::NEG_INFINITY);
    next.row_upper.push(1.);
    assert!(session.reload(next.clone()).unwrap());
    let second = session
        .solve_commitment(opts, Some(&first.x), None)
        .unwrap();
    close(second.objective, 7.);
    close(second.bound, 7.);
    assert_eq!(session.redispatches(), 0);
    next.cost[0] = f64::NAN;
    assert!(session.reload(next).is_err());
    close(session.solve(opts).unwrap().objective, 7.);
    assert!(!session.reload(old).unwrap());
    let restored = session.solve_commitment(opts, None, None).unwrap();
    close(restored.objective, 5.);
    close(restored.bound, 5.);
    assert!(
        session
            .solve_commitment(opts, Some(&[f64::NAN; 2]), None)
            .is_err()
    );
}

#[test]
fn callback_reoptimizes_multiple_mandatory_rows_and_persists_the_batch() {
    #[derive(Default)]
    struct Separate {
        remaining: usize,
        seen: Vec<f64>,
    }
    impl XepaCallback for Separate {
        fn on_mip_node_lp(&mut self, x: &[f64]) -> Result<Vec<LinearRow>, String> {
            self.seen.push(x[0]);
            if self.remaining == 0 {
                return Ok(Vec::new());
            }
            self.remaining -= 1;
            Ok(vec![LinearRow {
                lower: 0.,
                ..cap_first(self.remaining as f64)
            }])
        }
    }
    let mut s = integer_session();
    let mut cb = Separate {
        remaining: 3,
        ..Default::default()
    };
    let r = s
        .solve_with_callback(
            XepaOptions {
                threads: 4,
                ..Default::default()
            },
            &mut cb,
        )
        .unwrap();
    assert_eq!(r.status, Status::Optimal);
    close(r.objective, 8.);
    assert_eq!(cb.seen, vec![3., 2., 1., 0.]);
    assert_eq!(s.shape(), (4, 2));
    s.change_cost(0, -1.).unwrap();
    let again = s.solve(Default::default()).unwrap();
    close(again.objective, 8.);
}

#[test]
fn grouped_point_and_original_basis_survive_a_native_reprice() {
    use std::time::{Duration, Instant};

    // Repeated independent rows with identical column costs collapse to
    // one quotient variable. The full basis still needs 2048 coordinates.
    let n = 2048;
    let p = XepaModel {
        num_cols: n,
        num_rows: n,
        a_matrix: CscMatrix::from_raw((0..=n).collect(), (0..n).collect(), vec![1.; n], n, n),
        row_lower: vec![1.; n],
        row_upper: vec![f64::INFINITY; n],
        col_lower: vec![0.; n],
        col_upper: vec![2.; n],
        cost: vec![2.; n],
        integrality: vec![Integrality::Continuous; n],
        offset: -9.,
        ..allocation()
    };
    assert!(grouped::solve(&p, Instant::now(), true, true, |_, _, _| unreachable!()).is_none());
    let end = Instant::now() + Duration::from_secs(5);
    // A proposed reduced point that violates original rows must be rejected.
    let invalid = grouped::solve(&p, end, true, true, |q, _, _| {
        assert_eq!((q.num_rows, q.num_cols), (1, 1));
        Some((vec![0.], vec![2. * n as f64], 0))
    });
    assert!(invalid.is_none());
    let mut session = XepaLpSession::new(p).unwrap();
    let mut options = XepaOptions {
        barrier: true,
        require_basis: false,
        seconds: 10.,
        ..Default::default()
    };
    let point = session.solve(options).unwrap();
    assert_eq!(point.status, Status::Optimal);
    assert!(point.basis.is_none() && session.basis().is_none());
    close(point.objective, 4087.);
    assert_eq!(point.row_dual.len(), n);

    options.require_basis = true;
    let basic = session.solve(options).unwrap();
    assert_eq!(basic.status, Status::Optimal);
    close(basic.objective, point.objective);
    let (cols, rows) = session.basis().unwrap();
    assert_eq!((cols.len(), rows.len()), (n, n));
    assert_eq!(basic.basis, Some((cols, rows)));
    session.change_cost(0, -1.).unwrap();
    let warm = session.solve(options).unwrap();
    assert_eq!(warm.status, Status::Optimal);
    close(warm.objective, 4083.);
    close(warm.x[0], 2.);
}

#[test]
fn root_reoptimization_matches_cold_solves_across_edits() {
    let mut s = integer_session();
    let options = XepaOptions {
        gap: 0.,
        ..Default::default()
    };
    let compare = |s: &mut XepaMipSession| {
        let cold = XepaMipSession::new(s.model().clone())
            .unwrap()
            .solve(options)
            .unwrap();
        let warm = s.solve(options).unwrap();
        assert_eq!(warm.status, Status::Optimal);
        assert_eq!(warm.status, cold.status);
        close(warm.objective, cold.objective);
        close(warm.bound, cold.bound);
    };
    compare(&mut s);
    s.change_cost(0, 0.5).unwrap();
    compare(&mut s);
    // The previous prices already close the new gap, without an LP solve.
    assert_eq!(s.root_reuses(), 0);
    s.change_cost(0, 3.).unwrap();
    compare(&mut s);
    assert_eq!(s.root_reuses(), 1);
    s.change_cost(0, 0.5).unwrap();
    s.add_rows(&[cap_first(1.)]).unwrap();
    compare(&mut s);
    assert_eq!(s.root_reuses(), 2);
    s.change_row_bounds(0, 3., 3.).unwrap();
    compare(&mut s);
    s.remove_rows(&[1]).unwrap();
    compare(&mut s);
    assert_eq!(s.root_reuses(), 4);
    s.change_coeff(0, 0, 2.).unwrap();
    compare(&mut s);
    assert_eq!(s.root_rebuilds(), 1);
}

#[test]
fn pricing_is_conditional_on_the_schedule_and_never_proves_a_mip() {
    let mut p = allocation();
    p.integrality[0] = Integrality::Integer;
    let mut s = XepaMipSession::new(p).unwrap();
    let options = XepaOptions {
        require_basis: true,
        ..Default::default()
    };
    assert!(s.price_commitment(options).is_err());
    close(s.solve(Default::default()).unwrap().objective, 5.);
    let first = s.price_commitment(options).unwrap();
    close(first.row_dual[0], 2.);
    close(first.objective, 5.);
    s.change_row_bounds(0, 4.25, 4.25).unwrap();
    let next = s.price_commitment(options).unwrap();
    close(next.objective, 5.5);
    close(next.row_dual[0], 2.);
    assert_eq!(next.iterations, 0);
    assert_eq!(s.pricing_reuses(), 1);
    s.change_cost(0, 4.).unwrap();
    let fixed = s.price_commitment(options).unwrap();
    close(fixed.objective, 14.5);
    s.add_rows(&[LinearRow {
        entries: vec![(1, 1.)],
        lower: 2.,
        upper: f64::INFINITY,
    }])
    .unwrap();
    assert_eq!(
        s.price_commitment(options).unwrap().status,
        Status::Infeasible
    );
    let new = s.solve(Default::default()).unwrap();
    assert_eq!(new.status, Status::Optimal);
    close(new.objective, 10.5);
    close(new.x[0], 1.);
    s.change_bounds(0, 2., 3.).unwrap();
    assert!(s.price_commitment(options).is_err());
}

#[test]
fn maximization_prices_use_the_original_sign_and_offset() {
    let mut p = allocation();
    p.integrality[0] = Integrality::Integer;
    p.sense = ObjSense::Maximize;
    p.offset = -3.;
    let mut s = XepaMipSession::new(p).unwrap();
    s.set_start(vec![2., 2.]).unwrap();
    let fixed = s.price_commitment(Default::default()).unwrap();
    close(fixed.objective, 3.);
    close(fixed.row_dual[0], 2.);
    close(s.solve(Default::default()).unwrap().objective, 5.);
}

#[test]
fn commitment_rechecks_lazy_edits_before_certificate_reuse() {
    for (edit, point, objective) in [
        ("coefficient", [2., 0.], 2.),
        ("append", [1., 3.], 7.),
        ("remove", [0., 0.], 0.),
    ] {
        let mut session = integer_session();
        let options = XepaOptions::default();
        let first = session.solve(options).unwrap();
        assert_eq!(first.x, [3., 1.]);
        match edit {
            "coefficient" => session.change_coeff(0, 0, 2.).unwrap(),
            "append" => session.add_rows(&[cap_first(1.)]).unwrap(),
            _ => session.remove_rows(&[0]).unwrap(),
        }
        // Reading session.model() here would mask a stale snapshot.
        let warm = session
            .solve_commitment(options, Some(&first.x), None)
            .unwrap();
        let cached = session.solve(options).unwrap();
        let cold = solve(session.model().clone(), options, None, None).unwrap();
        for result in [warm, cached, cold] {
            assert_eq!(result.status, Status::Optimal, "{edit}");
            assert_eq!(result.x, point, "{edit}");
            close(result.objective, objective);
            close(result.bound, objective);
        }
    }
}

#[test]
fn loose_binary_box_is_intersected_before_search_and_start_validation() {
    let mut p = allocation();
    p.integrality[0] = Integrality::Binary;
    p.col_lower[0] = -10.;
    p.col_upper[0] = 10.;
    p.col_upper[1] = 10.;
    p.cost = vec![1., 0.];
    let opts = XepaOptions::default();
    assert!(!xepa_mip::heuristics::is_integer_feasible(&p, &[3., 1.]));
    for (sense, expected) in [(ObjSense::Minimize, 0.), (ObjSense::Maximize, 1.)] {
        p.sense = sense;
        let result = solve(p.clone(), opts, Some(&[3., 1.]), None).unwrap();
        assert_eq!(result.status, Status::Optimal);
        close(result.objective, expected);
        let mut session = XepaMipSession::new(p.clone()).unwrap();
        assert!(session.set_start(vec![3., 1.]).is_err());
        close(session.solve(opts).unwrap().x[0], expected);
        session.change_bounds(0, 1., 1.).unwrap();
        close(session.solve(opts).unwrap().x[0], 1.);
        session.reload(p.clone()).unwrap();
        close(session.solve(opts).unwrap().x[0], expected);
    }
    p.col_lower[0] = 2.;
    assert!(XepaMipSession::new(p.clone()).is_err());
    p.col_lower[0] = f64::NAN;
    assert!(solve(p, opts, None, None).is_err());
}
