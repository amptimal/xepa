use xepa_core::{CscMatrix, Integrality, LpProblem, ObjSense};
use xepa_presolve::{PresolveProblem, Presolver, bound_tightening, probing};
fn model(rows: &[[f64; 2]], lower: Vec<f64>, upper: Vec<f64>, cap: f64) -> LpProblem {
    let n = rows.len();
    let i = (0..n).flat_map(|r| [r, r]).collect::<Vec<_>>();
    let j = (0..n).flat_map(|_| [0, 1]).collect::<Vec<_>>();
    let v = rows.iter().flatten().copied().collect::<Vec<_>>();
    LpProblem {
        name: "check".into(),
        num_cols: 2,
        num_rows: n,
        a_matrix: CscMatrix::from_coo(&i, &j, &v, n, 2),
        cost: vec![1., 1.],
        col_lower: vec![0.; 2],
        col_upper: vec![cap; 2],
        row_lower: lower,
        row_upper: upper,
        offset: 0.,
        sense: ObjSense::Minimize,
        col_names: vec![],
        row_names: vec![],
        integrality: vec![Integrality::Continuous; 2],
    }
}

#[test]
fn contradictory_activities_are_never_forcing() {
    let inf = f64::INFINITY;
    for (l, u) in [(-inf, -1.), (3., inf)] {
        let p = model(&[[1., 1.], [1., -1.]], vec![l, -inf], vec![u, 0.], 1.);
        for enable_bound_tightening in [false, true] {
            let ps = Presolver {
                enable_bound_tightening,
                ..Default::default()
            }
            .presolve(&p);
            assert!(ps.infeasible);
            assert_eq!(ps.stats.forcing_rows, 0);
        }
    }
}

#[test]
fn ranged_rows_use_one_snapshot_for_both_sides() {
    for sign in [1., -1.] {
        let p = model(
            &[[sign, sign]],
            vec![if sign > 0. { 5. } else { -6. }],
            vec![if sign > 0. { 6. } else { -5. }],
            10.,
        );
        let mut pp = PresolveProblem::from_lp(&p);
        pp.col_upper[1] = 1.;
        bound_tightening::tighten_implied_bounds(&mut pp, &mut vec![]).unwrap();
        assert_eq!((pp.col_lower[0], pp.col_upper[0]), (4., 6.));
    }
}

#[test]
fn separated_parallel_rows_and_negative_scaling() {
    for sign in [1., -1.] {
        for rows in [
            [[1., 1.], [1., 2.], [2. * sign, 2. * sign]],
            [[1., 1.], [2. * sign, 2. * sign], [1., 2.]],
        ] {
            let p = model(&rows, vec![-1.; 3], vec![1.; 3], 1.);
            let mut pp = PresolveProblem::from_lp(&p);
            assert_eq!(
                probing::detect_parallel_rows(&mut pp, &mut vec![]).unwrap(),
                1
            );
            assert_eq!(pp.col_nnz(0), 2);
        }
    }
}

#[test]
fn live_degrees_handle_cancellation_revival_and_deletion() {
    let p = model(&[[1., 1.], [1., 2.]], vec![-1.; 2], vec![1.; 2], 1.);
    let mut q = PresolveProblem::from_lp(&p);
    for k in 0..4 {
        q.update_entry_val(k, 0.);
        let e = q.entries[k];
        assert_eq!(q.row_nnz(e.row), 1);
        q.update_entry_val(k, 2.);
        assert_eq!(q.col_nnz(e.col), 2);
    }
    q.delete_col(0);
    q.delete_row(1);
    assert_eq!((q.row_nnz(0), q.col_nnz(1)), (1, 1));
    q.remove_entry_from_indices(3);
    assert_eq!(q.to_lp().a_matrix.nnz(), 1);
}

fn evaluate(p: &LpProblem, x: &[f64]) -> Option<f64> {
    assert_eq!(x.len(), p.num_cols);
    let mut y = vec![0.; p.num_rows];
    p.a_matrix.matvec(x, &mut y);
    if x.iter()
        .chain(&y)
        .zip(p.col_lower.iter().chain(&p.row_lower))
        .zip(p.col_upper.iter().chain(&p.row_upper))
        .any(|((&v, &lo), &hi)| !v.is_finite() || v < lo - 1e-7 || v > hi + 1e-7)
    {
        return None;
    }
    Some(p.offset + x.iter().zip(&p.cost).map(|(&v, &c)| v * c).sum::<f64>())
}

fn optimum(p: &LpProblem) -> Option<(Vec<f64>, f64)> {
    // Parallel-column aggregation can map two binaries to an integer
    // sum or difference. Enumerate every integer in the reduced box.
    let widths: Vec<_> = p
        .col_lower
        .iter()
        .zip(&p.col_upper)
        .map(|(&lo, &hi)| {
            assert!(lo.is_finite() && hi.is_finite());
            ((hi.floor() - lo.ceil() + 1.).max(0.)) as usize
        })
        .collect();
    let count: usize = widths.iter().product();
    (0..count)
        .filter_map(|mut code| {
            let x = widths
                .iter()
                .enumerate()
                .map(|(j, &width)| {
                    let x = p.col_lower[j].ceil() + (code % width) as f64;
                    code /= width;
                    x
                })
                .collect::<Vec<_>>();
            evaluate(p, &x).map(|c| (x, c))
        })
        .min_by(|a, b| {
            if p.sense == ObjSense::Minimize {
                a.1.total_cmp(&b.1)
            } else {
                b.1.total_cmp(&a.1)
            }
        })
}

#[test]
fn binary_presolve_matches_exhaustive_search() {
    check_binary_reductions(4096);
}

#[test]
#[ignore = "extended exhaustive presolve audit"]
fn exhaustive_binary_reduction_stress() {
    check_binary_reductions(100_000);
}

fn check_binary_reductions(cases: usize) {
    let mut rng = 781245_u64;
    let mut draw = |k: u64| {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((rng >> 32) % k) as f64
    };
    let mut strengthened = 0;
    let mut clique_fixings = 0;
    // Clique propagation now fixes some columns before coefficient
    // strengthening runs. Keep exercising both reductions in depth.
    for t in 0..cases {
        let mut p = model(&[], vec![], vec![], 1.);
        let (m, n) = (4, 7);
        p.num_rows = m;
        p.num_cols = n;
        p.col_lower = vec![0.; n];
        p.col_upper = vec![1.; n];
        p.integrality = vec![Integrality::Binary; n];
        p.sense = if t % 2 == 0 {
            ObjSense::Minimize
        } else {
            ObjSense::Maximize
        };
        p.offset = draw(10) - 5.;
        p.cost = (0..n).map(|_| draw(11) - 5.).collect();
        let mut rows = vec![];
        let mut cols = vec![];
        let mut vals = vec![];
        for i in 0..m {
            for j in 0..n {
                if draw(3) == 0. {
                    continue;
                }
                rows.push(i);
                cols.push(j);
                vals.push(draw(11) - 5.);
            }
            let rhs = draw(13) - 6.;
            let kind = draw(6);
            p.row_lower
                .push(if kind < 2. { f64::NEG_INFINITY } else { rhs });
            p.row_upper.push(if kind >= 4. {
                f64::INFINITY
            } else if kind == 3. {
                rhs + 3.
            } else {
                rhs
            });
        }
        p.a_matrix = CscMatrix::from_coo(&rows, &cols, &vals, m, n);
        let expected = optimum(&p).map(|a| a.1);
        for enable_bound_tightening in [false, true] {
            let ps = Presolver {
                enable_bound_tightening,
                ..Default::default()
            }
            .presolve(&p);
            strengthened += ps.stats.strengthened_rows;
            clique_fixings += ps.stats.clique_fixings;
            assert!(!ps.unbounded);
            let actual = if ps.infeasible {
                None
            } else {
                optimum(&ps.reduced).map(|(x, c)| {
                    let orig = ps.postsolve(&x);
                    assert!(orig.iter().all(|v| v.fract() == 0.));
                    assert_eq!(evaluate(&p, &orig), Some(c), "case {t}: {p:?} {ps:?}");
                    c
                })
            };
            assert_eq!(actual, expected, "case {t}: {p:?} {ps:?}");
        }
    }
    assert!(strengthened > 500, "{strengthened}");
    assert!(clique_fixings > 100, "{clique_fixings}");
}

#[test]
fn exact_column_exchange_and_implied_integer_bounds() {
    let mut p = model(&[[1., 1.], [2., 2.]], vec![4., 6.], vec![7., 10.], 10.);
    p.col_upper[0] = f64::INFINITY;
    p.cost = vec![1., 3.];
    let ps = Presolver::default().presolve(&p);
    assert_eq!(ps.stats.parallel_columns, 1);
    assert_eq!(ps.postsolve(&[]), [4., 0.]);
    let mut p = model(&[[1., 1.]], vec![3.], vec![3.], 3.);
    p.col_upper[0] = 2.75;
    p.integrality[1] = Integrality::Integer;
    let ps = Presolver::default().presolve(&p);
    assert_eq!(ps.stats.implied_integer_bounds, 1);
}

#[test]
fn near_parallel_rows_require_a_sign_proof() {
    let eps = 1e-12;
    for lower in [-1., 0.] {
        for order in [false, true] {
            let mut rows = [[1., 1.], [1., 1. + eps]];
            if order {
                rows.reverse();
            }
            let mut p = model(&rows, vec![0., 0.], vec![f64::INFINITY; 2], 1.);
            p.col_lower[1] = lower;
            let mut q = PresolveProblem::from_lp(&p);
            let mut stack = vec![];
            let n = probing::detect_parallel_rows(&mut q, &mut stack).unwrap();
            if lower < 0. {
                assert_eq!(n, 0);
            } else {
                assert_eq!(n, 1);
                assert_eq!(q.to_lp().a_matrix.values, [1., 1.]);
            }
        }
    }
}

#[test]
fn parallel_scans_are_reproducible() {
    let m = 32770;
    let rows = vec![[1., -1.]; m];
    let p = model(&rows, vec![-0.4; m], vec![0.2; m], 1.);
    let driver = Presolver::with_max_passes(1);
    let a = driver.presolve(&p);
    let b = driver.presolve_until_with_threads(&p, None, 4).unwrap();
    assert_eq!(a.stats.parallel_rows, m - 1);
    assert_eq!(a.row_mapping, b.row_mapping);
    assert_eq!(a.col_mapping, b.col_mapping);
    assert_eq!(a.reduced.a_matrix.values, b.reduced.a_matrix.values);
    assert_eq!(a.reduced.row_lower, b.reduced.row_lower);
    assert_eq!(a.reduced.row_upper, b.reduced.row_upper);
}

#[test]
fn signed_unit_recourse_certifies_price_fixing() {
    let mut p = model(
        &[],
        vec![2., f64::NEG_INFINITY],
        vec![f64::INFINITY, -3.],
        10.,
    );
    p.num_rows = 2;
    p.num_cols = 3;
    p.a_matrix = CscMatrix::from_coo(&[0, 1, 0, 1], &[0, 0, 1, 2], &[1., -1., 1., -1.], 2, 3);
    p.cost = vec![4., 1., 2.];
    p.col_lower = vec![0.; 3];
    p.col_upper = vec![10., f64::INFINITY, f64::INFINITY];
    p.integrality = vec![
        Integrality::Integer,
        Integrality::Continuous,
        Integrality::Continuous,
    ];
    let ps = Presolver::default().presolve(&p);
    assert_eq!(ps.stats.price_fixings, 1);
    assert_eq!(ps.reduced.num_cols, 0);
    assert_eq!(evaluate(&p, &ps.postsolve(&[])), Some(8.));
    p.cost[0] = 2.;
    assert_eq!(Presolver::default().presolve(&p).stats.price_fixings, 0);
}

#[test]
fn equality_sparsification_cancels_only_matched_terms() {
    let mut p = model(&[], vec![7., -10.], vec![7., -8.], 10.);
    p.num_rows = 2;
    p.num_cols = 4;
    p.a_matrix = CscMatrix::from_coo(
        &[0, 0, 0, 1, 1, 1, 1],
        &[0, 1, 2, 0, 1, 2, 3],
        &[1., 2., 3., -1., -2., -3., -1.],
        2,
        4,
    );
    p.cost = vec![1., 2., 3., 1.];
    p.col_lower = vec![0.; 4];
    p.col_upper = vec![10.; 4];
    p.integrality = vec![Integrality::Continuous; 4];
    let ps = Presolver::default().presolve(&p);
    assert_eq!(ps.stats.sparsified_nonzeros, 3);
    assert!(!ps.infeasible);
    p.a_matrix.values[1] += 0.01;
    // A second anchor cancels the two exact terms. The 0.01 remainder
    // must survive. Dropping it would incorrectly admit the second point.
    let ps = Presolver::default().presolve(&p);
    assert_eq!(ps.stats.sparsified_nonzeros, 2);
    assert!(!ps.infeasible && !ps.unbounded);
    let feasible = [0., 2., 1., 1.];
    let reduced = ps.project_point(&feasible);
    assert_eq!(evaluate(&ps.reduced, &reduced), Some(8.));
    assert_eq!(evaluate(&p, &ps.postsolve(&reduced)), Some(8.));
    let invalid = [1., 3., 0., 1.];
    assert_eq!(evaluate(&p, &invalid), None);
    // Later reductions can price out x0, projecting the invalid point
    // onto an optimal reduced solution. Check the actual lifted point.
    let projected = ps.project_point(&invalid);
    if let Some(cost) = evaluate(&ps.reduced, &projected) {
        assert_eq!(evaluate(&p, &ps.postsolve(&projected)), Some(cost));
    }
    p.cost[0] = 0.;
    let ps = Presolver::default().presolve(&p);
    let x = ps.project_point(&[7., 0., 0., 1.07]);
    for cost in [evaluate(&ps.reduced, &x), evaluate(&p, &ps.postsolve(&x))] {
        assert!((cost.unwrap() - 1.07).abs() < 1e-10);
    }
}

#[test]
fn cancellation_survives_parallel_pool_entry() {
    let n = 32768;
    let p = model(&vec![[1., -1.]; n], vec![-0.4; n], vec![0.2; n], 1.);
    let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(true));
    xepa_core::execution::with_stop(Some(stop), || {
        let driver = Presolver::with_max_passes(2);
        assert!(driver.presolve_until_with_threads(&p, None, 2).is_none());
    });
}

#[test]
fn proportional_columns_restore_the_interior_basic_member() {
    // The smaller variable cannot cover the target alone. It must sit at
    // its bound and the second column must replace it in the original basis.
    for scale in [0.5, 1.5, -2., -0.25] {
        let target = 0.5 + scale * 5.;
        let mut p = model(&[[1., scale]], vec![target], vec![target], 10.);
        p.col_upper[0] = 1.;
        p.cost[1] = scale;
        let ps = Presolver::default().presolve(&p);
        assert_eq!(ps.stats.merged_columns, 1);
        assert_eq!((ps.reduced.num_cols, ps.reduced.num_rows), (0, 0));
        let (x, basic) = ps.postsolve_basis(&p, &[], &[]).unwrap();
        assert_eq!(basic, [false, true, false]);
        assert!(x[0] == 0. || x[0] == 1.);
        assert!(x[1] > 0. && x[1] < 10.);
        assert!((x[0] + scale * x[1] - target).abs() < 1e-12);
    }
}

#[test]
fn parallel_columns_require_exact_cost_domain_and_matrix_compatibility() {
    let base = model(&[[1., 1.], [2., 2.]], vec![-3., -6.], vec![4., 8.], 2.);
    for i in 0..5 {
        let mut p = base.clone();
        match i {
            0 => p.cost[0] = 1f64.next_up(),
            1 => p.a_matrix.values[3] = 2f64.next_up(),
            2 => p.integrality[1] = Integrality::Integer,
            3 => p.col_upper[1] = 1e-18,
            _ => {
                p.integrality.fill(Integrality::Integer);
                p.a_matrix.values[2] = 2.;
                p.a_matrix.values[3] = 4.;
                p.cost[1] = 2.;
            }
        }
        let ps = Presolver::default().presolve(&p);
        assert_eq!(ps.stats.merged_columns, 0, "case {i}");
    }
}
