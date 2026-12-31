use std::time::Instant;
use xepa_core::{CscMatrix, Integrality, LpProblem, ObjSense};
use xepa_presolve::Presolver;
use xepa_simplex::{
    DualSimplexSolver, SimplexConfig, SimplexStatus,
    session::{LpSession, check_solution},
};

fn lp(rows: &[[f64; 3]], lower: Vec<f64>, upper: Vec<f64>) -> LpProblem {
    let m = rows.len();
    let i = (0..m).flat_map(|r| [r, r, r]).collect::<Vec<_>>();
    let j = (0..m).flat_map(|_| [0, 1, 2]).collect::<Vec<_>>();
    let v = rows.iter().flatten().copied().collect::<Vec<_>>();
    LpProblem {
        name: "basis".into(),
        num_cols: 3,
        num_rows: m,
        a_matrix: CscMatrix::from_coo(&i, &j, &v, m, 3),
        col_lower: vec![0.; 3],
        col_upper: vec![10.; 3],
        cost: vec![1., 2., 3.],
        row_lower: lower,
        row_upper: upper,
        offset: 13.,
        sense: ObjSense::Minimize,
        integrality: vec![Integrality::Continuous; 3],
        col_names: vec![],
        row_names: vec![],
    }
}

fn recover(p: &LpProblem, driver: Presolver) {
    let ps = driver.presolve(p);
    assert!(!ps.infeasible && ps.reduced.num_rows < p.num_rows);
    let solver = DualSimplexSolver::with_defaults();
    let mut r = solver.solve_lp(&ps.reduced);
    assert_eq!(r.status, SimplexStatus::Optimal);
    assert!(
        solver.recover_basis(p, &ps, &mut r, Instant::now()),
        "{:?}",
        ps.postsolve_stack
    );
    assert!(check_solution(p, &r.x, &r.y).unwrap().acceptable(1e-7));
    assert_eq!(r.basis.basic_vars.len(), p.num_rows);
    let mut session = LpSession::new(p.clone());
    let (c, s) = r.basis.var_status.split_at(p.num_cols);
    let reduced_costs = r.reduced_costs(p).unwrap();
    for (&status, &rc) in c.iter().zip(&reduced_costs) {
        if status == xepa_simplex::VarStatus::Basic {
            assert!(rc.abs() < 1e-7);
        }
    }
    // The session imports Ax statuses, whereas the internal slack is -Ax.
    use xepa_simplex::VarStatus::{AtLower, AtUpper};
    let rows = s
        .iter()
        .map(|&status| match status {
            AtUpper => AtLower,
            AtLower => AtUpper,
            other => other,
        })
        .collect::<Vec<_>>();
    assert!(session.import_basis(c, &rows));
    let warm = session.solve(SimplexConfig::default());
    assert_eq!(warm.status, SimplexStatus::Optimal);
    assert!((r.objective - warm.objective).abs() < 1e-8);
}

#[test]
fn singleton_and_fixed_columns_restore_prices_in_both_senses() {
    let mut p = lp(&[[1., 0., 0.], [1., 1., 1.]], vec![3., 0.], vec![5., 30.]);
    p.col_upper[1] = 0.;
    recover(&p, Presolver::default());
    p.sense = ObjSense::Maximize;
    recover(&p, Presolver::default());
}

#[test]
fn transferred_bound_and_equality_pivot_restore_a_warm_basis() {
    let mut p = lp(
        &[[1., 1., 0.], [0., 1., 1.], [1., 0., 1.]],
        vec![6., 0., 0.],
        vec![6., 12., 11.],
    );
    p.col_upper[0] = 2.;
    recover(
        &p,
        Presolver {
            enable_bound_tightening: false,
            enable_redundant_rows: false,
            ..Default::default()
        },
    );
}

#[test]
fn implied_bounds_do_not_round_an_explicit_lp_relaxation() {
    let mut p = lp(&[[2., 0., 0.]], vec![3.], vec![5.]);
    p.integrality[0] = Integrality::Integer;
    let s = DualSimplexSolver::new(SimplexConfig {
        use_presolve: true,
        ..Default::default()
    });
    let r = s.solve_lp(&p);
    assert_eq!(r.status, SimplexStatus::Optimal);
    assert!((r.x[0] - 1.5).abs() < 1e-9);
    assert!(check_solution(&p, &r.x, &r.y).unwrap().acceptable(1e-7));
}

#[test]
fn nonempty_reduced_basis_recovers_parallel_row_price() {
    let p = lp(
        &[[1., 1., 0.], [0., 1., 1.], [2., 2., 0.], [1., 0., 1.]],
        vec![4., 5., 0., 3.],
        vec![20.; 4],
    );
    recover(
        &p,
        Presolver {
            enable_bound_tightening: false,
            enable_redundant_rows: false,
            ..Default::default()
        },
    );
}

#[test]
fn aggregation_restores_original_duals() {
    let mut p = lp(
        &[[1., 1., 1.], [1., -1., 0.], [0., 1., -1.], [1., 0., -1.]],
        vec![8., -2., -3., -4.],
        vec![8., 5., 4., 3.],
    );
    p.col_lower[0] = f64::NEG_INFINITY;
    p.col_upper[0] = f64::INFINITY;
    let driver = Presolver {
        enable_bound_tightening: false,
        ..Default::default()
    };
    assert!(driver.presolve(&p).stats.aggregations > 0);
    recover(&p, driver);
}

#[test]
fn generated_optimal_faces_recover_prices_and_costs() {
    // Construct a primal point, then make it optimal by choosing the signs
    // of prices and reduced costs according to which bounds are active.
    let mut state = 321_u64;
    let mut draw = |n: u64| {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((state >> 32) % n) as f64
    };
    let solver = DualSimplexSolver::new(SimplexConfig {
        use_presolve: true,
        ..Default::default()
    });
    let reduced_solver = DualSimplexSolver::new(SimplexConfig {
        use_presolve: false,
        ..Default::default()
    });
    let count = std::env::var("XEPA_UNCRUSH_CASES")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(256usize)
        .max(256);
    for trial in 0..count {
        let x = [draw(3) * 5., draw(3) * 5., draw(3) * 5.];
        let mut rows = vec![[1., 0., 0.], [1., -2., 0.], [1., 1., 1.], [-2., -2., -2.]];
        for _ in 0..4 {
            rows.push([draw(7) - 3., draw(7) - 3., draw(7) - 3.]);
        }
        let mut lo = vec![];
        let mut hi = vec![];
        let mut costs = x.map(|v| (5. - v) * draw(3));
        for (i, row) in rows.iter().enumerate() {
            let activity: f64 = row.iter().zip(x).map(|(a, b)| a * b).sum();
            let price = draw(7) - 3.;
            let equality = i == 1 || i == 2;
            lo.push(if equality || price > 0. {
                activity
            } else {
                activity - 3.
            });
            hi.push(if equality || price < 0. {
                activity
            } else {
                activity + 3.
            });
            for j in 0..3 {
                costs[j] += row[j] * price;
            }
        }
        let mut p = lp(&rows, lo, hi);
        if trial % 2 == 0 {
            p.sense = ObjSense::Maximize;
            costs = costs.map(|v| -v);
        }
        p.cost = costs.to_vec();
        let expected = p.offset + costs.iter().zip(x).map(|(a, b)| a * b).sum::<f64>();
        // Test the lift itself. The end-to-end entry point is allowed
        // to retry cold, which would hide rank or price recovery errors.
        let ps = Presolver::default().presolve(&p);
        assert!(!ps.infeasible && !ps.unbounded);
        let mut lifted = reduced_solver.solve_lp(&ps.reduced);
        assert_eq!(lifted.status, SimplexStatus::Optimal);
        assert!(
            solver.recover_basis(&p, &ps, &mut lifted, Instant::now()),
            "direct lift {trial}"
        );
        assert!(
            check_solution(&p, &lifted.x, &lifted.y)
                .unwrap()
                .acceptable(1e-7),
            "lifted KKT {trial}"
        );
        assert!(
            (lifted.objective - expected).abs() < 1e-7,
            "lifted objective {trial}"
        );
        let r = solver.solve_lp(&p);
        assert_eq!(r.status, SimplexStatus::Optimal, "trial {trial}");
        assert!((r.objective - expected).abs() < 1e-7, "trial {trial}");
        assert!(check_solution(&p, &r.x, &r.y).unwrap().acceptable(1e-7));
        assert_eq!(r.basis.basic_vars.len(), p.num_rows);
        assert_eq!(r.reduced_costs(&p).unwrap().len(), p.num_cols);
    }
    eprintln!("{count} direct basis recoveries passed");
}

#[test]
fn signed_parallel_columns_restore_warm_prices_and_reduced_costs() {
    for scale in [-4., -1.5, -0.5, 0.25, 1., 3.] {
        for sense in [ObjSense::Minimize, ObjSense::Maximize] {
            let target = 0.5 + scale * 5.;
            let mut p = lp(
                &[[1., scale, 1.], [1., scale, -1.], [0., 0., 0.]],
                vec![target + 2., target - 2., -1.],
                vec![target + 5., target + 1., 1.],
            );
            p.sense = sense;
            p.cost = vec![1., scale, 0.25];
            p.col_upper[0] = 1.;
            let driver = Presolver::default();
            let ps = driver.presolve(&p);
            assert_eq!(ps.stats.merged_columns, 1);
            assert_eq!(ps.reduced.num_cols, 2);
            recover(&p, driver);
        }
    }
}
