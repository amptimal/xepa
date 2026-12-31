use xepa_core::{CscMatrix, Integrality, LpProblem, ObjSense};
use xepa_mip::{MipConfig, MipSolver, MipStatus, heuristics::is_integer_feasible};
#[test]
fn direct_mip_restores_maximum_offset_and_fixed_binary_columns() {
    let n = 40;
    let rows = (0..n).collect::<Vec<_>>();
    let p = LpProblem {
        name: "max".into(),
        num_rows: n,
        num_cols: n,
        a_matrix: CscMatrix::from_coo(&rows, &rows, &vec![1.; n], n, n),
        cost: vec![2.; n],
        col_lower: vec![0.; n],
        col_upper: vec![1.; n],
        row_lower: vec![0.; n],
        row_upper: (0..n).map(|j| (j % 2) as f64).collect(),
        sense: ObjSense::Maximize,
        offset: 11.,
        integrality: vec![Integrality::Binary; n],
        col_names: vec![],
        row_names: vec![],
    };
    let mut solver = MipSolver::with_config(
        p.clone(),
        MipConfig {
            heuristics_enabled: false,
            ..Default::default()
        },
    );
    let r = solver.solve();
    assert_eq!(r.status, MipStatus::Optimal);
    let sol = r.solution.unwrap();
    assert!(is_integer_feasible(&p, &sol.x));
    assert_eq!(sol.objective, 51.);
    assert_eq!((r.lower_bound, r.upper_bound), (51., 51.));
}

#[test]
fn structural_presolve_preserves_integer_steps_after_column_renumbering() {
    // The fixed prefix shifts the indices of x, y, z, w. The first
    // surviving equality implies x is even. The optimum uses x=2, w=1.
    let k = 40;
    let n = k + 4;
    let m = k + 2;
    let mut rows: Vec<_> = (0..k).collect();
    let mut cols = rows.clone();
    let mut vals = vec![1.; k];
    rows.extend([k, k, k, k + 1, k + 1]);
    cols.extend([k, k + 1, k + 2, k, k + 3]);
    vals.extend([1., -2., -2., 2., 3.]);
    let mut p = LpProblem {
        name: "steps".into(),
        num_rows: m,
        num_cols: n,
        a_matrix: CscMatrix::from_coo(&rows, &cols, &vals, m, n),
        cost: vec![0.; n],
        col_lower: vec![0.; n],
        col_upper: vec![1.; n],
        row_lower: vec![0.; m],
        row_upper: vec![0.; m],
        sense: ObjSense::Minimize,
        offset: 0.,
        integrality: vec![Integrality::Binary; n],
        col_names: vec![],
        row_names: vec![],
    };
    p.cost[k] = 1.;
    p.cost[k + 3] = 1.;
    p.integrality[k] = Integrality::Integer;
    p.col_upper[k] = 4.;
    p.row_lower[k + 1] = 5.;
    p.row_upper[k + 1] = f64::INFINITY;
    let (r, stats) = xepa_mip::structure::solve(
        &p,
        MipConfig {
            conflict_enabled: false,
            heuristics_enabled: false,
            ..Default::default()
        },
        None,
        None,
    );
    assert!(
        stats.lattice_columns > 0 && stats.removed_columns >= k,
        "{stats:?}"
    );
    assert_eq!(r.status, MipStatus::Optimal);
    let sol = r.solution.unwrap();
    assert!(is_integer_feasible(&p, &sol.x));
    assert_eq!(sol.objective, 3.);
    assert_eq!(sol.x[k], 2.);
}
