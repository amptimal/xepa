use super::*;
use xepa_core::CscMatrix;

fn model(cost: Vec<f64>, rows: &[(f64, f64, Vec<(usize, f64)>)]) -> LpProblem {
    let n = cost.len();
    let mut ri = vec![];
    let mut ci = vec![];
    let mut vals = vec![];
    for (i, (_, _, terms)) in rows.iter().enumerate() {
        for &(j, v) in terms {
            ri.push(i);
            ci.push(j);
            vals.push(v);
        }
    }
    LpProblem {
        name: "generated".into(),
        num_cols: n,
        num_rows: rows.len(),
        a_matrix: CscMatrix::from_coo(&ri, &ci, &vals, rows.len(), n),
        col_lower: vec![0.; n],
        col_upper: vec![1.; n],
        cost,
        row_lower: rows.iter().map(|r| r.0).collect(),
        row_upper: rows.iter().map(|r| r.1).collect(),
        integrality: vec![Integrality::Binary; n],
        offset: 7.,
        sense: ObjSense::Minimize,
        row_names: vec![],
        col_names: vec![],
    }
}

fn enumeration(p: &LpProblem) -> Option<f64> {
    (0..1 << p.num_cols)
        .filter_map(|bits: usize| {
            let x: Vec<f64> = (0..p.num_cols).map(|j| ((bits >> j) & 1) as f64).collect();
            is_integer_feasible(p, &x).then(|| compute_objective(p, &x))
        })
        .min_by(f64::total_cmp)
}

fn next(seed: &mut u64) -> usize {
    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
    (*seed >> 32) as usize
}

#[test]
fn overlapping_partitions_and_implications_agree_with_enumeration() {
    let mut seed = 135;
    let mut feasible = 0;
    for trial in 0..100 {
        let mut rows = vec![];
        // Three assignments, with both sides of a perfect matching.
        for i in 0..3 {
            rows.push((1., 1., (0..3).map(|j| (3 * i + j, 1.)).collect()));
            rows.push((1., 1., (0..3).map(|j| (3 * j + i, 1.)).collect()));
        }
        for _ in 0..trial % 15 {
            let j = next(&mut seed) % 9;
            let mut terms = vec![(j, 1.)];
            for h in 0..9 {
                if h != j && next(&mut seed) % 7 == 0 {
                    terms.push((h, -1.));
                }
            }
            rows.push((f64::NEG_INFINITY, 0., terms));
        }
        let p = model(vec![(trial % 3) as f64 - 1.; 9], &rows);
        let result = MipSolver::with_config(p.clone(), MipConfig::default()).solve();
        assert!(matches!(
            result.status,
            MipStatus::Optimal | MipStatus::Infeasible
        ));
        let result = result.solution.map(|sol| (sol.x, sol.objective));
        assert_eq!(
            result.as_ref().map(|r| r.1),
            enumeration(&p),
            "case {trial}"
        );
        if let Some((x, cost)) = result {
            assert!(is_integer_feasible(&p, &x));
            assert_eq!(compute_objective(&p, &x), cost);
            feasible += 1;
        }
    }
    assert!(feasible > 0 && feasible < 100);
}
