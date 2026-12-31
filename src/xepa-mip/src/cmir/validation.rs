//! Enumerate integer assignments and both endpoints of the remaining
//! continuous interval. Every linear inequality attains its maximum at
//! one of those endpoints, including when the interval is a singleton.
use super::*;
use xepa_core::sparse::CscMatrix;

#[test]
fn mixed_rows_preserve_all_feasible_segments() {
    let mut p = LpProblem::from_parsed_mps(&xepa_core::mps::parse_mps_str(
        "NAME  boxes\nROWS\n N obj\n L cap\n L link\nCOLUMNS\n x cap 1\n y cap 1\n z cap 1 link -1\n s cap 1 link 1\nRHS\n rhs cap 1\nENDATA\n",
    ).unwrap());
    p.integrality[..3].fill(Integrality::Integer);
    p.col_lower = vec![-1.75, -0.25, 0., 0.];
    p.col_upper = vec![2.25, 2.75, 1., 3.];
    let mut state = 42u64;
    let mut draw = |range: u64| {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((state >> 16) % range) as f64
    };
    let mut checked = 0;
    let mut gmi_count = 0;
    for trial in 0..4096 {
        let a = draw(11) - 5.;
        let b = draw(11) - 5.;
        let c = draw(11) - 5.;
        let d = (1. + draw(5)) * if trial % 2 == 0 { 1. } else { -1. };
        let offset = draw(3) / 2.;
        let x = draw(17) / 4. - 1.75;
        let y = draw(13) / 4. - 0.25;
        let z = draw(5) / 4.;
        let s = (2. * z + offset) * draw(5) / 4.;
        let rhs = a * x + b * y + c * z + d * s;
        p.row_upper = vec![rhs, offset];
        p.a_matrix = CscMatrix::from_coo(
            &[0, 0, 0, 0, 1, 1],
            &[0, 1, 2, 3, 2, 3],
            &[a, b, c, d, -2., 1.],
            2,
            4,
        );
        let separator = CmirSeparator::new(&p);
        let lp = [x, y, z, s];
        let mut cuts = separator.separate(&p, &lp, 12);
        for weights in [[1., 0.], [-1., -0.5], [1., 1.]] {
            cuts.extend(separator.separate_from_multiplier(&p, &lp, &weights));
        }
        for weights in [[1., 0.], [-1., -0.5], [0.1, -0.51], [1. / 3., 0.2]] {
            if let Some(cut) = separator.gmi_from_multiplier(&p, &lp, &weights) {
                cuts.push(cut);
                gmi_count += 1;
            }
        }
        for i in -1..=2 {
            for j in 0..=2 {
                for k in 0..=1 {
                    let (u, v, w) = (i as f64, j as f64, k as f64);
                    let t = (rhs - a * u - b * v - c * w) / d;
                    let hi = 2. * w + offset;
                    let (lo, hi) = if d > 0. {
                        (0., hi.min(t))
                    } else {
                        (0f64.max(t), hi)
                    };
                    if lo > hi {
                        continue;
                    }
                    for h in [lo, hi] {
                        let point = [u, v, w, h];
                        for cut in &cuts {
                            assert!(
                                cut.evaluate(&point) <= cut.rhs + 1e-7,
                                "trial {trial}, row {:?} <= {rhs}, offset {offset}, lp {lp:?}, point {point:?}, cut {cut:?}",
                                [a, b, c, d]
                            );
                            checked += 1;
                        }
                    }
                }
            }
        }
    }
    assert!(checked > 10_000);
    assert!(gmi_count > 100, "only {gmi_count} direct GMI cuts");
}

#[test]
fn cancelled_column_can_reenter_a_gmi_aggregate() {
    // u + x <= 3 and -u - x + v <= -1 imply v <= 2.
    // For z = 0 we also have v <= x/4 + 1.25. For z = 1, x >= 1
    // and v <= 2 give the tight lower bound -3.75 at the point below.
    let mut p = LpProblem::from_parsed_mps(&xepa_core::mps::parse_mps_str(
        "NAME cancel\nROWS\n N cost\n L a\n L b\n G c\nCOLUMNS\n x cost 1.25 a 1\n x b -1 c 0.25\n u a 1 b -1\n v cost -3 b 1\n v c -1\n z cost 1 c 1\nRHS\n rhs a 3 b -1\n rhs c -1.25\nBOUNDS\n LO bound x 1\n UP bound x 3\n LO bound u -1\n UP bound u 4\n UP bound v 4\n BV bound z\nENDATA\n",
    ).unwrap());
    let lp = [1., 2., 2., 0.5];
    let optimum = [1., 2., 2., 1.];
    let lo = p.row_lower.clone();
    let hi = p.row_upper.clone();
    for perm in [
        [0, 1, 2],
        [1, 0, 2],
        [0, 2, 1],
        [2, 0, 1],
        [1, 2, 0],
        [2, 1, 0],
    ] {
        for i in 0..3 {
            p.row_lower[perm[i]] = lo[i];
            p.row_upper[perm[i]] = hi[i];
        }
        p.a_matrix = CscMatrix::from_coo(
            &[0, 0, 1, 1, 1, 2, 2, 2].map(|i| perm[i]),
            &[0, 1, 0, 1, 2, 0, 2, 3],
            &[1., 1., -1., -1., 1., 0.25, -1., 1.],
            3,
            4,
        );
        let separator = CmirSeparator::new(&p);
        let cut = separator.gmi_from_multiplier(&p, &lp, &[1.; 3]).unwrap();
        assert!(!cut.is_satisfied_by(&lp), "{perm:?} {cut:?}");
        assert!(cut.is_satisfied_by(&optimum), "{perm:?} {cut:?}");
        let result = crate::MipSolver::new(p.clone()).solve();
        assert_eq!(result.status, crate::MipStatus::Optimal);
        assert!((result.solution.unwrap().objective + 3.75).abs() <= 1e-7);
        assert!(result.lower_bound <= -3.75 + 1e-7);
        check_equivalent_models(&p);
    }
}

// Change the order of the continuous and integer columns, reverse and
// rescale individual rows, flip the objective sense and add an offset.
// Each transformation has a known inverse and retains the same optima.
fn check_equivalent_models(p: &LpProblem) {
    for shift in 0..4 {
        let mut q = p.clone();
        for values in [&mut q.col_lower, &mut q.col_upper, &mut q.cost] {
            values.rotate_left(shift);
        }
        q.integrality.rotate_left(shift);
        q.col_names.rotate_left(shift);
        let scales = [0.125, -4., 8.];
        for (i, a) in scales.into_iter().enumerate() {
            let l = a * p.row_lower[i];
            let u = a * p.row_upper[i];
            q.row_lower[i] = l.min(u);
            q.row_upper[i] = l.max(u);
        }
        let mut entries = Vec::new();
        for j in 0..4 {
            let (rows, values) = p.a_matrix.col_slice((j + shift) % 4);
            for (&i, &a) in rows.iter().zip(values) {
                entries.push((i, j, scales[i] * a));
            }
        }
        q.a_matrix = CscMatrix::from_coo(
            &entries.iter().map(|t| t.0).collect::<Vec<_>>(),
            &entries.iter().map(|t| t.1).collect::<Vec<_>>(),
            &entries.iter().map(|t| t.2).collect::<Vec<_>>(),
            3,
            4,
        );
        for sign in [1., -1.] {
            if sign < 0. {
                q.sense = xepa_core::ObjSense::Maximize;
                q.cost.iter_mut().for_each(|c| *c = -*c);
            }
            q.offset = 1.125;
            let expected = q.offset - sign * 3.75;
            let mut solver = crate::MipSolver::new(q.clone());
            solver.config.gap_tolerance = 0.;
            let result = solver.solve();
            assert_eq!(result.status, crate::MipStatus::Optimal);
            let answer = result.solution.unwrap();
            assert!(crate::heuristics::valid_incumbent(&q, &answer.x));
            assert!((answer.objective - expected).abs() < 1e-7);
            assert!(result.lower_bound <= expected + 1e-7);
            assert!(result.upper_bound >= expected - 1e-7);
        }
    }
}

#[test]
fn small_gmi_residual_with_a_large_domain() {
    let mut p = LpProblem::from_parsed_mps(&xepa_core::mps::parse_mps_str(
        "NAME wide\nROWS\n N obj\n L cap\nCOLUMNS\n z obj -1 cap 1\n t cap -1\nRHS\n rhs cap 0.75\nBOUNDS\n BV b z\n UP b t 4294967296\nENDATA\n",
    ).unwrap());
    // z - 2^-34 t <= 3/4 permits z = 1 at t = 2^32.
    p.a_matrix.values[1] = -2f64.powi(-34);
    let separator = CmirSeparator::new(&p);
    if let Some(cut) = separator.gmi_from_multiplier(&p, &[0.75, 0.], &[1.]) {
        assert!(cut.is_satisfied_by(&[1., 2f64.powi(32)]), "{cut:?}");
    }
}
