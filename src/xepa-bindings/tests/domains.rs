use xepa_bindings::*;

fn model(lower: &[f64], upper: &[f64], cost: &[f64]) -> Model {
    let n = cost.len();
    Model::from(XepaModel {
        name: "disjunction".into(),
        num_cols: n,
        num_rows: 0,
        a_matrix: CscMatrix::empty(0, n),
        cost: cost.to_vec(),
        col_lower: lower.to_vec(),
        col_upper: upper.to_vec(),
        row_lower: vec![],
        row_upper: vec![],
        offset: 0.,
        sense: ObjSense::Minimize,
        col_names: (0..n).map(|j| format!("x_{j}")).collect(),
        row_names: vec![],
        integrality: vec![Integrality::Continuous; n],
    })
}

fn optimum(m: &Model, expected: f64) -> Vec<f64> {
    let sol = solve_model(
        m,
        XepaOptions {
            gap: 0.,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(sol.status, Status::Optimal, "{sol:?}");
    assert_eq!(sol.x.len(), m.linear.num_cols);
    assert!((sol.objective - expected).abs() < 1e-7, "{sol:?}");
    assert!((sol.bound - expected).abs() < 1e-7, "{sol:?}");
    assert!(sol.basis.is_none() && sol.row_dual.is_empty() && sol.col_dual.is_empty());
    sol.x
}

#[test]
fn signed_semis_preserve_the_isolated_zero_and_integer_interval() {
    let mut m = model(
        &[1.25, -4.2, 1.1, -2.5, 0.],
        &[5.5, -2., 3.9, -1.5, 1.7],
        &[2., -3., -1., 1., -1.],
    );
    for (j, k) in [
        Domain::SemiContinuous,
        Domain::SemiInteger,
        Domain::SemiInteger,
        Domain::SemiContinuous,
        Domain::ImpliedInteger,
    ]
    .into_iter()
    .enumerate()
    {
        m.domains.insert(j, k);
    }
    assert_eq!(optimum(&m, -6.5), [0., 0., 3., -2.5, 1.]);
    assert!(
        m.check_disjunctions(&[0.5, 0., 3., -2.5, 1.], 1e-6)
            .is_err()
    );
    assert!(
        m.check_disjunctions(&[0., 0., 3.1, -2.5, 1.], 1e-6)
            .is_err()
    );
}

#[test]
fn ordered_sets_use_weights_and_allow_negative_members() {
    let mut m = model(&[-1.; 4], &[1.; 4], &[5., -4., 1., 2.]);
    m.sos.push(SpecialOrderedSet {
        kind: SosKind::One,
        members: vec![(2, 2.), (0, 1.), (1, 4.), (3, 3.)],
    });
    optimum(&m, -5.);
    m.sos[0].kind = SosKind::Two;
    optimum(&m, -6.);
    assert!(m.check_disjunctions(&[-1., 1., 0., 0.], 1e-6).is_err());
    m.sos[0].members[0].1 = 1.;
    assert!(m.compile().is_err());
}

#[test]
fn indicator_both_senses_and_trigger_in_the_row() {
    for active_value in [false, true] {
        for fixed in [0., 1.] {
            let mut m = model(&[fixed, -3., 1.], &[fixed, 4., 1.], &[0., -1., 0.]);
            m.domains.insert(0, Domain::Binary);
            m.indicators.push(Indicator {
                binary: 0,
                active_value,
                terms: vec![(2, -1.), (1, 1.), (0, 0.5)],
                lower: 0.,
                upper: 1.,
            });
            let active = (fixed == 1.) == active_value;
            let obj = if active { fixed * 0.5 - 2. } else { -4. };
            optimum(&m, obj);
            m.linear.cost[1] = 1.;
            optimum(&m, if active { 1. - fixed * 0.5 } else { -3. });
        }
    }
}

#[test]
fn drop_no_constraint_on_unsupported_domains_or_metadata() {
    let mut m = model(&[0., 1.], &[1., f64::INFINITY], &[0., 1.]);
    m.domains.insert(1, Domain::SemiInteger);
    assert!(m.compile().is_err());
    m.domains.clear();
    m.indicators.push(Indicator {
        binary: 0,
        active_value: false,
        terms: vec![(1, 1.)],
        lower: 0.,
        upper: 1.,
    });
    assert!(m.compile().is_err());
    m.domains.insert(0, Domain::Binary);
    assert!(m.compile().is_err());
    m.linear.col_upper[1] = 1e10;
    let c = m.compile().unwrap();
    assert_eq!(c.original_columns, 2);
    assert!(m.check_disjunctions(&[1e-9, 1.001], 1e-6).is_err());
    m.hints.incidence.insert(0, (0, 2));
    assert!(m.compile().is_err());
}

#[test]
fn quadratic_cost_does_not_apply_to_auxiliaries() {
    let mut m = model(&[2.], &[5.], &[-3.]);
    m.domains.insert(0, Domain::SemiInteger);
    m.quadratic =
        Some(SparseHessian::from_upper(&CscMatrix::from_coo(&[0], &[0], &[2.], 1, 1)).unwrap());
    let c = m.compile().unwrap();
    assert_eq!(c.quadratic.unwrap().diagonal(), [2., 0.]);
    assert_eq!(optimum(&m, -2.), [2.]);
}

#[test]
fn combined_disjunctions_match_discrete_enumeration() {
    // Exhaust both signs of the trigger and every integer neighbor of the
    // isolated zero, including nonadjacent SOS2 choices.
    for seed in 0..192 {
        let mut state = seed as u64 + 31;
        let mut coefficient = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((state >> 32) % 11) as f64 - 5.
        };
        let cost: Vec<_> = (0..4).map(|_| coefficient()).collect();
        let mut m = model(&[0., 2., -3., 0.], &[1., 3., -2., 2.], &cost);
        m.domains.extend([
            (0, Domain::Binary),
            (1, Domain::SemiInteger),
            (2, Domain::SemiInteger),
            (3, Domain::Integer),
        ]);
        let two = seed % 2 == 0;
        m.sos.push(SpecialOrderedSet {
            kind: if two { SosKind::Two } else { SosKind::One },
            members: vec![(2, 4.), (1, 1.), (3, 2.)],
        });
        let active = seed % 4 < 2;
        let a = coefficient();
        let b = coefficient();
        let c = coefficient();
        m.indicators.push(Indicator {
            binary: 0,
            active_value: active,
            terms: vec![(3, c), (1, a), (2, b)],
            lower: -3.,
            upper: 4.,
        });
        let mut best = f64::INFINITY;
        for z in [0., 1.] {
            for x in [0., 2., 3.] {
                for y in [0., -2., -3.] {
                    for w in [0., 1., 2.] {
                        if (x != 0. && y != 0.) || (!two && w != 0. && (x != 0. || y != 0.)) {
                            continue;
                        }
                        if (z == 1.) == active && !(-3.0..=4.0).contains(&(a * x + b * y + c * w)) {
                            continue;
                        }
                        best = best.min(cost[0] * z + cost[1] * x + cost[2] * y + cost[3] * w);
                    }
                }
            }
        }
        let sol = solve_model(
            &m,
            XepaOptions {
                gap: 0.,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(sol.status, Status::Optimal, "{seed} {sol:?}");
        assert!(
            (sol.objective - best).abs() < 1e-7,
            "{seed} {sol:?} best={best}"
        );
    }
}
