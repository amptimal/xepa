//! Compare checked full-basis recovery and repeated dispatch in one process.
//! Optionally pass an MPS and a feasible dense solution in original column order.
use std::{
    env, fs,
    path::Path,
    time::{Duration, Instant},
};
use xepa_bindings::*;
use xepa_simplex::{
    SimplexStatus,
    session::{LpSession, check_solution},
};

fn basis(n: usize) {
    let p = XepaModel {
        name: "replicas".into(),
        num_cols: n,
        num_rows: n,
        a_matrix: CscMatrix::from_raw((0..=n).collect(), (0..n).collect(), vec![1.; n], n, n),
        row_lower: vec![1.; n],
        row_upper: vec![f64::INFINITY; n],
        col_lower: vec![0.; n],
        col_upper: vec![2.; n],
        cost: vec![2.; n],
        integrality: vec![Integrality::Continuous; n],
        sense: ObjSense::Minimize,
        offset: 0.,
        row_names: vec![],
        col_names: vec![],
    };
    let end = Instant::now() + Duration::from_secs(30);
    let point = grouped::solve(&p, end, true, true, |_, _, _| None).unwrap();
    for i in 0..5 {
        for lift in [i % 2 == 0, i % 2 != 0] {
            let mut s = LpSession::new(p.clone());
            let t = Instant::now();
            let (pushes, r) = if lift {
                point.crossover(&mut s, end, 1e-7).unwrap()
            } else {
                s.crossover(&point.x, &point.prices, 30.)
            };
            let secs = t.elapsed().as_secs_f64();
            assert!(s.has_basis() && r.status == SimplexStatus::Optimal);
            assert!(check_solution(&p, &r.x, &r.y).unwrap().acceptable(1e-7));
            assert!((r.objective - 2. * n as f64).abs() < 1e-6);
            println!("basis,{i},{lift},{secs:.6},{pushes},{}", r.objective);
        }
    }
}

// Supply each region from one binary block or the spot market.
// Each edit reverses the relative cost of one block. Both solvers
// receive the same incumbent before the clock starts.
fn root(n: usize) {
    let mut p = XepaModel {
        name: "supply".into(),
        num_cols: 2 * n,
        num_rows: n,
        a_matrix: CscMatrix::from_raw(
            (0..=2 * n).collect(),
            (0..2 * n).map(|j| j % n).collect(),
            vec![1.; 2 * n],
            n,
            2 * n,
        ),
        row_lower: vec![1.; n],
        row_upper: vec![1.; n],
        col_lower: vec![0.; 2 * n],
        col_upper: vec![1.; 2 * n],
        cost: (0..2 * n)
            .map(|j| {
                if j < n {
                    1. + j as f64 / (n * 2) as f64
                } else {
                    2.
                }
            })
            .collect(),
        integrality: (0..2 * n)
            .map(|j| {
                if j < n {
                    Integrality::Binary
                } else {
                    Integrality::Continuous
                }
            })
            .collect(),
        sense: ObjSense::Minimize,
        offset: 0.,
        row_names: vec![],
        col_names: vec![],
    };
    let options = XepaOptions {
        gap: 0.,
        seconds: 5.,
        threads: 1,
        ..Default::default()
    };
    let mut session = XepaMipSession::new(p.clone()).unwrap();
    let mut x = vec![0.; 2 * n];
    x[n..].fill(1.);
    for i in 0..6 {
        session.set_start(x.clone()).unwrap();
        if i > 0 {
            p.cost[i] = 3.;
            session.change_cost(i, 3.).unwrap();
        }
        let mut fresh = XepaMipSession::new(p.clone()).unwrap();
        fresh.set_start(x.clone()).unwrap();
        let exact = p.cost[..n].iter().map(|&c| c.min(2.)).sum::<f64>();
        for warm in [i % 2 == 1, i % 2 == 0] {
            let s = if warm { &mut session } else { &mut fresh };
            let start = Instant::now();
            let r = s.solve(options).unwrap();
            let time = start.elapsed().as_secs_f64();
            println!("root,{i},{warm},{time:.6},{},{:.9}", r.nodes, r.objective);
            assert_eq!(r.status, Status::Optimal);
            assert!((r.objective - exact).abs() < 1e-7);
            x = r.x;
        }
    }
    assert_eq!(session.root_reuses(), 5);
}

fn dispatch(p: XepaModel, x: Vec<f64>) {
    let options = XepaOptions {
        seconds: 15.,
        require_basis: true,
        barrier: false,
        threads: 1,
        ..Default::default()
    };
    let new_session = || {
        let mut s = XepaMipSession::new(p.clone()).unwrap();
        s.set_start(x.clone()).unwrap();
        s
    };
    let j = (0..p.num_cols)
        .find(|&j| p.integrality[j] == Integrality::Continuous && p.cost[j] != 0. && x[j] > 0.)
        .unwrap();
    let mut session = new_session();
    let changes = [0., 0.01, 0.02, 0.03, 0.04, 30., -10., 0.];
    for (i, delta) in changes.into_iter().enumerate() {
        let mut cold = new_session();
        let mut values = [0.; 2];
        for warm in [i % 2 == 1, i % 2 == 0] {
            let s = if warm { &mut session } else { &mut cold };
            s.change_cost(j, p.cost[j] + delta).unwrap();
            let start = Instant::now();
            let r = s.price_commitment(options).unwrap();
            let secs = start.elapsed().as_secs_f64();
            println!(
                "dispatch,{i},{warm},{secs:.6},{},{:.9}",
                r.iterations, r.objective
            );
            assert_eq!(r.status, Status::Optimal);
            assert!(r.basis.is_some());
            values[usize::from(warm)] = r.objective;
        }
        assert!((values[0] - values[1]).abs() < 1e-7 * values[0].abs().max(1.));
    }
    assert_eq!(session.pricing_reuses(), changes.len() - 1);
}

fn main() {
    println!("task,step,reuse,seconds,work,objective");
    basis(4096);
    root(1024);
    if let Some(path) = env::args().nth(1) {
        let p =
            XepaModel::from_owned_mps(xepa_core::mps::parse_mps_file(Path::new(&path)).unwrap());
        let values =
            fs::read_to_string(env::args().nth(2).expect("supply a dense solution file")).unwrap();
        dispatch(
            p,
            values
                .split_whitespace()
                .map(|s| s.parse().unwrap())
                .collect(),
        );
    }
}
