//! Compare filtered and unfiltered leaving-row scans on identical sparse
//! updates, including one rebuild per 128 pivots. This measures pricing
//! overhead only. A mismatch in the pivot sequence fails the run.
use crate::{
    crash::slack_basis,
    data::SimplexData,
    pricing::{DualPricing, PricingStrategy},
};
use std::time::Instant;

fn trial(m: usize, stride: usize, touched: usize, filtered: bool) -> (Vec<usize>, f64) {
    let data = SimplexData::from_raw(
        m,
        1,
        &[0, 1],
        &[0],
        &[1.],
        &[0.],
        &[0.],
        &[1.],
        &vec![0.; m],
        &vec![1.; m],
    );
    let basis = slack_basis(&data);
    let mut pricing = DualPricing::new(PricingStrategy::DualSteepestEdge, m);
    let mut seed = 197;
    let mut draw = || {
        seed = u64::wrapping_mul(seed, 6364136223846793005).wrapping_add(1);
        (seed >> 32) as usize
    };
    let mut x: Vec<_> = (0..m)
        .map(|k| {
            if k % stride == 0 {
                -(draw() as f64)
            } else {
                0.
            }
        })
        .collect();
    let mut trace = Vec::with_capacity(1024);
    let mut rows = Vec::with_capacity(touched + 1);
    let start = Instant::now();
    for i in 0..1024 {
        if i % 128 == 0 {
            // Positive edge requires the unfiltered list. Disable it
            // before the pivot so both scans use the same merit rule.
            pricing.pe_enabled = !filtered;
            pricing.rebuild_infeasible_list(&data, &basis, &x, 1e-7);
            pricing.pe_enabled = false;
        }
        let (k, _, _) = pricing.find_leaving(&data, &basis, &x, 1e-7).unwrap();
        trace.push(k);
        x[k] = 0.;
        rows.clear();
        rows.push(k);
        for _ in 0..touched {
            let j = draw() % m;
            rows.push(j);
            x[j] = if j % stride == 0 { draw() as f64 } else { 0. };
            pricing.weights[j] = (1 + draw() % 256) as f64;
        }
        pricing.refresh_rows(&data, &basis, &x, 1e-7, rows.iter().copied());
    }
    (trace, start.elapsed().as_secs_f64())
}

#[test]
#[ignore = "manual pricing benchmark"]
fn pricing_benchmark() {
    println!("rows,stride,touched,repeat,full,filtered");
    for (m, stride, touched) in [
        (32768, 4, 16),
        (262144, 16, 32),
        (262144, 2, 32),
        (524288, 4, 256),
        (262144, 2, 16384),
    ] {
        for i in 0..4 {
            let (a, t) = trial(m, stride, touched, i % 2 == 1);
            let (b, u) = trial(m, stride, touched, i % 2 == 0);
            assert_eq!(a, b);
            let (full, filtered) = if i % 2 == 0 { (t, u) } else { (u, t) };
            println!("{m},{stride},{touched},{i},{full},{filtered}");
        }
    }
}
