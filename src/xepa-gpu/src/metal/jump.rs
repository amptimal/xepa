use super::device::{Launch, Session};
use super::*;
pub(super) fn run(
    p: &LpProblem,
    seed: &[f64],
    end: Instant,
    stop: impl Fn() -> bool,
    mut emit: impl FnMut(Vec<f64>),
) -> Option<usize> {
    let (n, m) = (p.num_cols, p.num_rows);
    if n == 0
        || m == 0
        || seed.len() != n
        || n + m > 4_000_000
        || p.a_matrix.nnz() > 20_000_000
        || stop()
        || Instant::now() >= end
    {
        return None;
    }
    // Scale zero-copy Metal primal swarm up to 256 concurrent trajectories within unified memory.
    let b = (8_000_000 / (n + m)).clamp(4, 256);
    let mut dev = Session::new()?;
    let a = &p.a_matrix;
    let mut rows = Vec::with_capacity(4 * m);
    let mut scale = vec![1e-10f32; m];
    for (&i, &v) in a.row_indices.iter().zip(&a.values) {
        scale[i] = scale[i].max(v.abs() as f32);
    }
    for (i, &s) in scale.iter().enumerate() {
        rows.extend([p.row_lower[i] as f32, p.row_upper[i] as f32, s.recip(), 0.]);
    }
    let cost = p.cost.iter().map(|a| a.abs()).fold(1e-10, f64::max);
    let mut cols = Vec::with_capacity(4 * n);
    let mut x = vec![0.; b * n];
    let mut rnd = 824307u32;
    for (j, &v) in seed.iter().enumerate() {
        let (mut l, mut u) = (p.col_lower[j], p.col_upper[j]);
        let int = p.integrality[j] != Integrality::Continuous;
        if int {
            l = l.ceil();
            u = u.floor();
        }
        if l > u || !v.is_finite() {
            return None;
        }
        cols.extend([
            l as f32,
            u as f32,
            (p.cost[j] / cost) as f32,
            if int { 1. } else { 0. },
        ]);
        for path in 0..b {
            rnd = rnd.wrapping_mul(1664525).wrapping_add(1013904223);
            let r = if !int {
                v
            } else if path == 0 {
                v.round()
            } else if path % 4 == 3 && rnd % 10 == 0 {
                v.round() + if rnd & 16 == 0 { 1. } else { -1. }
            } else {
                v.floor() + f64::from(v - v.floor() > rnd as f64 / 4294967296.)
            };
            x[path * n + j] = r.clamp(l, u) as f32;
        }
    }
    let sx = dev.f(&x)?;
    let sa = dev.alloc(m * b)?;
    let sviol = dev.alloc(b)?;
    let csr = a.to_csr();
    let rptr = dev.indices(&csr.row_ptrs)?;
    let rcol = dev.indices(&csr.col_indices)?;
    let rval = dev.f(&csr.values.iter().map(|&v| v as f32).collect::<Vec<_>>())?;
    let slots = [
        dev.indices(&a.col_ptrs)?,
        dev.indices(&a.row_indices)?,
        dev.f(&a.values.iter().map(|&v| v as f32).collect::<Vec<_>>())?,
        dev.f(&cols)?,
        dev.f(&rows)?,
        sx,
        sa,
        dev.alloc(n * b)?,
        sviol,
    ];
    // Initialize all b*m trajectory activities directly on GPU once (zero CPU roundtrips per epoch).
    dev.run(&[Launch::new(
        c"jump_init_act",
        m * b,
        &[rptr, rcol, rval, sx, sa],
        &[n as u32, m as u32, b as u32],
    )])?;
    let mut steps = 0;
    for epoch in 0..64 {
        if stop() || Instant::now() >= end {
            break;
        }
        let count = if epoch < 2 { 4 } else { 16 };
        // Periodically refresh exact GPU activities every 16 epochs to prevent fp32 drift.
        let mut jobs = Vec::with_capacity(2);
        if epoch > 0 && epoch % 16 == 0 {
            jobs.push(Launch::new(
                c"jump_init_act",
                m * b,
                &[rptr, rcol, rval, sx, sa],
                &[n as u32, m as u32, b as u32],
            ));
        }
        jobs.push(Launch::new(
            c"jump",
            128 * b,
            &slots,
            &[n as u32, m as u32, steps as u32, count],
        ));
        dev.run(&jobs)?;
        steps += count as usize;
        // Read back only b violation floats (zero m*b CPU readback).
        let mut rank: Vec<(f32, usize)> = dev
            .read(sviol)
            .iter()
            .copied()
            .enumerate()
            .map(|(i, e)| (e, i))
            .collect();
        rank.sort_by(|a, b| a.0.total_cmp(&b.0));
        for &(_, path) in rank.iter().take(4) {
            if stop() || Instant::now() >= end {
                break;
            }
            emit(
                dev.read(sx)[path * n..][..n]
                    .iter()
                    .map(|&v| v as f64)
                    .collect(),
            );
        }
    }
    Some(steps)
}
