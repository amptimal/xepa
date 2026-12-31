//! Double precision reference and portable backend for the Metal iteration.
//! Each axis owns its updates. Dot products visit the original entries in
//! order, so enabling more workers does not change the reduction order.
use super::{Epoch, Point, Scaling, chunk, stopped, valid};
use crate::PdlpSolver;
use rayon::prelude::*;
use std::time::Instant;
use xepa_core::LpProblem;

struct Coordinate {
    lower: f64,
    upper: f64,
    cost: f64,
    step: f64,
    anchor: f64,
    current: f64,
    projected: f64,
    delta: f64,
}
impl Coordinate {
    fn new(lower: f64, upper: f64, cost: f64, sum: f64, initial: f64) -> Self {
        Self {
            lower,
            upper,
            cost,
            step: 0.94 / sum.max(1e-4),
            anchor: initial,
            current: initial,
            projected: initial,
            delta: 0.,
        }
    }
    #[inline]
    fn advance<const PRIMAL: bool>(&mut self, dot: f64, weight: f64, mix: f64) -> f64 {
        let z = if PRIMAL {
            (self.step / weight)
                .mul_add(dot - self.cost, self.current)
                .clamp(self.lower, self.upper)
        } else {
            let step = self.step * weight;
            step.mul_add(self.lower - dot, self.current).max(0.)
                + step.mul_add(self.upper - dot, self.current).min(0.)
        };
        self.projected = z;
        self.delta = z - self.current;
        let reflected = z + self.delta;
        self.current = mix.mul_add(self.anchor - reflected, reflected);
        if PRIMAL { reflected } else { self.current }
    }
}

struct Axis<'a> {
    ptr: &'a [usize],
    idx: &'a [usize],
    values: &'a [f64],
    state: Vec<Coordinate>,
    output: Vec<f64>,
}
impl Axis<'_> {
    fn advance<const PRIMAL: bool>(
        &mut self,
        input: &[f64],
        epoch: &Epoch,
        parallel: bool,
        multiplier: f64,
    ) {
        let mix = 1. / (epoch.age + 2) as f64;
        let weight = if PRIMAL {
            epoch.weight / multiplier
        } else {
            epoch.weight * multiplier
        };
        let update = |(j, (coord, out)): (usize, (&mut Coordinate, &mut f64))| {
            let mut dot = 0.;
            for k in self.ptr[j]..self.ptr[j + 1] {
                dot = self.values[k].mul_add(input[self.idx[k]], dot);
            }
            *out = coord.advance::<PRIMAL>(dot, weight, mix);
        };
        if parallel {
            self.state
                .par_iter_mut()
                .zip(&mut self.output)
                .enumerate()
                .with_min_len(512)
                .for_each(update);
        } else {
            self.state
                .iter_mut()
                .zip(&mut self.output)
                .enumerate()
                .for_each(update);
        }
    }
    fn rollback(&mut self) {
        for (v, out) in self.state.iter_mut().zip(&mut self.output) {
            v.current = v.anchor;
            *out = v.anchor;
        }
    }

    fn norm(&self) -> f64 {
        self.state
            .iter()
            .map(|v| v.delta * v.delta)
            .sum::<f64>()
            .sqrt()
    }
    fn restart(&mut self, tight: bool) -> f64 {
        let mut distance = 0.;
        for (v, out) in self.state.iter_mut().zip(&mut self.output) {
            let change = if tight {
                v.projected - v.anchor
            } else {
                v.delta
            };
            distance += change * change;
            v.current = v.projected;
            v.anchor = v.projected;
            *out = v.projected;
        }
        distance.sqrt()
    }
    fn point(&self, scale: &[f64], unit: f64) -> Vec<f64> {
        self.state
            .iter()
            .zip(scale)
            .map(|(v, s)| v.projected * s / unit)
            .collect()
    }
}

/// Produce a bounded-work FP64 crossover seed from native row and column
/// intervals. This advisory routine makes no infeasibility or optimality claims.
/// To enable parallel products run inside an xepa_core execution pool.
pub fn proposal(
    p: &LpProblem,
    seed: Option<&[f64]>,
    limit: usize,
    end: Instant,
    tol: f64,
) -> Option<Point> {
    if limit == 0
        || p.num_cols == 0
        || p.num_rows == 0
        || stopped(end)
        || !valid(p)
        || !tol.is_finite()
        || tol < 0.
        || seed.is_some_and(|s| s.len() != p.num_cols || s.iter().any(|v| !v.is_finite()))
    {
        return None;
    }
    let tight = tol < 1e-5 && limit > 32;
    let scale = Scaling::new(p, limit, tight, end, |x| x)?;
    let a = &p.a_matrix;
    let mut csr = a.to_csr();
    for i in 0..p.num_rows {
        if i % 16384 == 0 && stopped(end) {
            return None;
        }
        for k in csr.row_ptrs[i]..csr.row_ptrs[i + 1] {
            csr.values[k] = csr.values[k] * scale.rs[i] * scale.cs[csr.col_indices[k]];
        }
    }
    let mut x = Axis {
        ptr: &a.col_ptrs,
        idx: &a.row_indices,
        values: &scale.values,
        output: vec![0.; p.num_cols],
        state: scale
            .cs
            .iter()
            .enumerate()
            .map(|(j, &s)| {
                let value = seed
                    .map_or(0., |seed| seed[j])
                    .clamp(p.col_lower[j], p.col_upper[j]);
                Coordinate::new(
                    p.col_lower[j] / s,
                    p.col_upper[j] / s,
                    p.cost[j] * s * scale.unit,
                    scale.cols[j],
                    value / s,
                )
            })
            .collect(),
    };
    let mut y = Axis {
        ptr: &csr.row_ptrs,
        idx: &csr.col_indices,
        values: &csr.values,
        output: vec![0.; p.num_rows],
        state: scale
            .rs
            .iter()
            .enumerate()
            .map(|(i, &s)| {
                Coordinate::new(
                    p.row_lower[i] * s,
                    p.row_upper[i] * s,
                    0.,
                    scale.rows[i],
                    0.,
                )
            })
            .collect(),
    };
    let parallel = a.nnz() >= 100_000
        && rayon::current_thread_index().is_some()
        && rayon::current_num_threads() > 1;
    let mut epoch = Epoch::default();
    let enabled = std::env::var("XEPA_PDHG_LINE_SEARCH").as_deref() == Ok("1");
    let mut control = super::StepControl::new();
    let mut best = None;
    let mut steps = 0;
    let period = chunk(a.nnz(), 1, tight);
    while steps < limit && !stopped(end) {
        x.advance::<true>(&y.output, &epoch, parallel, control.multiplier);
        y.advance::<false>(&x.output, &epoch, parallel, control.multiplier);
        steps += 1;
        epoch.age += 1;
        if steps % period != 0 && steps < limit && !stopped(end) {
            continue;
        }
        if enabled {
            let energy = |axis: &Axis<'_>, sums: &[f64]| {
                axis.state
                    .iter()
                    .zip(sums)
                    .map(|(v, s)| v.delta * v.delta * s.max(1e-4))
                    .sum::<f64>()
            };
            let metric =
                epoch.weight * energy(&x, &scale.cols) + energy(&y, &scale.rows) / epoch.weight;
            let interaction = y
                .state
                .iter()
                .enumerate()
                .map(|(i, v)| {
                    let mut dot = 0.;
                    for q in y.ptr[i]..y.ptr[i + 1] {
                        dot = y.values[q].mul_add(x.state[y.idx[q]].delta, dot);
                    }
                    v.delta * dot
                })
                .sum::<f64>();
            if !control.accept(metric, interaction) {
                x.rollback();
                y.rollback();
                epoch.reset();
                continue;
            }
        }
        let e = (epoch.weight * x.norm()).hypot(y.norm());
        if !e.is_finite() {
            break;
        }
        let xp = x.point(&scale.cs, 1.);
        let yp = y.point(&scale.rs, scale.unit);
        let residual = PdlpSolver::point_error(p, &xp, &yp);
        if residual.is_finite() && best.as_ref().is_none_or(|z: &Point| residual < z.residual) {
            best = Some(Point {
                x: xp,
                y: yp,
                iterations: steps,
                compensated_iterations: 0,
                residual,
            });
        }
        if residual <= tol {
            break;
        }
        if epoch.should_restart(e, steps, tight) {
            control.restart();
            epoch.restart(x.restart(tight), y.restart(tight));
        }
    }
    best.map(|mut v| {
        v.iterations = steps;
        v
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        sync::{Arc, atomic::AtomicBool},
        time::Duration,
    };
    use xepa_core::{ObjSense, execution, mps::parse_mps_str, sparse::CscMatrix};

    fn model() -> LpProblem {
        LpProblem::from_owned_mps(parse_mps_str(
          "NAME native\nROWS\n N obj\n G a\n L b\nCOLUMNS\n x obj 1 a 1\n x b 1\n y obj 2 a 1\n y b -1\nRHS\n r a 3 b 4\nRANGES\n s a 3\nBOUNDS\n LO b x -1\n UP b x 5\n UP b y 5\nENDATA\n").unwrap())
    }
    fn end() -> Instant {
        Instant::now() + Duration::from_secs(8)
    }

    #[test]
    fn two_senses_and_interval_duals() {
        let mut p = model();
        for (sense, objective, price) in
            [(ObjSense::Minimize, 3., 1.), (ObjSense::Maximize, 11., 1.)]
        {
            p.sense = sense;
            let point = proposal(&p, Some(&[2., 3.]), 4096, end(), 1e-10).unwrap();
            assert!(point.residual <= 1e-10, "{point:?}");
            assert!((point.x[0] + 2. * point.x[1] - objective).abs() < 1e-9);
            assert!((point.y[0] - price).abs() < 1e-9);
            assert!(point.y[1].abs() < 1e-9);
            assert_eq!(point.compensated_iterations, 0);
        }
    }
    #[test]
    fn stopped_or_invalid_requests_do_no_work() {
        let mut p = model();
        assert!(proposal(&p, None, 64, Instant::now(), 1e-8).is_none());
        assert!(proposal(&p, Some(&[1.]), 64, end(), 1e-8).is_none());
        assert!(proposal(&p, Some(&[1., f64::NAN]), 64, end(), 1e-8).is_none());
        execution::with_stop(Some(Arc::new(AtomicBool::new(true))), || {
            assert!(proposal(&p, None, 64, end(), 1e-8).is_none());
        });
        p.a_matrix.row_indices[0] = p.num_rows;
        assert!(proposal(&p, None, 64, end(), 1e-8).is_none());
    }
    #[test]
    fn parallel_products_keep_serial_reduction_order() {
        let mut p = model();
        let n = 2048;
        let mut rows = Vec::new();
        let mut cols = Vec::new();
        let mut values = Vec::new();
        for j in 0..n {
            for k in 0..50 {
                cols.push(j);
                rows.push((j * 13 + k) % n);
                values.push((j % 31 + 1) as f64 / (1 + k) as f64);
            }
        }
        p.num_rows = n;
        p.num_cols = n;
        p.a_matrix = CscMatrix::from_coo(&rows, &cols, &values, n, n);
        p.row_lower = vec![1.; n];
        p.row_upper = vec![f64::INFINITY; n];
        p.col_lower = vec![0.; n];
        p.col_upper = vec![5.; n];
        p.cost = (1..=n).map(|j| (j % 5 + 1) as f64).collect();
        p.integrality.resize(n, xepa_core::Integrality::Continuous);
        let compute = |workers| {
            execution::run(workers, || proposal(&p, None, 5, end(), 0.).unwrap()).unwrap()
        };
        let a = compute(1);
        let b = compute(4);
        assert_eq!(a.x, b.x);
        assert_eq!(a.y, b.y);
        assert_eq!(a.residual, b.residual);
    }
}
