use super::device::{Launch, Session};
use super::*;
use crate::PdlpSolver;
use crate::reflected::{Epoch, Scaling, chunk, stopped};

/// GPU summaries guide restart scheduling. Accepted residuals still use
/// the original unscaled matrix in double precision.
struct AxisSummary {
    len: usize,
    row: bool,
    slots: [u32; 10],
    long: usize,
    index: u32,
}

impl AxisSummary {
    fn enqueue(&self, jobs: &mut Vec<Launch>, mode: u32) {
        if self.long != 0 {
            let s = &self.slots;
            let wide_name = match mode {
                1 => c"wide_pair",
                2 => c"wide_mixed",
                _ => c"wide",
            };
            jobs.push(Launch::new(
                wide_name,
                self.long * 128,
                &[
                    s[0],
                    s[1],
                    s[2],
                    self.index,
                    if self.row { s[4] } else { s[5] },
                    s[6],
                ],
                &[1],
            ));
        }
        jobs.push(Launch::new(
            c"kkt_axis",
            self.len.next_multiple_of(128),
            &self.slots,
            &[self.len as u32, self.row as u32, mode],
        ));
    }

    fn read(&self, d: &Session) -> [f64; 6] {
        let mut r = [0.0_f64; 6];
        for part in d.read(self.slots[9]).chunks_exact(6) {
            for j in 0..4 {
                r[j] += part[j] as f64;
            }
            for j in 4..6 {
                r[j] = r[j].max(part[j] as f64);
            }
        }
        r
    }
}

fn estimate(axes: &[AxisSummary; 2], d: &Session, unit: f64) -> (f64, f64, f64) {
    let x = axes[0].read(d);
    let y = axes[1].read(d);
    let unit = unit.abs();
    let primal = x[0];
    let dual = x[1] + y[1];
    let gap = (primal - dual).abs().max(x[2] + y[2]) / (unit + primal.abs() + dual.abs());
    let err = x[4].max(y[4]).max(x[5].max(y[5]) / unit).max(gap);
    (x[3].sqrt(), y[3].sqrt(), err)
}

fn norm(v: &[f32]) -> f64 {
    v.iter().map(|&v| (v as f64).powi(2)).sum::<f64>().sqrt()
}

fn split(value: f64) -> [f32; 2] {
    let hi = value as f32;
    let lo = if value.is_finite() {
        (value - hi as f64) as f32
    } else {
        0.
    };
    [hi, lo]
}

fn movement(d: &Session, projected: u32, anchor: u32, n: usize, paired: bool) -> f64 {
    let w = if paired { 2 } else { 1 };
    d.read(projected)
        .chunks_exact(w)
        .zip(d.read(anchor).chunks_exact(w))
        .take(n)
        .map(|(v, a)| {
            let gap = v[0] as f64 - a[0] as f64;
            (gap + if paired {
                v[1] as f64 - a[1] as f64
            } else {
                0.
            })
            .powi(2)
        })
        .sum::<f64>()
        .sqrt()
}

fn unscale(data: &[f32], factors: &[f64], unit: f64, paired: bool) -> Vec<f64> {
    let width = if paired { 2 } else { 1 };
    data.chunks_exact(width)
        .zip(factors)
        .map(|(v, scale)| {
            let x = v[0] as f64 + if paired { v[1] as f64 } else { 0. };
            x * scale / unit
        })
        .collect()
}

struct Axis<'a> {
    scale: &'a [f64],
    sums: &'a [f64],
    values: u32,
    spec: u32,
    current: u32,
    anchor: u32,
}

// Reconstruct both matrix orientations from f64 unless `keep_f32_matrix` is
// true (all scaled matrix entries are provably bit-exact in f32, so the compact
// f32 matrix buffers are kept as-is while iterates/specs promote to float2).
fn promote(
    d: &mut Session,
    p: &LpProblem,
    col: Axis<'_>,
    row: Axis<'_>,
    unit: f64,
    point: &Point,
    keep_f32_matrix: bool,
    end: Instant,
) -> Option<()> {
    if !keep_f32_matrix {
        let a = &p.a_matrix;
        let mut offsets = vec![0usize; p.num_rows + 1];
        let csc = d.pairs(col.values);
        for j in 0..p.num_cols {
            if j % 16384 == 0 && stopped(end) {
                return None;
            }
            for k in a.col_ptrs[j]..a.col_ptrs[j + 1] {
                let i = a.row_indices[k];
                offsets[i + 1] += 1;
                csc[k] = split(a.values[k] * row.scale[i] * col.scale[j]);
            }
        }
        for i in 0..p.num_rows {
            offsets[i + 1] += offsets[i];
        }
        // Match CscMatrix::to_csr's stable scatter, including duplicate entries.
        let csr = d.pairs(row.values);
        for j in 0..p.num_cols {
            if j % 16384 == 0 && stopped(end) {
                return None;
            }
            for k in a.col_ptrs[j]..a.col_ptrs[j + 1] {
                let i = a.row_indices[k];
                csr[offsets[i]] = split(a.values[k] * row.scale[i] * col.scale[j]);
                offsets[i] += 1;
            }
        }
    }
    for (axis, primal, seed) in [(&col, true, &point.x), (&row, false, &point.y)] {
        for (i, args) in d.pairs(axis.spec).chunks_exact_mut(4).enumerate() {
            if i % 16384 == 0 && stopped(end) {
                return None;
            }
            let s = axis.scale[i];
            let step = 0.94 / axis.sums[i].max(1e-4);
            let (lo, hi) = if primal {
                (p.col_lower[i], p.col_upper[i])
            } else {
                (p.row_lower[i], p.row_upper[i])
            };
            let values = if primal {
                [lo / s, hi / s, p.cost[i] * s * unit, step]
            } else {
                [lo * s, hi * s, step, 0.]
            };
            if (lo.is_finite() && !(values[0] as f32).is_finite())
                || (hi.is_finite() && !(values[1] as f32).is_finite())
                || !(values[2] as f32).is_finite()
            {
                return None;
            }
            args.copy_from_slice(&values.map(split));
        }
        let factor = if primal { 1. } else { unit };
        for (i, dest) in d.pairs(axis.current).iter_mut().enumerate() {
            *dest = split(seed[i] * factor / axis.scale[i]);
            if !dest[0].is_finite() {
                return None;
            }
        }
        d.copy(axis.current, axis.anchor);
    }
    Some(())
}

pub(super) fn run(
    p: &LpProblem,
    tasks: &[Task],
    seed: Option<&[f64]>,
    limit: usize,
    end: Instant,
    tol: f64,
    precision: Precision,
) -> Option<Vec<Point>> {
    let (n, m, b) = (p.num_cols, p.num_rows, tasks.len());
    if b == 0
        || b > 128
        || m == 0
        || n == 0
        || limit == 0
        || stopped(end)
        || !tol.is_finite()
        || tol < 0.
        || seed.is_some_and(|x| x.len() != n || x.iter().any(|v| !v.is_finite()))
    {
        return None;
    }
    let single = matches!(tasks, [Task::Original]);
    let tight = single && tol < 1e-5 && limit > 32;
    let can_promote = tight && precision == Precision::Adaptive;
    let words = if can_promote { 2 } else { 1 };
    let a = &p.a_matrix;
    if (n + m).checked_mul(b)? > 24_000_000 || a.nnz() > 50_000_000 || a.nrows != m || a.ncols != n
    {
        return None;
    }
    let mut d = Session::new()?;
    let Scaling {
        cs,
        rs,
        rows,
        cols,
        values: v,
        unit,
        exact_f32,
    } = Scaling::new(p, limit, tight, end, |v| v as f32)?;
    let mat_words = if can_promote && !exact_f32 { 2 } else { 1 };
    let mut units = Vec::with_capacity(b);
    for &t in tasks {
        units.push(match t {
            Task::Original => unit,
            Task::Extreme { col, sign: s } if col < n && matches!(s, -1 | 1) => 1. / cs[col],
            Task::Branch { col, lower, upper } if col < n && lower <= upper => unit,
            _ => return None,
        });
    }
    let mut spec = Vec::with_capacity(4 * n * b);
    let mut x = Vec::with_capacity(n * b);
    for j in 0..n {
        if j % 16384 == 0 && stopped(end) {
            return None;
        }
        for (l, &task) in tasks.iter().enumerate() {
            let (mut lo, mut hi) = (p.col_lower[j], p.col_upper[j]);
            let cost = match task {
                Task::Extreme { col, sign } => {
                    if col == j {
                        sign as f64
                    } else {
                        0.
                    }
                }
                Task::Branch { col, lower, upper } if col == j => {
                    lo = lo.max(lower);
                    hi = hi.min(upper);
                    p.cost[j]
                }
                _ => p.cost[j],
            };
            if !(lo <= hi) {
                return None;
            }
            x.push((seed.map_or(0., |v| v[j]).clamp(lo, hi) / cs[j]) as f32);
            spec.extend([
                (lo / cs[j]) as f32,
                (hi / cs[j]) as f32,
                (cost * cs[j] * units[l]) as f32,
                (0.94 / cols[j].max(1e-4)) as f32,
            ]);
        }
    }
    let col = d.staged(&spec, words)?;
    drop(spec);
    let mut r = Vec::with_capacity(m * 4);
    for i in 0..m {
        r.extend([
            (p.row_lower[i] * rs[i]) as f32,
            (p.row_upper[i] * rs[i]) as f32,
            (0.94 / rows[i].max(1e-4)) as f32,
            0.,
        ]);
    }
    let row = d.staged(&r, words)?;
    drop(r);
    if stopped(end) {
        return None;
    }
    let csc = [
        d.indices(&a.col_ptrs)?,
        d.indices(&a.row_indices)?,
        d.staged(&v, mat_words)?,
    ];
    drop(v);
    let long = |ptr: &[usize]| {
        ptr.windows(2)
            .enumerate()
            .filter_map(|(i, p)| (p[1] - p[0] > 64).then_some(i))
            .collect::<Vec<_>>()
    };
    let wc = long(&a.col_ptrs);
    let wr;
    let csr = {
        let a = a.to_csr();
        wr = long(&a.row_ptrs);
        let mut v = Vec::with_capacity(a.nnz());
        for i in 0..m {
            if i % 16384 == 0 && stopped(end) {
                return None;
            }
            for k in a.row_ptrs[i]..a.row_ptrs[i + 1] {
                v.push((a.values[k] * rs[i] * cs[a.col_indices[k]]) as f32)
            }
        }
        [
            d.indices(&a.row_ptrs)?,
            d.indices(&a.col_indices)?,
            d.staged(&v, mat_words)?,
        ]
    };
    let sx = d.staged(&x, words)?;
    let ax = d.staged(&x, words)?;
    drop(x);
    let sy = d.alloc(m * b * words)?;
    let ay = d.alloc(m * b * words)?;
    let px = d.alloc(n * b * words)?;
    let py = d.alloc(m * b * words)?;
    let reflect = d.alloc(n * b * words)?;
    let dx = d.alloc(n * b)?;
    let dy = d.alloc(m * b)?;
    let cidx = d.indices(&wc)?;
    let ridx = d.indices(&wr)?;
    let products = d.alloc(
        (if wc.is_empty() { 0 } else { n }).max(if wr.is_empty() { 0 } else { m }) * b * words,
    )?;
    let ps = [
        csc[0], csc[1], csc[2], col, ax, sx, sy, reflect, px, dx, products,
    ];
    let ds = [
        csr[0], csr[1], csr[2], row, ay, sy, reflect, py, dy, products,
    ];
    let mut paired = false;
    let mut compensated_iterations = 0;
    let mut stalled = 0;
    let mut reference = f64::INFINITY;
    let mut best = None;
    let mut steps = 0usize;
    let mut epoch = Epoch::default();
    let mut control = crate::reflected::StepControl::new();
    let interactions = if single && std::env::var("XEPA_PDHG_LINE_SEARCH").as_deref() != Ok("0") {
        Some(d.alloc(m)?)
    } else {
        None
    };
    let summaries = if single
        && match std::env::var("XEPA_METAL_KKT").as_deref() {
            Ok("1") => true,
            Ok("0") => false,
            _ => a.nnz() >= 4_096,
        } {
        let mut axis = |row: bool, matrix: [u32; 3], spec, delta, factors: &[f64], long, index| {
            let len = factors.len();
            let scale = d.f(&factors.iter().map(|&v| v as f32).collect::<Vec<_>>())?;
            let out = d.alloc(6 * len.div_ceil(128))?;
            Some(AxisSummary {
                len,
                row,
                slots: [
                    matrix[0], matrix[1], matrix[2], spec, px, py, products, scale, delta, out,
                ],
                long,
                index,
            })
        };
        Some([
            axis(false, csc, col, dx, &cs, wc.len(), cidx)?,
            axis(true, csr, row, dy, &rs, wr.len(), ridx)?,
        ])
    } else {
        None
    };
    let chunk = if summaries.is_some() {
        64
    } else {
        chunk(a.nnz(), b, tight)
    };
    let mut last_check = 0;
    let mut last_estimate = f64::INFINITY;
    while steps < limit && !stopped(end) {
        let count = chunk.min(limit - steps);
        let mut jobs = Vec::with_capacity(2 * count);
        let mode: u32 = if !paired {
            0
        } else if exact_f32 {
            2
        } else {
            1
        };
        let wide_kernel = match mode {
            1 => c"wide_pair",
            2 => c"wide_mixed",
            _ => c"wide",
        };
        let primal_kernel = match mode {
            1 => c"primal_pair",
            2 => c"primal_mixed",
            _ => c"primal",
        };
        let dual_kernel = match mode {
            1 => c"dual_pair",
            2 => c"dual_mixed",
            _ => c"dual",
        };
        for k in 0..count {
            let mix = split(1. / (epoch.age + k + 2) as f64);
            let mut q = [
                b as u32,
                mix[0].to_bits(),
                ((epoch.weight / control.multiplier) as f32).to_bits(),
                mix[1].to_bits(),
            ];
            if !wc.is_empty() {
                jobs.push(Launch::new(
                    wide_kernel,
                    128 * b * wc.len(),
                    &[csc[0], csc[1], csc[2], cidx, sy, products],
                    &q,
                ));
            }
            jobs.push(Launch::new(primal_kernel, n * b, &ps, &q));
            q[2] = ((epoch.weight * control.multiplier) as f32).to_bits();
            if !wr.is_empty() {
                jobs.push(Launch::new(
                    wide_kernel,
                    128 * b * wr.len(),
                    &[csr[0], csr[1], csr[2], ridx, reflect, products],
                    &q,
                ));
            }
            jobs.push(Launch::new(dual_kernel, m * b, &ds, &q));
        }
        if let Some(out) = interactions {
            jobs.push(Launch::new(
                c"step_interaction",
                m,
                &[csr[0], csr[1], csr[2], dx, dy, out],
                &[if mode == 1 { 2 } else { 1 }],
            ));
        }
        if let Some(axes) = &summaries {
            for axis in axes {
                axis.enqueue(&mut jobs, mode);
            }
        }
        if d.run(&jobs).is_none() {
            if single {
                break;
            }
            return None;
        }
        epoch.age += count;
        steps += count;
        if paired {
            compensated_iterations += count;
        }
        if !single && steps < limit && !stopped(end) {
            continue;
        }
        if single {
            if let Some(out) = interactions {
                let energy = |slot, sums: &[f64]| {
                    d.read(slot)
                        .iter()
                        .zip(sums)
                        .map(|(&v, s)| (v as f64).powi(2) * s.max(1e-4))
                        .sum::<f64>()
                };
                let metric = epoch.weight * energy(dx, &cols) + energy(dy, &rows) / epoch.weight;
                let interaction = d.read(out).iter().map(|&v| v as f64).sum::<f64>();
                if !control.accept(metric, interaction) {
                    d.copy(ax, sx);
                    d.copy(ay, sy);
                    epoch.reset();
                    continue;
                }
            }
            // Compute a fixed point residual and rebalance only at restarts.
            let (a, b, predicted) = summaries.as_ref().map_or_else(
                || (norm(d.read(dx)), norm(d.read(dy)), f64::INFINITY),
                |axes| estimate(axes, &d, units[0]),
            );
            let e = (epoch.weight * a).hypot(b);
            if !e.is_finite() {
                break;
            }
            // A full CPU check remains mandatory on return and at a
            // possible convergence event. A periodic sample also handles
            // FP32 cancellation or an optimistic estimate of the gap.
            if summaries.is_none()
                || best.is_none()
                || steps >= limit
                || stopped(end)
                || steps - last_check >= 32 * chunk
                || predicted <= tol * 1.25
                || predicted < last_estimate * 0.5
            {
                let xp = unscale(d.read(px), &cs, 1., paired);
                let yp = unscale(d.read(py), &rs, units[0], paired);
                let error = PdlpSolver::point_error(p, &xp, &yp);
                last_check = steps;
                last_estimate = predicted;
                if error.is_finite() && best.as_ref().is_none_or(|z: &Point| error < z.residual) {
                    best = Some(Point {
                        x: xp,
                        y: yp,
                        iterations: steps,
                        compensated_iterations,
                        residual: error,
                    });
                }
                if error <= tol {
                    break;
                }
            }
            if epoch.should_restart(e, steps, tight) {
                let (move_x, move_y) = (
                    movement(&d, px, ax, n, paired),
                    movement(&d, py, ay, m, paired),
                );
                control.restart();
                epoch.restart(move_x, move_y);
                let words = if paired { 2 } else { 1 };
                let nx = n * tasks.len() * words;
                let ny = m * tasks.len() * words;
                let copy_jobs = [
                    Launch::new(c"restart_copy", nx, &[px, sx, ax], &[nx as u32]),
                    Launch::new(c"restart_copy", ny, &[py, sy, ay], &[ny as u32]),
                ];
                if d.run(&copy_jobs).is_none() {
                    for (src, dst) in [(px, sx), (px, ax), (py, sy), (py, ay)] {
                        d.copy(src, dst);
                    }
                }
                if can_promote
                    && !paired
                    && let Some(point) = &best
                {
                    stalled = if point.residual < reference * 0.9 {
                        0
                    } else {
                        stalled + 1
                    };
                    reference = point.residual;
                }
            }
            if can_promote
                && !paired
                && steps < limit
                && let Some(point) = &best
                && (point.residual <= 2e-4 || stalled >= 2)
            {
                let x = Axis {
                    scale: &cs,
                    sums: &cols,
                    values: csc[2],
                    spec: col,
                    current: sx,
                    anchor: ax,
                };
                let y = Axis {
                    scale: &rs,
                    sums: &rows,
                    values: csr[2],
                    spec: row,
                    current: sy,
                    anchor: ay,
                };
                if promote(&mut d, p, x, y, units[0], point, exact_f32, end).is_none() {
                    break;
                }
                paired = true;
                control = crate::reflected::StepControl::new();
                epoch.reset();
            }
        }
    }
    if single {
        return best.map(|mut r| {
            r.iterations = steps;
            r.compensated_iterations = compensated_iterations;
            vec![r]
        });
    }
    if steps == 0 {
        return None;
    }
    let mut out = vec![];
    for l in 0..b {
        let x: Vec<_> = (0..n)
            .map(|j| d.read(px)[j * b + l] as f64 * cs[j])
            .collect();
        let y: Vec<_> = (0..m)
            .map(|i| d.read(py)[i * b + l] as f64 * rs[i] / units[l])
            .collect();
        if x.iter().chain(&y).any(|t| !t.is_finite()) {
            return None;
        }
        out.push(Point {
            x,
            y,
            iterations: steps,
            compensated_iterations,
            residual: f64::INFINITY,
        });
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use xepa_core::ObjSense;
    #[test]
    fn kkt_summary_unscales_both_axes_across_partial_groups() {
        if !available() {
            assert!(std::env::var_os("XEPA_TEST_METAL").is_none());
            return;
        }
        // 129 copies of min 2x with x >= 0 and 3x >= 6, evaluated at
        // x=1, y=0.5. Scale A by 2 on rows and 4 on columns, costs by
        // 1/8. The last group has just one live element.
        let n = 129;
        for paired in [false, true] {
            let mut d = Session::new().unwrap();
            let ptr = d.indices(&(0..=n).collect::<Vec<_>>()).unwrap();
            let idx = d.indices(&(0..n).collect::<Vec<_>>()).unwrap();
            let put = |d: &mut Session, values: &[f32]| {
                let data = if paired {
                    values.iter().flat_map(|&v| [v, 0.]).collect()
                } else {
                    values.to_vec()
                };
                d.f(&data.repeat(n)).unwrap()
            };
            let val = put(&mut d, &[24.]);
            let x = put(&mut d, &[0.25]);
            let y = put(&mut d, &[0.03125]);
            let delta = d.f(&vec![0.25; n]).unwrap();
            let mut axis = |row: bool| {
                let spec = put(
                    &mut d,
                    if row {
                        &[12., f32::INFINITY, 0., 0.]
                    } else {
                        &[0., f32::INFINITY, 1., 0.]
                    },
                );
                let scale = d.f(&vec![if row { 2. } else { 4. }; n]).unwrap();
                let out = d.alloc(n.div_ceil(128) * 6).unwrap();
                AxisSummary {
                    len: n,
                    row,
                    slots: [ptr, idx, val, spec, x, y, val, scale, delta, out],
                    long: 0,
                    index: idx,
                }
            };
            let axes = [axis(false), axis(true)];
            let mut jobs = vec![];
            for axis in &axes {
                axis.enqueue(&mut jobs, paired as u32);
            }
            d.run(&jobs).unwrap();
            let (dx, dy, error) = estimate(&axes, &d, 0.125);
            assert_eq!(dx, 0.25 * (n as f64).sqrt());
            assert_eq!(dy, dx);
            assert_eq!(error, 3.);
            assert_eq!(axes[0].read(&d)[0], n as f64 * 0.25);
            assert_eq!(axes[1].read(&d)[1], n as f64 * 0.375);
        }
    }
    fn model() -> LpProblem {
        LpProblem::from_owned_mps(xepa_core::mps::parse_mps_str("NAME m\nROWS\n N obj\n G a\n L b\nCOLUMNS\n x obj 1 a 1\n x b 1\n y obj 2 a 1\n y b -1\nRHS\n r a 3 b 4\nRANGES\n s a 3\nBOUNDS\n LO b x -1\n UP b x 5\n UP b y 5\nENDATA\n").unwrap())
    }
    fn until() -> Instant {
        Instant::now() + std::time::Duration::from_secs(4)
    }
    #[test]
    fn strict_target_restores_input_bits_in_both_senses() {
        if !available() {
            return;
        }
        let mut p = model();
        let delta = 3e-8;
        p.row_lower[0] += delta;
        p.row_upper[0] += delta;
        p.col_upper[1] += 2. * delta;
        p.cost[0] += delta;
        p.a_matrix.values[0] += delta;
        for (sense, obj) in [
            (ObjSense::Minimize, 3. + delta),
            (ObjSense::Maximize, 11. + 3. * delta),
        ] {
            p.sense = sense;
            let v = batch(&p, &[Task::Original], None, 4096, until(), 1e-10)
                .unwrap()
                .remove(0);
            assert!(v.compensated_iterations > 0);
            assert!(v.residual < 1e-10, "{v:?}");
            assert!(
                (v.x[0] * (1. + delta) + 2. * v.x[1] - obj).abs() < 1e-9,
                "{v:?}"
            );
        }
    }

    #[test]
    fn cooperative_pair_dot_tracks_cancellation_and_product_error() {
        if !available() {
            return;
        }
        let mut d = Session::new().unwrap();
        let n = 640;
        let p = d.indices(&[0, n]).unwrap();
        let i = d.indices(&(0..n).collect::<Vec<_>>()).unwrap();
        let v = d.alloc(2 * n).unwrap();
        let x = d.alloc(2 * n).unwrap();
        let list = d.indices(&[0]).unwrap();
        let out = d.alloc(2).unwrap();
        d.pairs(v).fill(split(0.));
        d.pairs(x).fill(split(1.));
        // Keep the product residual (-2^-26) below half an ulp of 1.
        d.pairs(v)[2] = split(1. + 2f64.powi(-13));
        d.pairs(x)[2] = split(1. - 2f64.powi(-13));
        d.pairs(v)[3] = split(-1. + 3e-9);
        let expected = 0.03125 - 2f64.powi(-26) + 3e-9;
        for scale in [1., 1e6] {
            // The reduction adds the small terms to opposite large terms
            // before cancellation, so the precision budget scales with them.
            d.pairs(v)[0] = split(scale);
            d.pairs(v)[128] = split(0.03125);
            d.pairs(v)[1] = split(-scale);
            d.run(&[Launch::new(
                c"wide_pair",
                128,
                &[p, i, v, list, x, out],
                &[1],
            )])
            .unwrap();
            let actual = unscale(d.read(out), &[1.], 1., true)[0];
            let bound = 2f64.powi(-48) * scale * 4.;
            assert!((actual - expected).abs() < bound, "{actual} vs {expected}");
        }
    }
    #[test]
    fn two_sided_and_max() {
        if !available() {
            return;
        }
        let mut p = model();
        for (sense, expected) in [(ObjSense::Minimize, 3.), (ObjSense::Maximize, 11.)] {
            p.sense = sense;
            let v = batch(&p, &[Task::Original], None, 2048, until(), 1e-5)
                .unwrap()
                .remove(0);
            assert!(v.residual < 2e-4, "{v:?}");
            assert!((v.x[0] + 2. * v.x[1] - expected).abs() < 2e-4, "{v:?}");
        }
    }
    #[test]
    fn batch_agrees_with_first_cpu_projection() {
        if !available() {
            return;
        }
        let p = model();
        let tasks = [
            Task::Extreme { col: 0, sign: -1 },
            Task::Extreme { col: 1, sign: 1 },
            Task::Branch {
                col: 0,
                lower: 2.,
                upper: 3.,
            },
        ];
        let points = batch(&p, &tasks, Some(&[1., 1.]), 1, until(), 0.).unwrap();
        // Unit matrix coefficients imply diagonal steps of 0.94/2.
        for (r, [x, y]) in points.iter().zip([[1.47, 1.], [1., 0.53], [2., 0.53]]) {
            assert!(
                (r.x[0] - x).abs() < 1e-5 && (r.x[1] - y).abs() < 1e-5,
                "{r:?}"
            );
        }
        let points = batch(&p, &tasks, None, 512, until(), 0.).unwrap();
        assert!((points[0].x[0] - 5.).abs() < 0.03);
        assert!(points[1].x[1].abs() < 0.03);
        assert!((points[2].x[0] - 3.).abs() < 0.03);
        assert!(batch(&p, &tasks, None, 512, Instant::now(), 0.).is_none());
    }

    #[test]
    fn cooperative_rows_and_columns_match_two_cpu_steps() {
        if !available() {
            return;
        }
        use std::fmt::Write;
        let mut mps = String::from("NAME wide\nROWS\n N obj\n");
        for i in 0..600 {
            writeln!(mps, " G a{i}").unwrap();
        }
        mps.push_str("COLUMNS\n x0 obj 1\n");
        for i in 0..600 {
            writeln!(mps, " x0 a{i} 1").unwrap();
        }
        for j in 1..600 {
            writeln!(mps, " x{j} obj 1 a0 1").unwrap();
        }
        mps.push_str("RHS\n");
        for i in 0..600 {
            writeln!(mps, " r a{i} 1").unwrap();
        }
        mps.push_str("ENDATA\n");
        let mut p = LpProblem::from_owned_mps(xepa_core::mps::parse_mps_str(&mps).unwrap());
        let tasks = [
            Task::Branch {
                col: 1,
                lower: 0.,
                upper: 1.,
            },
            Task::Branch {
                col: 0,
                lower: 0.,
                upper: 0.5,
            },
        ];
        let results = batch(&p, &tasks, None, 2, until(), 0.).unwrap();
        // Projection at the first step is zero. Halpern weight 1/2
        // makes the first dual iterate identical to its projection.
        let step = 0.94 / 600.;
        let x = step * (0.94 * 599. + step - 1.);
        for (r, expected) in results.iter().zip([x, 0.5]) {
            assert!((r.x[0] - expected).abs() < 1e-5, "{}", r.x[0]);
            assert!((r.y[0] - (step + step * (1. - 2. * expected)).max(0.)).abs() < 1e-6);
        }
        p.row_lower.fill(1. + 3e-8);
        let point = batch(&p, &[Task::Original], None, 8192, until(), 1e-9)
            .unwrap()
            .remove(0);
        assert!(point.compensated_iterations > 0);
        assert!(point.residual <= 1e-9, "{}", point.residual);
        assert!((point.x[0] - 1. - 3e-8).abs() < 1e-9);
        p.a_matrix.row_indices[0] = 600;
        assert!(batch(&p, &tasks, None, 2, until(), 0.).is_none());
    }

    #[test]
    fn mixed_exact_f32_and_non_exact_f64_both_converge_to_high_accuracy() {
        if !available() {
            return;
        }
        // 1. Exact f32 matrix entries -> exercises exact-fp32 + float2 accumulator (`mixed` mode).
        let p_exact = model();
        let sc_exact = Scaling::new(&p_exact, 4096, true, until(), |v| v as f32).unwrap();
        assert!(sc_exact.exact_f32);
        let pt_exact = batch(&p_exact, &[Task::Original], None, 8192, until(), 1e-8)
            .unwrap()
            .remove(0);
        assert!(pt_exact.compensated_iterations > 0);
        assert!(
            pt_exact.residual <= 1e-8,
            "exact residual={}",
            pt_exact.residual
        );

        // 2. Non-f32-exact matrix entry (1/3) -> exercises full float2 fallback (`paired` mode).
        let mut p_inexact = model();
        p_inexact.a_matrix.values[0] = 1.0 / 3.0;
        let sc_inexact = Scaling::new(&p_inexact, 4096, true, until(), |v| v as f32).unwrap();
        assert!(!sc_inexact.exact_f32);
        let pt_inexact = batch(&p_inexact, &[Task::Original], None, 8192, until(), 1e-8)
            .unwrap()
            .remove(0);
        assert!(pt_inexact.compensated_iterations > 0);
        assert!(
            pt_inexact.residual <= 1e-8,
            "inexact residual={}",
            pt_inexact.residual
        );
    }
}
