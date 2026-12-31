//! Cone membership constraints on arbitrary original model columns.
use super::*;
use xepa_core::standard_form::to_standard_form;
use xepa_ipm::{BoxedIpmSolver, IPMSettings, IPMStatus};

#[derive(Clone, Copy)]
enum Column {
    Original(usize),
    Link(usize),
}
use Column::{Link, Original};

/// Minimize a continuous linear objective with additional constraints
/// x[block[0]] >= norm(x[block[1..]]). Each block has at least two entries.
/// Columns may appear in multiple blocks. Returned column prices are c-A'y,
/// including both the cone contributions and ordinary box prices.
pub fn solve_conic(
    mut p: XepaModel,
    blocks: &[Vec<usize>],
    o: XepaOptions,
) -> Result<XepaSolution, String> {
    let start = Instant::now();
    o.validate()?;
    p.validate()?;
    if p.is_mip()
        || p.sense != ObjSense::Minimize
        || blocks.is_empty()
        || blocks
            .iter()
            .any(|v| v.len() < 2 || v.iter().any(|&j| j >= p.num_cols))
    {
        return Err("expected continuous minimization with valid Lorentz cone columns".into());
    }
    if o.seconds == 0. || xepa_core::execution::cancelled() {
        return Ok(XepaSolution::empty(Status::Limit));
    }
    let sizes: Vec<_> = blocks.iter().map(Vec::len).collect();
    let mut sf = to_standard_form(&p).into_matrix::<xepa_ipm::CscMatrix>();
    // A free column can live directly in its first cone, even if it
    // has an explicit upper row. Likewise the cone head already implies
    // a lower bound of zero. Split only genuinely shared coordinates.
    let mut moved = vec![false; sf.a.num_cols];
    let mut extra = vec![Vec::new(); sf.a.num_cols];
    let mut trailing = Vec::new();
    for block in blocks {
        for (k, &j) in block.iter().enumerate() {
            if !moved[j] && (sf.free_split[j].is_some() || (k == 0 && p.col_lower[j] == 0.)) {
                moved[j] = true;
                if let Some((_, minus)) = sf.free_split[j] {
                    moved[minus] = true;
                }
                trailing.push(Original(j));
            } else {
                let row = sf.b.len();
                extra[j].push((row, 1.));
                if !moved[j]
                    && let Some((_, minus)) = sf.free_split[j]
                {
                    extra[minus].push((row, -1.));
                }
                sf.b.push(-sf.var_shift[j]);
                trailing.push(Link(row));
            }
        }
    }
    let mut columns: Vec<_> = (0..sf.a.num_cols)
        .filter(|&j| !moved[j])
        .map(Original)
        .collect();
    let first = columns.len();
    columns.extend(trailing);
    let mut ptr = Vec::with_capacity(columns.len() + 1);
    let mut rows = Vec::with_capacity(sf.a.values.len() + 2 * (sf.b.len() - sf.a.num_rows));
    let mut values = Vec::with_capacity(rows.capacity());
    let mut c = Vec::with_capacity(columns.len());
    ptr.push(0);
    let mut column = Vec::new();
    for &source in &columns {
        match source {
            Original(j) => {
                column.clear();
                column.extend(
                    (sf.a.col_ptrs[j]..sf.a.col_ptrs[j + 1])
                        .map(|k| (sf.a.row_indices[k], sf.a.values[k])),
                );
                if !column.is_sorted_by_key(|v| v.0) {
                    column.sort_unstable_by_key(|v| v.0);
                }
                column.append(&mut extra[j]);
                for &(i, v) in &column {
                    rows.push(i);
                    values.push(v);
                }
                c.push(sf.c[j]);
            }
            Link(row) => {
                rows.push(row);
                values.push(-1.);
                c.push(0.);
            }
        }
        ptr.push(rows.len());
    }
    sf.a = xepa_ipm::CscMatrix {
        num_rows: sf.b.len(),
        num_cols: columns.len(),
        col_ptrs: ptr,
        row_indices: rows,
        values,
    };
    let r = xepa_core::execution::run(o.threads, || {
        let solve = |step_fraction| {
            let settings = IPMSettings {
                time_limit_secs: (o.seconds - start.elapsed().as_secs_f64()).max(0.),
                // Close to the cone boundary one eigenvalue of the NT
                // scale can be lost to cancellation. Leave more room for
                // centering than the default orthant fraction permits.
                step_fraction,
                tolerance: o.tolerance * 0.1,
                ..Default::default()
            };
            BoxedIpmSolver::new(settings).solve_conic(
                &sf.a,
                &sf.b,
                &c,
                &sizes,
                xepa_core::execution::token().as_deref(),
            )
        };
        let first = solve(0.90)?;
        if first.status != IPMStatus::NumericalError
            || xepa_core::execution::cancelled()
            || start.elapsed().as_secs_f64() >= o.seconds
        {
            return Ok::<_, String>(first);
        }
        // Retry an ill-conditioned trajectory once with a different
        // centering path, sharing the time budget and accuracy requirement.
        let mut second = solve(0.95)?;
        second.iterations += first.iterations;
        Ok(second)
    })
    .map_err(|error| error.to_string())??;
    if r.status != IPMStatus::Optimal {
        // A certificate for the lifted floating-point system does not
        // automatically prove infeasibility before variable translation.
        let mut result = XepaSolution::empty(
            if matches!(
                r.status,
                IPMStatus::TimeLimit | IPMStatus::Cancelled | IPMStatus::MaxIterations
            ) {
                Status::Limit
            } else {
                Status::Unresolved
            },
        );
        result.iterations = r.iterations;
        return Ok(result);
    }
    let mut primal = vec![0.; sf.c.len()];
    for (&source, &v) in columns.iter().zip(&r.x) {
        if let Original(j) = source {
            primal[j] = v;
        }
    }
    let x = sf.recover_original_solution(&primal);
    let mut row_dual = vec![0.; p.num_rows];
    let mut row = 0;
    for (i, y) in row_dual.iter_mut().enumerate() {
        let (lo, hi) = (p.row_lower[i], p.row_upper[i]);
        if hi.is_finite() {
            *y = r.y[row];
            row += 1;
        }
        if lo.is_finite() && (hi - lo).abs() >= 1e-15 {
            *y -= r.y[row];
            row += 1;
        }
    }
    let mut col_dual = vec![0.; p.num_cols];
    p.a_matrix.matvec_transpose(&row_dual, &mut col_dual);
    let mut objective = p.offset;
    for (j, v) in col_dual.iter_mut().enumerate() {
        *v = p.cost[j] - *v;
        objective = p.cost[j].mul_add(x[j], objective);
    }
    // The dual cone vector defines a globally valid linear support.
    // Recheck that LP after eliminating every artificial coordinate.
    let mut k = first;
    for block in blocks {
        let size = block.len();
        let s = &r.s[k..k + size];
        let tail = block[1..].iter().fold(0_f64, |a, &j| a.hypot(x[j]));
        let dual_norm = s[1..].iter().fold(0_f64, |a, &v| a.hypot(v));
        if tail > x[block[0]] + o.tolerance || dual_norm > s[0] + o.tolerance {
            return Ok(XepaSolution::empty(Status::Unresolved));
        }
        for (&j, &v) in block.iter().zip(s) {
            p.cost[j] -= v;
        }
        k += size;
    }
    let bound = sf.recover_original_objective(r.dual_objective, p.offset);
    let gap = o.tolerance * (1. + objective.abs());
    if !bound.is_finite()
        || !objective.is_finite()
        || (objective - bound).abs() > gap
        || !check_solution(&p, &x, &row_dual)
            .is_some_and(|m| m.acceptable(o.tolerance) && (m.objective - objective).abs() <= gap)
    {
        return Ok(XepaSolution::empty(Status::Unresolved));
    }
    Ok(XepaSolution {
        status: Status::Optimal,
        x,
        row_dual,
        col_dual,
        basis: None,
        objective,
        bound,
        iterations: r.iterations,
        nodes: 0,
    })
}
