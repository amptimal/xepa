//! Versioned synchronous C interface. No allocator crosses the ABI boundary.
use super::*;
use std::ffi::c_void;
mod callback;
mod mip;

type Tick = unsafe extern "C" fn(*mut c_void, f64, f64, f64) -> i32;

#[repr(C)]
pub struct Request {
    pub cols: usize,
    pub rows: usize,
    pub nnz: usize,
    pub ptr: *const i32,
    pub index: *const i32,
    pub value: *const f64,
    pub cost: *const f64,
    pub lower: *const f64,
    pub upper: *const f64,
    pub row_lower: *const f64,
    pub row_upper: *const f64,
    pub domain: *const u8,
    pub start: *const f64,
    pub offset: f64,
    pub seconds: f64,
    pub tolerance: f64,
    pub gap: f64,
    pub threads: usize,
    pub maximize: i32,
    pub barrier: i32,
    pub tick: Option<Tick>,
    pub context: *mut c_void,
}

#[repr(C)]
pub struct Response {
    pub x: *mut f64,
    pub prices: *mut f64,
    pub reduced: *mut f64,
    pub objective: f64,
    pub bound: f64,
    pub iterations: usize,
    pub nodes: usize,
}

// SAFETY: the public entry point requires each nonempty input array to be readable.
unsafe fn input<'a, T>(data: *const T, len: usize) -> Result<&'a [T], String> {
    if len == 0 {
        return Ok(&[]);
    }
    if data.is_null() || !data.is_aligned() || len > isize::MAX as usize / size_of::<T>() {
        return Err("bad input array".into());
    }
    Ok(unsafe { std::slice::from_raw_parts(data, len) })
}

fn validate_output(out: &Response, n: usize, m: usize) -> Result<(), String> {
    if (n > 0
        && (out.x.is_null()
            || !out.x.is_aligned()
            || out.reduced.is_null()
            || !out.reduced.is_aligned()))
        || (m > 0 && (out.prices.is_null() || !out.prices.is_aligned()))
    {
        return Err("invalid output buffers".into());
    }
    Ok(())
}

unsafe fn matrix(
    n: usize,
    m: usize,
    k: usize,
    ptr: *const i32,
    index: *const i32,
    value: *const f64,
) -> Result<CscMatrix, String> {
    if n.max(m).max(k) > i32::MAX as usize {
        return Err("invalid matrix dimensions".into());
    }
    let ptr = unsafe { input(ptr, n + 1)? };
    let index = unsafe { input(index, k)? };
    if ptr[0] != 0
        || ptr[n] as usize != k
        || !ptr.is_sorted()
        || index.iter().any(|&i| i as usize >= m)
    {
        return Err("invalid CSC layout".into());
    }
    Ok(CscMatrix::from_raw(
        ptr.iter().map(|&i| i as usize).collect(),
        index.iter().map(|&i| i as usize).collect(),
        unsafe { input(value, k)? }.to_vec(),
        m,
        n,
    ))
}

unsafe fn load(r: &Request) -> Result<XepaModel, String> {
    let (n, m) = (r.cols, r.rows);
    let a_matrix = unsafe { matrix(n, m, r.nnz, r.ptr, r.index, r.value)? };
    let domain = if r.domain.is_null() {
        vec![Integrality::Continuous; n]
    } else {
        unsafe { input(r.domain, n)? }
            .iter()
            .map(|&v| match v {
                0 => Ok(Integrality::Continuous),
                1 => Ok(Integrality::Integer),
                2 => Ok(Integrality::Binary),
                _ => Err("invalid variable domain"),
            })
            .collect::<Result<Vec<_>, _>>()?
    };
    let model = XepaModel {
        name: String::new(),
        num_cols: n,
        num_rows: m,
        a_matrix,
        col_lower: unsafe { input(r.lower, n)? }.to_vec(),
        col_upper: unsafe { input(r.upper, n)? }.to_vec(),
        row_lower: unsafe { input(r.row_lower, m)? }.to_vec(),
        row_upper: unsafe { input(r.row_upper, m)? }.to_vec(),
        cost: unsafe { input(r.cost, n)? }.to_vec(),
        integrality: domain,
        col_names: vec![],
        row_names: vec![],
        offset: r.offset,
        sense: if r.maximize == 0 {
            ObjSense::Minimize
        } else {
            ObjSense::Maximize
        },
    };
    Ok(model)
}

fn options(r: &Request) -> XepaOptions {
    XepaOptions {
        seconds: r.seconds,
        tolerance: r.tolerance,
        gap: r.gap,
        threads: r.threads,
        barrier: r.barrier != 0,
        require_basis: r.barrier != 2,
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Mode {
    Default,
    Commitment,
    MixedQuadratic,
    SparseQuadratic {
        mixed: bool,
        nnz: usize,
        ptr: *const i32,
        index: *const i32,
    },
}

unsafe fn run(
    r: &Request,
    q: *const f64,
    out: &mut Response,
    mode: Mode,
) -> Result<Status, String> {
    let (n, m) = (r.cols, r.rows);
    validate_output(out, n, m)?;
    let model = unsafe { load(r)? };
    let options = options(r);
    let seed = if r.start.is_null() {
        None
    } else {
        Some(unsafe { input(r.start, n)? })
    };
    let mut tick = |t, x, y| {
        r.tick
            .is_some_and(|f| unsafe { f(r.context, t, x, y) != 0 })
    };
    let solution = if let Mode::SparseQuadratic {
        mixed,
        nnz,
        ptr,
        index,
    } = mode
    {
        if seed.is_some() || r.tick.is_some() {
            return Err("quadratic starts and callbacks are unsupported".into());
        }
        let upper = unsafe { matrix(n, n, nnz, ptr, index, q)? };
        let hessian = SparseHessian::from_upper(&upper)?;
        if mixed {
            quadratic::solve_mixed_sparse(model, &hessian, options)?
        } else {
            quadratic::solve_sparse(model, &hessian, options)?
        }
    } else if mode == Mode::MixedQuadratic {
        if q.is_null() || seed.is_some() || r.tick.is_some() {
            return Err("mixed quadratic solve requires a diagonal and does not support starts or callbacks".into());
        }
        quadratic::solve_mixed_diagonal(model, unsafe { input(q, n)? }, options)?
    } else if !q.is_null() {
        quadratic::solve_diagonal(model, unsafe { input(q, n)? }, options)?
    } else {
        solve_linear(
            model,
            options,
            seed,
            None,
            if r.tick.is_some() {
                Some(&mut tick)
            } else {
                None
            },
            mode == Mode::Commitment,
        )?
    };
    unsafe { publish(solution, out, n, m) }
}

unsafe fn publish(
    solution: XepaSolution,
    out: &mut Response,
    n: usize,
    m: usize,
) -> Result<Status, String> {
    out.objective = solution.objective;
    out.bound = solution.bound;
    out.iterations = solution.iterations;
    out.nodes = solution.nodes;
    if matches!(solution.status, Status::Optimal | Status::Feasible) {
        for (dst, src, count) in [
            (out.x, &solution.x, n),
            (out.prices, &solution.row_dual, m),
            (out.reduced, &solution.col_dual, n),
        ] {
            if count == 0 {
                continue;
            }
            if src.len() == count {
                unsafe { dst.copy_from_nonoverlapping(src.as_ptr(), count) }
            } else if src.is_empty() {
                unsafe { std::slice::from_raw_parts_mut(dst, count) }.fill(f64::NAN)
            } else {
                return Err("bad solution length".into());
            }
        }
    }
    Ok(solution.status)
}

/// Solve an LP or MILP. Negative codes indicate invalid input or solver errors.
///
/// # Safety
/// Both structures must be aligned and live for this call. Input arrays must
/// have the sizes in xepa_c.h. Output arrays must be writable, disjoint and
/// non-aliasing. Callbacks are synchronous and must never unwind across C.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn xepa_solve_v1(req: *const Request, res: *mut Response) -> i32 {
    unsafe { xepa_solve_diagonal_v1(req, std::ptr::null(), res) }
}

/// A null diagonal dispatches to the linear API.
///
/// # Safety
/// Same contract as xepa_solve_v1. A non-null diagonal must contain cols doubles.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn xepa_solve_diagonal_v1(
    req: *const Request,
    q: *const f64,
    res: *mut Response,
) -> i32 {
    unsafe { dispatch(req, q, res, Mode::Default) }
}

/// Minimize a continuous convex quadratic with upper triangular CSC data.
///
/// # Safety
/// Same contract as xepa_solve_v1. ptr has cols+1 elements. index and
/// value have nnz elements. No callback or primal start is accepted.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn xepa_solve_sparse_qp_v1(
    req: *const Request,
    nnz: usize,
    ptr: *const i32,
    index: *const i32,
    value: *const f64,
    res: *mut Response,
) -> i32 {
    unsafe {
        dispatch(
            req,
            value,
            res,
            Mode::SparseQuadratic {
                mixed: false,
                nnz,
                ptr,
                index,
            },
        )
    }
}

/// Bounded mixed-integer minimization with a convex sparse Hessian.
///
/// # Safety
/// Same pointer and array requirements as xepa_solve_sparse_qp_v1.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn xepa_solve_sparse_miqp_v1(
    req: *const Request,
    nnz: usize,
    ptr: *const i32,
    index: *const i32,
    value: *const f64,
    res: *mut Response,
) -> i32 {
    unsafe {
        dispatch(
            req,
            value,
            res,
            Mode::SparseQuadratic {
                mixed: true,
                nnz,
                ptr,
                index,
            },
        )
    }
}

/// Minimize a separable convex quadratic over a mixed-integer model.
///
/// # Safety
/// Same pointer contract as xepa_solve_v1. The diagonal must contain
/// cols nonnegative doubles. Starts and callbacks are unsupported.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn xepa_solve_mixed_diagonal_v1(
    req: *const Request,
    q: *const f64,
    res: *mut Response,
) -> i32 {
    unsafe { dispatch(req, q, res, Mode::MixedQuadratic) }
}

/// Opt into the commitment plugin for linear MILPs.
///
/// # Safety
/// Same pointer and synchronous callback contract as xepa_solve_v1.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn xepa_solve_commitment_v1(req: *const Request, res: *mut Response) -> i32 {
    unsafe { dispatch(req, std::ptr::null(), res, Mode::Commitment) }
}

unsafe fn dispatch(req: *const Request, q: *const f64, res: *mut Response, mode: Mode) -> i32 {
    if req.is_null() || res.is_null() || !req.is_aligned() || !res.is_aligned() {
        return -1;
    }
    std::panic::catch_unwind(|| unsafe { run(&*req, q, &mut *res, mode) })
        .map_or(-2, |r| r.map_or(-1, |s| s as i32))
}

/// Opaque, single-owner LP session. No references into caller buffers survive load.
pub struct Handle {
    lp: XepaLpSession,
    options: XepaOptions,
}

fn edit<T>(h: *mut T, f: impl FnOnce(&mut T) -> Result<(), String>) -> i32 {
    if h.is_null() || !h.is_aligned() {
        return -1;
    }
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(unsafe { &mut *h })))
        .map_or(-2, |r| if r.is_ok() { 0 } else { -1 })
}

/// # Safety
/// Same input requirements as xepa_solve_v1. Free the returned handle exactly
/// once with xepa_lp_destroy_v1. Concurrent access to a handle is forbidden.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn xepa_lp_create_v1(req: *const Request) -> *mut Handle {
    if req.is_null() || !req.is_aligned() {
        return std::ptr::null_mut();
    }
    std::panic::catch_unwind(|| {
        let r = unsafe { &*req };
        let options = options(r);
        options.validate().ok()?;
        let model = unsafe { load(r) }.ok()?;
        let mut lp = XepaLpSession::new(model).ok()?;
        if !r.start.is_null() {
            let x = unsafe { input(r.start, r.cols) }.ok()?;
            if x.iter().any(|v| !v.is_finite()) {
                return None;
            }
            lp.0.seed_point(x, &vec![0.; r.rows]);
        }
        Some(Box::into_raw(Box::new(Handle { lp, options })))
    })
    .ok()
    .flatten()
    .unwrap_or(std::ptr::null_mut())
}

/// Reload a complete continuous model and its solve options. A compatible
/// coefficient prefix lets the session retain its basis. The return code is
/// zero for an incremental update, one for a rebuild and negative on error.
///
/// # Safety
/// Same array contract as xepa_lp_create_v1. The live session must be
/// exclusively owned. Requests with starts or callbacks are not supported.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn xepa_lp_reload_v1(h: *mut Handle, req: *const Request) -> i32 {
    if req.is_null() || !req.is_aligned() {
        return -1;
    }
    let mut rebuilt = false;
    let rc = edit(h, |handle| {
        let r = unsafe { &*req };
        if r.tick.is_some() || !r.start.is_null() {
            return Err("incompatible LP reload options".into());
        }
        let o = options(r);
        o.validate()?;
        rebuilt = !handle.lp.reload(unsafe { load(r)? })?;
        handle.options = o;
        Ok(())
    });
    if rc == 0 { i32::from(rebuilt) } else { rc }
}

/// # Safety
/// h must be live and exclusive. The two output arrays must have the
/// declared lengths, be writable, and not overlap each other or h.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn xepa_lp_get_basis_v1(
    h: *mut Handle,
    n: usize,
    cols: *mut u8,
    m: usize,
    rows: *mut u8,
) -> i32 {
    edit(h, |v| {
        if (m, n) != v.lp.shape() || (n != 0 && cols.is_null()) || (m != 0 && rows.is_null()) {
            return Err("invalid basis output".into());
        }
        let (c, r) = v.lp.basis_codes().ok_or("no LP basis")?;
        // All checks precede either write.
        unsafe {
            if n != 0 {
                std::ptr::copy_nonoverlapping(c.as_ptr(), cols, n);
            }
            if m != 0 {
                std::ptr::copy_nonoverlapping(r.as_ptr(), rows, m);
            }
        }
        Ok(())
    })
}

/// # Safety
/// h must be live and exclusive. Each input array must be readable for
/// the declared length, and must not alias the handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn xepa_lp_set_basis_v1(
    h: *mut Handle,
    n: usize,
    cols: *const u8,
    m: usize,
    rows: *const u8,
) -> i32 {
    edit(h, |v| {
        if (m, n) != v.lp.shape() {
            return Err("invalid basis dimensions".into());
        }
        unsafe { v.lp.set_basis_codes(input(cols, n)?, input(rows, m)?) }
    })
}

/// # Safety
/// h must be a live, exclusive handle returned by xepa_lp_create_v1.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn xepa_lp_change_bounds_v1(
    h: *mut Handle,
    j: usize,
    lo: f64,
    hi: f64,
) -> i32 {
    edit(h, |v| v.lp.change_bounds(j, lo, hi))
}

/// # Safety
/// The handle must be live and exclusively held.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn xepa_lp_change_row_bounds_v1(
    h: *mut Handle,
    i: usize,
    lo: f64,
    hi: f64,
) -> i32 {
    edit(h, |v| v.lp.change_row_bounds(i, lo, hi))
}

/// # Safety
/// The handle must be live and exclusive. For a nonempty batch, rows
/// must point to count readable current row IDs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn xepa_lp_remove_rows_v1(
    h: *mut Handle,
    count: usize,
    rows: *const usize,
) -> i32 {
    edit(h, |v| unsafe { v.lp.remove_rows(input(rows, count)?) })
}

/// # Safety
/// h must be a live, exclusive handle returned by xepa_lp_create_v1.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn xepa_lp_change_cost_v1(h: *mut Handle, j: usize, c: f64) -> i32 {
    edit(h, |v| v.lp.change_cost(j, c))
}

/// # Safety
/// h must be live and exclusive. ptr is cols+1 entries, index and value
/// contain nnz entries and lo and hi contain rows entries.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn xepa_lp_add_rows_v1(
    h: *mut Handle,
    rows: usize,
    nnz: usize,
    ptr: *const i32,
    index: *const i32,
    value: *const f64,
    lo: *const f64,
    hi: *const f64,
) -> i32 {
    edit(h, |v| unsafe {
        let a = matrix(v.lp.shape().1, rows, nnz, ptr, index, value)?;
        v.lp.add_rows(&a, input(lo, rows)?, input(hi, rows)?)
    })
}

/// # Safety
/// h must be live and exclusive. Output arrays must have the current
/// dimensions, including all successfully appended rows.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn xepa_lp_solve_v1(h: *mut Handle, res: *mut Response) -> i32 {
    if res.is_null() || !res.is_aligned() {
        return -1;
    }
    let mut status = -1;
    let rc = edit(h, |v| {
        let out = unsafe { &mut *res };
        let (n, m) = (v.lp.shape().1, v.lp.shape().0);
        validate_output(out, n, m)?;
        let result = v.lp.solve(v.options)?;
        status = unsafe { publish(result, out, n, m)? } as i32;
        Ok(())
    });
    if rc == 0 { status } else { rc }
}

/// # Safety
/// h must be null or a live exclusive handle, and cannot be reused afterwards.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn xepa_lp_destroy_v1(h: *mut Handle) {
    if !h.is_null() {
        drop(unsafe { Box::from_raw(h) });
    }
}
