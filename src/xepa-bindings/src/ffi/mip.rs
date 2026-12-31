//! Owned linear MIP sessions. All inputs are copied before returning to C.
use super::*;

pub struct MipHandle {
    session: XepaMipSession,
    options: XepaOptions,
}

/// # Safety
/// Follow xepa_solve_v1 input requirements. The returned handle has one
/// exclusive owner, who must call xepa_mip_destroy_v1 exactly once.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn xepa_mip_create_v1(request: *const Request) -> *mut MipHandle {
    if request.is_null() || !request.is_aligned() {
        return std::ptr::null_mut();
    }
    std::panic::catch_unwind(|| unsafe {
        let r = &*request;
        if r.tick.is_some() || r.barrier != 0 {
            return None;
        }
        let options = options(r);
        options.validate().ok()?;
        let mut session = XepaMipSession::new(load(r).ok()?).ok()?;
        if !r.start.is_null() {
            session
                .set_start(input(r.start, r.cols).ok()?.to_vec())
                .ok()?;
        }
        Some(Box::into_raw(Box::new(MipHandle { session, options })))
    })
    .ok()
    .flatten()
    .unwrap_or(std::ptr::null_mut())
}

/// # Safety
/// The handle must be live and exclusively held.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn xepa_mip_change_bounds_v1(
    h: *mut MipHandle,
    j: usize,
    lo: f64,
    hi: f64,
) -> i32 {
    edit(h, |v| v.session.change_bounds(j, lo, hi))
}

/// # Safety
/// The handle must be live and exclusively held.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn xepa_mip_change_row_bounds_v1(
    h: *mut MipHandle,
    i: usize,
    lo: f64,
    hi: f64,
) -> i32 {
    edit(h, |v| v.session.change_row_bounds(i, lo, hi))
}

/// # Safety
/// The handle must be live and exclusive. For a nonempty batch, rows
/// must point to count readable current row IDs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn xepa_mip_remove_rows_v1(
    h: *mut MipHandle,
    count: usize,
    rows: *const usize,
) -> i32 {
    edit(h, |v| unsafe { v.session.remove_rows(input(rows, count)?) })
}

/// # Safety
/// The handle must be live and exclusively held.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn xepa_mip_change_cost_v1(h: *mut MipHandle, j: usize, cost: f64) -> i32 {
    edit(h, |v| v.session.change_cost(j, cost))
}

/// # Safety
/// The handle must be live and exclusively held.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn xepa_mip_change_coeff_v1(
    h: *mut MipHandle,
    i: usize,
    j: usize,
    value: f64,
) -> i32 {
    edit(h, |v| v.session.change_coeff(i, j, value))
}

/// # Safety
/// The handle must be live and exclusive. Readable lengths for ptr,
/// index, value, lo and hi are cols+1, nnz, nnz, rows and rows.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn xepa_mip_add_rows_v1(
    h: *mut MipHandle,
    rows: usize,
    nnz: usize,
    ptr: *const i32,
    index: *const i32,
    value: *const f64,
    lo: *const f64,
    hi: *const f64,
) -> i32 {
    edit(h, |v| unsafe {
        let a = matrix(v.session.shape().1, rows, nnz, ptr, index, value)?;
        v.session
            .add_csc_rows(&a, input(lo, rows)?, input(hi, rows)?)
    })
}

/// # Safety
/// The handle must be live and exclusive. Output buffers must be writable
/// and disjoint, with capacity for all rows including appended ones.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn xepa_mip_solve_v1(h: *mut MipHandle, response: *mut Response) -> i32 {
    if response.is_null() || !response.is_aligned() {
        return -1;
    }
    let mut status = -1;
    let rc = edit(h, |v| unsafe {
        let out = &mut *response;
        let (m, n) = v.session.shape();
        validate_output(out, n, m)?;
        status = publish(v.session.solve(v.options)?, out, n, m)? as i32;
        Ok(())
    });
    if rc == 0 { status } else { rc }
}

/// Reoptimize dispatch at the last accepted discrete assignment.
/// # Safety
/// The handle and output arrays follow xepa_mip_solve_v1. The result is
/// for the fixed LP alone, with row prices in original model order.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn xepa_mip_price_commitment_v1(
    h: *mut MipHandle,
    response: *mut Response,
) -> i32 {
    if response.is_null() || !response.is_aligned() {
        return -1;
    }
    let mut status = -1;
    let rc = edit(h, |v| unsafe {
        let out = &mut *response;
        let (m, n) = v.session.shape();
        validate_output(out, n, m)?;
        status = publish(v.session.price_commitment(v.options)?, out, n, m)? as i32;
        Ok(())
    });
    if rc == 0 { status } else { rc }
}

/// # Safety
/// Pass null or a live, exclusive handle. Never use it after destruction.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn xepa_mip_destroy_v1(h: *mut MipHandle) {
    if !h.is_null() {
        drop(unsafe { Box::from_raw(h) });
    }
}

/// Create or update a commitment session and solve one complete snapshot.
/// # Safety
/// slot must point to null or a live, exclusive MIP handle. Follow the
/// xepa_solve_v1 buffer contract. Destroy the resulting handle once.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn xepa_mip_commitment_v1(
    slot: *mut *mut MipHandle,
    request: *const Request,
    response: *mut Response,
) -> i32 {
    if request.is_null() || !request.is_aligned() || response.is_null() || !response.is_aligned() {
        return -1;
    }
    let entered = Instant::now();
    let mut status = -1;
    let rc = edit(slot, |handle| unsafe {
        let r = &*request;
        let out = &mut *response;
        validate_output(out, r.cols, r.rows)?;
        let opts = options(r);
        opts.validate()?;
        let model = load(r)?;
        let loaded = entered.elapsed();
        let start = if r.start.is_null() {
            None
        } else {
            let x = input(r.start, r.cols)?;
            if x.iter().any(|v| !v.is_finite()) {
                return Err("invalid start".into());
            }
            Some(x)
        };
        let state = if handle.is_null() {
            let session = XepaMipSession::new(model)?;
            *handle = Box::into_raw(Box::new(MipHandle {
                session,
                options: opts,
            }));
            &mut **handle
        } else {
            if !handle.is_aligned() {
                return Err("invalid handle".into());
            }
            let state = &mut **handle;
            state.session.reload(model)?;
            state.options = opts;
            state
        };
        let mut tick = |t, x, b| r.tick.is_some_and(|f| f(r.context, t, x, b) != 0);
        let setup = entered.elapsed();
        let trace = std::env::var("XEPA_UC_TIMING").as_deref() == Ok("1");
        if trace {
            eprintln!(
                "Xepa UC limit={:.3}s load={:.3}s session={:.3}s",
                opts.seconds,
                loaded.as_secs_f64(),
                (setup - loaded).as_secs_f64()
            );
        }
        let result = state.session.solve_snapshot(
            opts,
            start,
            if r.tick.is_some() {
                Some(&mut tick)
            } else {
                None
            },
            entered,
        )?;
        status = publish(result, out, r.cols, r.rows)? as i32;
        if trace {
            eprintln!(
                "Xepa UC total={:.3}s status={status}",
                entered.elapsed().as_secs_f64()
            );
        }
        Ok(())
    });
    if rc == 0 { status } else { rc }
}
