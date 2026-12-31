//! Callback pointers are borrowed only for the synchronous solve. Rows and
//! proposals are copied while the caller still owns the backing storage.
use super::*;

#[repr(i32)]
#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Progress = 0,
    Incumbent = 1,
    NodeLp = 2,
}

#[repr(C)]
pub struct Event {
    kind: Kind,
    cols: usize,
    x: *const f64,
    seconds: f64,
    nodes: usize,
    objective: f64,
    bound: f64,
}

pub struct Reply {
    kind: Kind,
    cols: usize,
    rows: Vec<LinearRow>,
    candidate: Option<Vec<f64>>,
    invalid: bool,
}

type Handler = unsafe extern "C" fn(*mut c_void, *const Event, *mut Reply) -> i32;

struct Bridge {
    handler: Handler,
    context: *mut c_void,
    cols: usize,
    failed: bool,
}

impl Bridge {
    fn call(&self, kind: Kind, x: *const f64, e: MipProgressEvent) -> Result<(i32, Reply), String> {
        let event = Event {
            kind,
            cols: self.cols,
            x,
            seconds: e.seconds,
            nodes: e.nodes,
            objective: e.incumbent,
            bound: e.bound,
        };
        let mut reply = Reply {
            kind,
            cols: self.cols,
            rows: Vec::new(),
            candidate: None,
            invalid: false,
        };
        let code = unsafe { (self.handler)(self.context, &event, &mut reply) };
        if reply.invalid
            || (code != 0 && !(code == 1 && kind == Kind::Progress && reply.candidate.is_none()))
        {
            return Err("invalid MIP callback response".into());
        }
        Ok((code, reply))
    }

    fn separate(&self, kind: Kind, x: &[f64], objective: f64) -> Result<Vec<LinearRow>, String> {
        let e = MipProgressEvent {
            seconds: f64::NAN,
            nodes: 0,
            incumbent: objective,
            bound: f64::NAN,
        };
        Ok(self.call(kind, x.as_ptr(), e)?.1.rows)
    }
}

impl XepaCallback for Bridge {
    fn on_mip_progress(&mut self, event: MipProgressEvent) -> CallbackAction {
        match self.call(Kind::Progress, std::ptr::null(), event) {
            Ok((0, reply)) => reply
                .candidate
                .map_or(CallbackAction::Continue, CallbackAction::InjectIncumbent),
            Ok(_) => CallbackAction::Interrupt,
            Err(_) => {
                self.failed = true;
                CallbackAction::Interrupt
            }
        }
    }

    fn on_mip_incumbent(&mut self, x: &[f64], objective: f64) -> Result<Vec<LinearRow>, String> {
        self.separate(Kind::Incumbent, x, objective)
    }

    fn on_mip_node_lp(&mut self, x: &[f64]) -> Result<Vec<LinearRow>, String> {
        self.separate(Kind::NodeLp, x, f64::NAN)
    }
}

fn submit(ptr: *mut Reply, f: impl FnOnce(&mut Reply) -> Result<(), String>) -> i32 {
    if ptr.is_null() || !ptr.is_aligned() {
        return -1;
    }
    let reply = unsafe { &mut *ptr };
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(reply))) {
        Ok(Ok(())) => 0,
        _ => {
            reply.invalid = true;
            -1
        }
    }
}

/// # Safety
/// Use the current reply during the callback. The array must have n elements.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn xepa_mip_inject_v1(reply: *mut Reply, n: usize, x: *const f64) -> i32 {
    submit(reply, |r| {
        if r.kind != Kind::Progress || n != r.cols || r.candidate.is_some() {
            return Err("invalid incumbent submission".into());
        }
        r.candidate = Some(unsafe { input(x, n)? }.to_vec());
        Ok(())
    })
}

/// # Safety
/// Both input arrays have nnz elements. The reply is valid only inside
/// a node or incumbent callback and must have exclusive access.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn xepa_mip_submit_row_v1(
    reply: *mut Reply,
    nnz: usize,
    index: *const i32,
    value: *const f64,
    lower: f64,
    upper: f64,
) -> i32 {
    submit(reply, |r| {
        if r.kind == Kind::Progress || nnz > r.cols {
            return Err("invalid cut submission".into());
        }
        let js = unsafe { input(index, nnz)? };
        let vs = unsafe { input(value, nnz)? };
        let entries = js.iter().zip(vs).map(|(&j, &v)| (j as usize, v)).collect();
        let row = LinearRow {
            entries,
            lower,
            upper,
        };
        row.validate(r.cols)?;
        r.rows.push(row);
        Ok(())
    })
}

/// # Safety
/// The array and lifetime requirements of xepa_solve_v1 apply. The handler
/// must not retain event or reply pointers, unwind or use them concurrently.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn xepa_solve_callback_v1(
    request: *const Request,
    handler: Option<Handler>,
    response: *mut Response,
) -> i32 {
    if request.is_null() || !request.is_aligned() || response.is_null() || !response.is_aligned() {
        return -1;
    }
    std::panic::catch_unwind(|| unsafe {
        let r = &*request;
        let out = &mut *response;
        validate_output(out, r.cols, r.rows)?;
        if r.tick.is_some() {
            return Err("choose one callback interface".into());
        }
        let mut cb = Bridge {
            handler: handler.ok_or("missing callback")?,
            cols: r.cols,
            context: r.context,
            failed: false,
        };
        let mut session = XepaMipSession::new(load(r)?)?;
        if !r.start.is_null() {
            session.set_start(input(r.start, r.cols)?.to_vec())?;
        }
        let solution = session.solve_with_callback(options(r), &mut cb)?;
        if cb.failed {
            return Err("callback failed".into());
        }
        publish(solution, out, r.cols, r.rows)
    })
    .map_or(-2, |result| result.map_or(-1, |status| status as i32))
}
