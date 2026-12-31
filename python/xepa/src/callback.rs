//! Reattach only for user code and preserve the original Python exception.
use pyo3::prelude::*;
use xepa_bindings::{CallbackAction, LinearRow, MipProgressEvent, XepaCallback};

type Row = (Vec<(usize, f64)>, f64, f64);

#[derive(Default)]
pub(super) struct Callbacks {
    pub progress: Option<Py<PyAny>>,
    pub incumbent: Option<Py<PyAny>>,
    pub node_lp: Option<Py<PyAny>>,
    pub error: Option<PyErr>,
}

impl Callbacks {
    fn rows(&mut self, x: &[f64], objective: Option<f64>) -> Result<Vec<LinearRow>, String> {
        let handler = if objective.is_some() {
            &self.incumbent
        } else {
            &self.node_lp
        };
        let Some(f) = handler else {
            return Ok(Vec::new());
        };
        let result = Python::attach(|py| {
            let reply = match objective {
                Some(z) => f.call1(py, (x.to_vec(), z))?,
                None => f.call1(py, (x.to_vec(),))?,
            };
            reply.extract::<Option<Vec<Row>>>(py)
        });
        result
            .map(|batch| {
                batch
                    .unwrap_or_default()
                    .into_iter()
                    .map(|(entries, lower, upper)| LinearRow {
                        entries,
                        lower,
                        upper,
                    })
                    .collect()
            })
            .map_err(|error| {
                self.error = Some(error);
                "Python separator failed".into()
            })
    }
}

impl XepaCallback for Callbacks {
    fn on_mip_progress(&mut self, e: MipProgressEvent) -> CallbackAction {
        let Some(f) = &self.progress else {
            return CallbackAction::Continue;
        };
        let result: PyResult<_> = Python::attach(|py| {
            let value = f.call1(py, (e.seconds, e.nodes, e.incumbent, e.bound))?;
            if value.is_none(py) {
                Ok(CallbackAction::Continue)
            } else if let Ok(stop) = value.extract::<bool>(py) {
                Ok(if stop {
                    CallbackAction::Interrupt
                } else {
                    CallbackAction::Continue
                })
            } else {
                Ok(CallbackAction::InjectIncumbent(value.extract(py)?))
            }
        });
        result.unwrap_or_else(|error| {
            self.error = Some(error);
            CallbackAction::Interrupt
        })
    }

    fn on_mip_incumbent(&mut self, x: &[f64], z: f64) -> Result<Vec<LinearRow>, String> {
        self.rows(x, Some(z))
    }

    fn on_mip_node_lp(&mut self, x: &[f64]) -> Result<Vec<LinearRow>, String> {
        self.rows(x, None)
    }
}
