//! Estimate the economic lifetime of a basis from completed dual pivots.
//! The deterministic path still uses the caller's update limit.
use std::time::Duration;

const WINDOW: usize = 16;

#[derive(Default)]
pub(super) struct Lifetime {
    factor: f64,
    drift: Option<f64>,
    baseline: Option<f64>,
    window: f64,
    accepted: usize,
    cap: usize,
}

impl Lifetime {
    pub fn new(cap: usize, initial: Option<Duration>) -> Option<Self> {
        if cap < 4 * WINDOW || std::env::var("XEPA_ADAPTIVE_REFACTOR").as_deref() != Ok("1") {
            return None;
        }
        Some(Self {
            cap,
            factor: initial.map_or(0., |v| v.as_secs_f64()),
            ..Self::default()
        })
    }

    pub fn restart(&mut self, elapsed: Duration) -> usize {
        let seconds = elapsed.as_secs_f64();
        if self.factor == 0. {
            self.factor = seconds;
        } else {
            self.factor += 0.25 * (seconds - self.factor);
        }
        self.accepted = 0;
        self.baseline = None;
        self.window = 0.;
        self.limit()
    }

    pub fn sample(&mut self, elapsed: Duration) -> usize {
        self.window += elapsed.as_secs_f64();
        self.accepted += 1;
        if self.accepted % WINDOW == 0 {
            let cost = self.window / WINDOW as f64;
            self.window = 0.;
            if let Some(first) = self.baseline {
                // Clip scheduling outliers before estimating marginal
                // solve cost per additional eta or Forrest-Tomlin update.
                let slope = (cost.min(4. * first) - first) / (self.accepted - WINDOW) as f64;
                let old = self.drift.unwrap_or(slope);
                self.drift = Some(old + 0.25 * (slope - old));
            } else {
                self.baseline = Some(cost);
            }
        }
        self.limit()
    }

    fn limit(&self) -> usize {
        let Some(drift) = self.drift else {
            return self.cap;
        };
        if self.factor <= 0. || drift <= 0. {
            return self.cap;
        }
        // Minimize T_factor/k + drift*k/2. Never override fill,
        // instability or the configured maximum number of updates.
        ((2. * self.factor / drift).sqrt().round() as usize).clamp(2 * WINDOW, self.cap)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tracks_slope_and_resets_at_a_fresh_basis() {
        let mut life = Lifetime {
            cap: 256,
            factor: 0.005,
            ..Lifetime::default()
        };
        for k in 0..96 {
            life.sample(Duration::from_micros(100 + k));
        }
        assert_eq!(life.limit(), 100);
        life.restart(Duration::from_millis(5));
        assert_eq!(life.accepted, 0);
        for k in 0..96 {
            life.sample(Duration::from_micros(300 - k));
        }
        assert_eq!(life.limit(), 256);
        life.restart(Duration::from_millis(5));
        for _ in 0..96 {
            life.sample(Duration::from_micros(100));
        }
        assert_eq!(life.limit(), 256);
    }
}
