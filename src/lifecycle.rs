//! Sequential multi-modal hot-swap lifecycle FSM & memory guard
//! inspired solely by electron lifecycle FSM.
//!
//! Lets electron host Language (small & large), Audio, Vision, and World/JEPA
//! models over a single shared `ThreadPool` while guaranteeing inactive models
//! drain and drop cleanly before the next model allocates.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Modality {
    Language,
    Adapter,
}

impl Modality {
    pub fn as_str(&self) -> &'static str {
        match self {
            Modality::Language => "language",
            Modality::Adapter => "adapter",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LifecycleState {
    Idle,
    Loading,
    Active,
    Draining,
    Unloaded,
    RejectedBudget,
}

impl LifecycleState {
    pub fn as_str(&self) -> &'static str {
        match self {
            LifecycleState::Idle => "idle",
            LifecycleState::Loading => "loading",
            LifecycleState::Active => "active",
            LifecycleState::Draining => "draining",
            LifecycleState::Unloaded => "unloaded",
            LifecycleState::RejectedBudget => "rejected_budget",
        }
    }
}

#[derive(Debug, Clone)]
pub struct ModelSpec {
    pub id: String,
    pub modality: Modality,
    pub file_mb: f64,
    pub est_peak_rss_mb: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Admission {
    Allow { predicted_rss_mb: f64 },
    Deny { reason: String, predicted_rss_mb: f64, cap_mb: f64 },
}

#[derive(Debug, Clone)]
pub struct MemoryBudgetGuard {
    pub hard_rss_cap_mb: f64,
    pub tight_cap_mb: f64,
    pub runtime_overhead_mb: f64,
}

impl Default for MemoryBudgetGuard {
    fn default() -> Self {
        Self {
            hard_rss_cap_mb: 900.0,
            tight_cap_mb: 512.0,
            runtime_overhead_mb: 32.0,
        }
    }
}

impl MemoryBudgetGuard {
    pub fn desktop_default(cap_mb: f64) -> Self {
        Self {
            hard_rss_cap_mb: cap_mb,
            tight_cap_mb: (cap_mb * 0.6).max(512.0),
            runtime_overhead_mb: 64.0,
        }
    }

    pub fn admit_sequential(&self, spec: &ModelSpec, baseline_rss_mb: f64, tight: bool) -> Admission {
        let cap = if tight { self.tight_cap_mb } else { self.hard_rss_cap_mb };
        let predicted = baseline_rss_mb + spec.est_peak_rss_mb + self.runtime_overhead_mb;
        if predicted <= cap {
            Admission::Allow { predicted_rss_mb: predicted }
        } else {
            Admission::Deny {
                reason: format!(
                    "predicted RSS {:.1} MB exceeds {:.1} MB cap (model={}, modality={})",
                    predicted,
                    cap,
                    spec.id,
                    spec.modality.as_str()
                ),
                predicted_rss_mb: predicted,
                cap_mb: cap,
            }
        }
    }
}

/// Manages one active resident model slot across all modalities.
/// Enforces: Active -> Draining -> Unloaded -> Loading -> Active.
pub struct HotSwapManager {
    pub guard: MemoryBudgetGuard,
    pub state: LifecycleState,
    pub active: Option<ModelSpec>,
    pub swap_count: u64,
    pub rejected_count: u64,
}

impl HotSwapManager {
    pub fn new(guard: MemoryBudgetGuard) -> Self {
        Self {
            guard,
            state: LifecycleState::Idle,
            active: None,
            swap_count: 0,
            rejected_count: 0,
        }
    }

    /// Attempt to swap in `next` using `loader`. The currently active model is
    /// drained and unloaded first (enforcing zero RAM stacking). If the budget
    /// guard denies `next`, state becomes `RejectedBudget` without loading it.
    pub fn swap<T, E, F>(
        &mut self,
        next: ModelSpec,
        slot: &mut Option<T>,
        baseline_rss_mb: f64,
        tight: bool,
        loader: F,
    ) -> Result<Admission, String>
    where
        F: FnOnce(&ModelSpec) -> Result<T, E>,
        E: std::fmt::Display,
    {
        let decision = self.guard.admit_sequential(&next, baseline_rss_mb, tight);
        if let Admission::Deny { ref reason, .. } = decision {
            self.state = LifecycleState::RejectedBudget;
            self.rejected_count += 1;
            return Err(reason.clone());
        }

        if slot.is_some() {
            self.state = LifecycleState::Draining;
            *slot = None; // drop KV + mmap handle before allocating next
            self.active = None;
            self.state = LifecycleState::Unloaded;
        }

        self.state = LifecycleState::Loading;
        match loader(&next) {
            Ok(model) => {
                *slot = Some(model);
                self.active = Some(next);
                self.state = LifecycleState::Active;
                self.swap_count += 1;
                Ok(decision)
            }
            Err(err) => {
                self.state = LifecycleState::Unloaded;
                self.active = None;
                Err(format!("load failed for {}: {err}", next.id))
            }
        }
    }

    pub fn unload<T>(&mut self, slot: &mut Option<T>) {
        if slot.is_some() {
            self.state = LifecycleState::Draining;
            *slot = None;
        }
        self.active = None;
        self.state = LifecycleState::Unloaded;
    }

    pub fn status_json(&self) -> serde_json::Value {
        serde_json::json!({
            "lifecycle_state": self.state.as_str(),
            "active_model": self.active.as_ref().map(|s| &s.id),
            "active_modality": self.active.as_ref().map(|s| s.modality.as_str()),
            "est_resident_mb": self.active.as_ref().map(|s| s.est_peak_rss_mb).unwrap_or(0.0),
            "hard_rss_cap_mb": self.guard.hard_rss_cap_mb,
            "swap_count": self.swap_count,
            "rejected_count": self.rejected_count,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lifecycle_hotswap_enforces_sequential_drop_and_budget() {
        let mut mgr = HotSwapManager::new(MemoryBudgetGuard::default());
        let mut slot: Option<String> = None;

        let m1 = ModelSpec { id: "gemma3-270m-q8".into(), modality: Modality::Language, file_mb: 278.0, est_peak_rss_mb: 350.0 };
        let m2 = ModelSpec { id: "qwen2.5-0.5b-q8".into(), modality: Modality::Language, file_mb: 644.0, est_peak_rss_mb: 720.0 };
        let m3 = ModelSpec { id: "gemma3-270m-elp4".into(), modality: Modality::Language, file_mb: 211.5, est_peak_rss_mb: 270.0 };
        let too_big = ModelSpec { id: "llm-7b".into(), modality: Modality::Language, file_mb: 4200.0, est_peak_rss_mb: 4800.0 };

        for spec in [m1, m2, m3] {
            let res = mgr.swap(spec.clone(), &mut slot, 20.0, false, |s| Ok::<_, String>(format!("loaded:{}", s.id)));
            assert!(res.is_ok(), "expected allow for {}", spec.id);
            assert_eq!(mgr.state, LifecycleState::Active);
            assert_eq!(slot.as_deref(), Some(format!("loaded:{}", spec.id).as_str()));
        }
        assert_eq!(mgr.swap_count, 3);

        // Oversized model must be denied without crashing
        let denied = mgr.swap(too_big, &mut slot, 20.0, false, |_| Ok::<_, String>("nope".into()));
        assert!(denied.is_err());
        assert_eq!(mgr.state, LifecycleState::RejectedBudget);
        assert_eq!(mgr.rejected_count, 1);

        // Active model still cleanly unloadable
        mgr.unload(&mut slot);
        assert!(slot.is_none());
        assert_eq!(mgr.state, LifecycleState::Unloaded);
    }
}
