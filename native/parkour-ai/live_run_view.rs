use crate::{
    best_files::{Evaluation, Metrics},
    replay::Status,
};

#[derive(Clone, Default)]
pub struct TrainingView {
    pub run: String,
    pub course: String,
    pub profile_id: Option<&'static str>,
    pub profile_label: Option<&'static str>,
    pub origin: Option<&'static str>,
    pub status: String,
    pub stale: bool,
    pub elapsed_seconds: Option<f64>,
    pub applied_ticks: Option<u64>,
    pub optimized_ticks: Option<u64>,
    pub native_successes: Option<u64>,
    pub episodes: Option<u64>,
    pub best_reward: Option<f64>,
    pub mean_reward: Option<f64>,
    pub max_progress: Option<f64>,
    pub highest_landed: Option<u64>,
    pub target_count: Option<usize>,
    pub landed_rates: Vec<Option<f64>>,
    pub evaluation: Option<Evaluation>,
    pub previous_evaluation: Option<Evaluation>,
    pub effective: Vec<String>,
}

impl TrainingView {
    pub(super) fn from_metrics(
        run: &str,
        course: &str,
        origin: Option<&'static str>,
        metrics: &Metrics,
        previous_evaluation: Option<Evaluation>,
    ) -> Self {
        Self {
            run: crate::training::experiment_id(run),
            course: course.to_owned(),
            profile_id: metrics.profile_id,
            profile_label: metrics.profile_label,
            origin,
            status: metrics.status.clone(),
            stale: metrics.stale,
            elapsed_seconds: metrics.seconds,
            applied_ticks: metrics.ticks,
            optimized_ticks: metrics.trained_ticks,
            native_successes: metrics.training_successes,
            episodes: metrics.training_episodes,
            best_reward: metrics.best_training_reward,
            mean_reward: metrics.latest_mean_reward,
            max_progress: metrics.max_progress.or(metrics.best_training_progress),
            highest_landed: metrics.highest_landed,
            target_count: metrics.target_count,
            landed_rates: metrics.latest_landed_rates.clone(),
            evaluation: metrics.latest_evaluation.clone(),
            previous_evaluation,
            effective: metrics.effective.clone(),
        }
    }

    pub fn active(&self) -> bool {
        matches!(self.status.as_str(), "starting" | "running" | "finalizing")
    }

    pub fn status_label(&self) -> &'static str {
        match self.status.as_str() {
            "starting" => "Starting",
            "running" => "Running",
            "finalizing" => "Saving results",
            "stopped" => "Stopped",
            "completed" => "Run complete",
            "interrupted" => "Interrupted",
            "failed" => "Failed",
            _ => "Unavailable",
        }
    }

    pub fn badge_label(&self) -> &'static str {
        if self.stale {
            return "DELAYED";
        }
        match self.status.as_str() {
            "starting" => "STARTING",
            "running" => "RUNNING",
            "finalizing" => "SAVING",
            "stopped" => "STOPPED",
            "completed" => "DONE",
            "interrupted" => "INTERRUPTED",
            "failed" => "FAILED",
            _ => "UNAVAILABLE",
        }
    }

    pub fn profile_short(&self) -> &str {
        self.profile_id.or(self.profile_label).unwrap_or("—")
    }

    pub fn elapsed_label(&self) -> String {
        format_elapsed(self.elapsed_seconds)
    }

    pub fn ticks_label(&self) -> String {
        format_compact_ticks(self.optimized_ticks.or(self.applied_ticks))
    }

    pub fn finishes_label(&self) -> String {
        match (self.native_successes, self.episodes) {
            (Some(successes), Some(episodes)) => format!("{successes}/{episodes}"),
            (Some(successes), None) => successes.to_string(),
            _ => "—".into(),
        }
    }

    pub fn mean_reward_label(&self) -> String {
        self.mean_reward
            .or(self.best_reward)
            .map_or_else(|| "—".into(), |value| format!("{value:+.2}"))
    }

    pub fn max_progress_label(&self) -> String {
        self.max_progress
            .map_or_else(|| "—".into(), |value| format!("{:.0}%", value * 100.0))
    }
}

pub fn format_elapsed(seconds: Option<f64>) -> String {
    let Some(total) = seconds.filter(|s| s.is_finite() && *s >= 0.0) else {
        return "—".into();
    };
    let secs = total.floor() as u64;
    let hours = secs / 3600;
    let mins = (secs % 3600) / 60;
    let rem = secs % 60;
    if hours > 0 {
        format!("{hours}h {mins:02}m")
    } else if mins > 0 {
        format!("{mins}m {rem:02}s")
    } else {
        format!("{rem}s")
    }
}

pub fn format_compact_ticks(value: Option<u64>) -> String {
    let Some(n) = value else {
        return "—".into();
    };
    if n >= 1_000_000 {
        format!("{:.2}M", n as f64 / 1_000_000.0)
    } else if n >= 1_000 {
        format!("{:.1}k", n as f64 / 1_000.0)
    } else {
        n.to_string()
    }
}

#[derive(Clone)]
pub struct ReplayView {
    pub source: &'static str,
    pub run: Option<String>,
    pub course: Option<String>,
    pub recording: Option<String>,
    pub model_ticks: Option<u64>,
    pub state: &'static str,
    pub cursor: Option<(u32, u32)>,
    pub outcome: Option<Status>,
}

impl ReplayView {
    pub fn outcome_label(&self) -> &'static str {
        match self.outcome {
            Some(Status::Success) => "Course completed",
            Some(Status::Fell) => "Fell",
            Some(Status::Truncated) => "Time limit",
            Some(Status::InvalidPlayerState | Status::PhysicsError) => "Attempt invalid",
            _ => "Outcome unavailable",
        }
    }
}
