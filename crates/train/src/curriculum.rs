//! The difficulty curriculum. All of its constants live here.
//!
//! # Level
//!
//! A level `L` starts at `terrain.start_difficulty` and stays within
//! `[start_difficulty, max_difficulty]`. With `auto_curriculum` off it never
//! moves.
//!
//! # Course mix
//!
//! The `K` generated courses of a generation get difficulties spread evenly
//! over `[L · (1 − SPREAD), L]` (see [`Curriculum::course_difficulties`]): the
//! hardest is always at the frontier, the easiest at a quarter of it, so
//! easier terrain stays in the mix and skills are not forgotten.
//!
//! # Moving the level
//!
//! After every generation the champion's completion rate `c` on the harder
//! half of that generation's *generated* courses (the `⌈K / 2⌉` hardest,
//! difficulties in `[L · (1 − SPREAD / 2), L]` or so) feeds an exponential
//! moving average
//! `s ← (1 − SMOOTHING) · s + SMOOTHING · c` (starting at 0). Then:
//!
//! - **raise** by [`STEP`] when `s ≥ RAISE_THRESHOLD` and at least
//!   [`MIN_GENS_BEFORE_RAISE`] generations were spent at the current level;
//! - **lower** by [`STEP`] when `s ≤ LOWER_THRESHOLD`, at least
//!   [`MIN_GENS_BEFORE_LOWER`] generations were spent at the current level, and
//!   the level is above its floor;
//! - otherwise hold.
//!
//! After any change `s` is reset to the midpoint of the two thresholds
//! (hysteresis: the new level must prove itself over several generations
//! before the next move, in either direction), and the generation counter at
//! the level restarts.
//!
//! Judging only the harder half keeps the level at the robot's real
//! frontier: over the whole mix, a robot that fails every course near `L`
//! could still score 80 % on the easier ones and keep climbing past what it
//! can do.
//!
//! With the defaults a champion that completes everything climbs one step
//! every 3 generations (0 → 1 in 60 generations); one that completes nothing
//! drops one step every 10.

use serde::{Deserialize, Serialize};
use tobor_model::TerrainConfig;

/// Champion completion (smoothed) at or above which the level rises.
pub const RAISE_THRESHOLD: f32 = 0.8;
/// Champion completion (smoothed) at or below which the level falls.
pub const LOWER_THRESHOLD: f32 = 0.3;
/// Weight of the newest generation in the moving average (≈ a 3-generation
/// window).
pub const SMOOTHING: f32 = 0.3;
/// Size of one level change.
pub const STEP: f32 = 0.05;
/// Generations at a level before it may rise.
pub const MIN_GENS_BEFORE_RAISE: u32 = 3;
/// Generations at a level before it may fall.
pub const MIN_GENS_BEFORE_LOWER: u32 = 10;
/// The easiest generated course of a generation is at `L · (1 − SPREAD)`.
pub const SPREAD: f32 = 0.75;

/// What [`Curriculum::update`] did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LevelChange {
    Raised,
    Lowered,
    Held,
}

/// Curriculum state (part of a checkpoint).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Curriculum {
    /// Current difficulty level.
    pub level: f32,
    /// Moving average of the champion's completion.
    pub smoothed: f32,
    /// Generations completed at the current level.
    pub gens_at_level: u32,
    /// Lowest and highest level.
    pub floor: f32,
    pub cap: f32,
    /// False: the level never moves.
    pub auto: bool,
}

impl Curriculum {
    pub fn new(t: &TerrainConfig) -> Self {
        let floor = t.start_difficulty.clamp(0.0, 1.0);
        let cap = t.max_difficulty.clamp(floor, 1.0);
        Self {
            level: floor,
            smoothed: 0.0,
            gens_at_level: 0,
            floor,
            cap,
            auto: t.auto_curriculum,
        }
    }

    /// New limits and switch from changed settings (`t`), as [`Self::new`]
    /// derives them. The level stays where it is, moved only as far as
    /// needed to lie within the new floor and cap; when that moves it, the
    /// moving average and the count of generations at the level restart as
    /// after any change of level. Returns true when the level moved.
    pub fn set_limits(&mut self, t: &TerrainConfig) -> bool {
        let fresh = Curriculum::new(t);
        self.floor = fresh.floor;
        self.cap = fresh.cap;
        self.auto = fresh.auto;
        let level = self.level.clamp(self.floor, self.cap);
        if level == self.level {
            return false;
        }
        self.level = level;
        self.smoothed = 0.5 * (RAISE_THRESHOLD + LOWER_THRESHOLD);
        self.gens_at_level = 0;
        true
    }

    /// Difficulties of the `k` generated courses of a generation, easiest
    /// first: evenly spaced over `[level · (1 − SPREAD), level]`.
    pub fn course_difficulties(&self, k: usize) -> Vec<f32> {
        (0..k)
            .map(|i| {
                let frac = if k <= 1 {
                    1.0
                } else {
                    1.0 - SPREAD * (k - 1 - i) as f32 / (k - 1) as f32
                };
                (self.level * frac).clamp(0.0, 1.0)
            })
            .collect()
    }

    /// Feeds the champion's completion rate (0..=1) of one generation.
    pub fn update(&mut self, completion: f32) -> LevelChange {
        let c = if completion.is_finite() { completion.clamp(0.0, 1.0) } else { 0.0 };
        self.smoothed = (1.0 - SMOOTHING) * self.smoothed + SMOOTHING * c;
        self.gens_at_level = self.gens_at_level.saturating_add(1);
        if !self.auto {
            return LevelChange::Held;
        }
        let change = if self.smoothed >= RAISE_THRESHOLD
            && self.gens_at_level >= MIN_GENS_BEFORE_RAISE
            && self.level < self.cap
        {
            self.level = (self.level + STEP).min(self.cap);
            if self.cap - self.level < 1e-4 {
                self.level = self.cap; // no rounding-residue extra step
            }
            LevelChange::Raised
        } else if self.smoothed <= LOWER_THRESHOLD
            && self.gens_at_level >= MIN_GENS_BEFORE_LOWER
            && self.level > self.floor
        {
            self.level = (self.level - STEP).max(self.floor);
            if self.level - self.floor < 1e-4 {
                self.level = self.floor;
            }
            LevelChange::Lowered
        } else {
            LevelChange::Held
        };
        if change != LevelChange::Held {
            self.smoothed = 0.5 * (RAISE_THRESHOLD + LOWER_THRESHOLD);
            self.gens_at_level = 0;
        }
        change
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn terrain(start: f32, max: f32, auto: bool) -> TerrainConfig {
        TerrainConfig {
            features: tobor_model::TerrainFeature::STATIC.to_vec(),
            course_length_scales: 10.0,
            start_difficulty: start,
            max_difficulty: max,
            auto_curriculum: auto,
        }
    }

    #[test]
    fn mix_spans_quarter_to_level() {
        let mut c = Curriculum::new(&terrain(0.0, 1.0, true));
        assert_eq!(c.course_difficulties(6), vec![0.0; 6]);
        c.level = 0.8;
        let d = c.course_difficulties(6);
        assert_eq!(d.len(), 6);
        assert!((d[0] - 0.2).abs() < 1e-6, "{d:?}");
        assert!((d[5] - 0.8).abs() < 1e-6);
        assert!(d.windows(2).all(|w| w[0] < w[1]));
        assert_eq!(c.course_difficulties(1), vec![0.8]);
        assert!(c.course_difficulties(0).is_empty());
    }

    #[test]
    fn perfect_champion_climbs_every_three_generations_to_cap() {
        let mut c = Curriculum::new(&terrain(0.0, 0.3, true));
        let mut changes = Vec::new();
        for g in 0..40 {
            if c.update(1.0) == LevelChange::Raised {
                changes.push(g);
            }
        }
        // First raise needs the average to climb from 0: 1−0.7^n ≥ 0.8 → n = 5.
        // Afterwards it restarts at 0.55: 0.685, 0.78, 0.846 → every 3.
        assert_eq!(changes, vec![4, 7, 10, 13, 16, 19]);
        assert!((c.level - 0.3).abs() < 1e-6);
    }

    #[test]
    fn failing_champion_holds_then_lowers_but_not_below_floor() {
        let mut c = Curriculum::new(&terrain(0.1, 1.0, true));
        c.level = 0.25;
        c.smoothed = 0.55;
        let mut log = Vec::new();
        for _ in 0..60 {
            log.push(c.update(0.0));
        }
        let lowered: Vec<usize> = log
            .iter()
            .enumerate()
            .filter(|(_, x)| **x == LevelChange::Lowered)
            .map(|(i, _)| i)
            .collect();
        assert_eq!(lowered, vec![9, 19, 29]);
        assert!((c.level - 0.1).abs() < 1e-6, "{}", c.level);
        assert!(log.iter().all(|x| *x != LevelChange::Raised));
    }

    #[test]
    fn middling_completion_holds() {
        let mut c = Curriculum::new(&terrain(0.0, 1.0, true));
        c.level = 0.5;
        for _ in 0..100 {
            assert_eq!(c.update(0.5), LevelChange::Held);
        }
        assert_eq!(c.level, 0.5);
    }

    #[test]
    fn hysteresis_after_raise() {
        let mut c = Curriculum::new(&terrain(0.0, 1.0, true));
        for _ in 0..5 {
            c.update(1.0);
        }
        assert!((c.level - STEP).abs() < 1e-6);
        // A sudden collapse right after the raise does not lower immediately.
        for _ in 0..(MIN_GENS_BEFORE_LOWER - 1) {
            assert_eq!(c.update(0.0), LevelChange::Held);
        }
        assert_eq!(c.update(0.0), LevelChange::Lowered);
    }

    #[test]
    fn new_limits_move_the_level_only_as_far_as_needed() {
        let mut c = Curriculum::new(&terrain(0.0, 1.0, true));
        c.level = 0.5;
        c.smoothed = 0.7;
        c.gens_at_level = 6;
        // Limits around the level: only the limits and the switch change.
        assert!(!c.set_limits(&terrain(0.2, 0.8, false)));
        assert_eq!((c.level, c.smoothed, c.gens_at_level), (0.5, 0.7, 6));
        assert_eq!((c.floor, c.cap, c.auto), (0.2, 0.8, false));
        // A cap below the level brings it down to the cap and restarts the
        // average and the count.
        assert!(c.set_limits(&terrain(0.2, 0.3, true)));
        assert_eq!((c.level, c.gens_at_level), (0.3, 0));
        assert_eq!(c.smoothed, 0.5 * (RAISE_THRESHOLD + LOWER_THRESHOLD));
        // A floor above it brings it up.
        assert!(c.set_limits(&terrain(0.6, 1.0, true)));
        assert_eq!(c.level, 0.6);
    }

    #[test]
    fn off_never_moves() {
        let mut c = Curriculum::new(&terrain(0.4, 1.0, false));
        for i in 0..50 {
            c.update(if i % 2 == 0 { 1.0 } else { 0.0 });
            c.update(1.0);
        }
        assert_eq!(c.level, 0.4);
    }
}
