//! Procedural course generator for Tobor.
//!
//! `(seed, difficulty, scale, length, features) → CourseSpec`, pure and
//! deterministic. The trainer calls [`generate`] for every fresh training
//! course; the server calls it to preview what the trainer sees.
//!
//! # Shape of a course
//! One continuous ground polyline running left to right with non-decreasing x
//! (vertical faces allowed, no overhangs). Flat ground extends
//! [`Tuning::back_margin`] scales behind the start (at x = 0, y = 0) and
//! [`Tuning::front_margin`] beyond the goal. A flat run-up of at least
//! [`Tuning::run_up_min`] scales precedes the first obstacle, and the goal sits
//! on flat ground at exactly the (clamped) requested distance. Gaps are pits in
//! the same polyline: straight down [`Tuning::pit_depth`], across, straight up.
//!
//! # Moving kinds
//! Only when `GenParams::features` asks for them, three kinds put moving parts
//! (`CourseSpec::movers`) on the course, at most `MAX_MOVING_PARTS` in all,
//! with ids 1, 2, … in course order:
//! - *platform*: a pit as deep as a gap's but wider than any gap, crossed by a
//!   deck (`Motion::Slide`) that starts at the near rim, top flush with it,
//!   and travels to the far rim (which may be higher or lower) and back;
//! - *seesaw*: a bar on a pivot just past its middle (`Motion::Hinge`), resting
//!   near end down on flat ground, limited to turn between that rest and its
//!   far end meeting the ground;
//! - *loose*: a cluster of balls and lying bars (`Motion::Loose`) resting on
//!   flat ground.
//!
//! Every moving part lies and moves within its obstacle's `x_start..=x_end`
//! (see [`Obstacle::movers`]), so never over the start or the goal. Without
//! a moving kind in the feature set the generator's output is exactly what it
//! was before the moving kinds existed (pinned by `tests/static_golden.rs`).
//!
//! # Difficulty
//! Difficulty 0 is perfectly flat. As it rises, obstacle magnitudes grow
//! (quadratically by default, see [`Tuning::magnitude_curve`]) up to the
//! [`Tuning`] maxima, which are calibrated to the limit of the most capable
//! starter robot, the flat spacing between obstacles
//! shrinks from [`Tuning::spacing_easy`] to [`Tuning::spacing_hard`], the
//! number of obstacle kinds in use grows from one to all allowed kinds, stairs
//! get more steps and shorter treads, and the course's net elevation change
//! may grow. Within a course, each obstacle gets a random fraction of the
//! difficulty's magnitude, biased so easier ones tend to come first.
//!
//! # Scale invariance
//! Generation happens in units of robot scale and is multiplied by the scale
//! at the end, so every coordinate is exactly `scale ×` a function of
//! `(seed, difficulty, length / scale, features)`. Only `goal_radius` departs
//! from this, through its floor of [`Tuning::goal_radius_min_m`] metres, and
//! moving parts: their positions also include the terrain's fixed 0.02 m
//! half-thickness (they rest on its surface) and radii are raised to the
//! contract's 0.01 m minimum, while slide periods and seesaw damping follow
//! the robot's natural time √(scale / g), so they mean the same to any size.
//!
//! # Determinism
//! A built-in SplitMix64 stream and only `+ − × ÷ √` and rounding are used (no
//! platform `sin`/`exp`; the seesaw's angle limits use a series arc tangent),
//! so the output is identical on every machine.

mod generate;
mod rng;
mod tuning;

pub use generate::{Layout, NormalizedParams, Obstacle};
pub use tuning::Tuning;

use tobor_model::{CourseSpec, GenParams};

/// Generate a course with the default [`Tuning`].
///
/// Deterministic and total: the same params always give the same course, and
/// it never panics (out-of-range params are clamped, see
/// [`NormalizedParams::new`]).
pub fn generate(params: &GenParams) -> CourseSpec {
    generate_with(params, &Tuning::default())
}

/// Generate a course with explicit size constants. The tuning is sanitised
/// first ([`Tuning::sanitized`]), so it cannot produce invalid geometry.
pub fn generate_with(params: &GenParams, tuning: &Tuning) -> CourseSpec {
    generate::layout(params, tuning).course
}

/// Like [`generate_with`], but also returns the placed obstacles and the
/// clamped parameters (for previews, labels and tests).
pub fn generate_layout(params: &GenParams, tuning: &Tuning) -> Layout {
    generate::layout(params, tuning)
}

/// The params as the generator will actually use them after clamping.
pub fn normalize(params: &GenParams) -> NormalizedParams {
    NormalizedParams::new(params, &Tuning::default().sanitized())
}

/// Height of the topmost terrain surface at horizontal position `x`, if any
/// terrain spans it. At a vertical face the top of the face counts.
pub fn ground_height(course: &CourseSpec, x: f32) -> Option<f32> {
    if !x.is_finite() {
        return None;
    }
    let mut best: Option<f32> = None;
    for pl in &course.terrain {
        for w in pl.points.windows(2) {
            let (a, b) = (w[0], w[1]);
            let (lo, hi) = if a.x <= b.x { (a.x, b.x) } else { (b.x, a.x) };
            if !(x >= lo && x <= hi) {
                continue;
            }
            let y = if a.x == b.x {
                a.y.max(b.y)
            } else if x == a.x {
                a.y
            } else if x == b.x {
                b.y
            } else {
                a.y + (b.y - a.y) * ((x - a.x) / (b.x - a.x))
            };
            best = Some(match best {
                Some(v) => v.max(y),
                None => y,
            });
        }
    }
    best
}
