//! Gait analysis: replays a brain on courses and measures *how* it moves
//! (posture, flight, foot slip, stride rhythm, jerkiness, joint-limit use),
//! not just whether it arrives. Also draws a self-contained HTML/SVG
//! filmstrip of the poses. Used by `tobor-train gait`.
//!
//! Everything is measured from what the simulator reports every control tick
//! (part transforms, contact flags, joint angles, the applied actions), so it
//! works the same on either physics backend and for any robot.

use crate::rollout::Worker;
use std::fmt::Write as _;
use tobor_brain::Mlp;
use tobor_model::{
    AngleLimits, BrainSnapshot, CourseSpec, EpisodeResult, MoverShape, PartShape, RobotSpec, TERRAIN_HALF_THICKNESS,
    Vec2,
    speed_ref,
};
use tobor_sim::{CourseBlueprint, Episode, EpisodeOptions, RobotBlueprint, TICK_HZ};

/// A contact point moving horizontally faster than this fraction of
/// [`tobor_model::speed_ref`] counts as slipping (biped ≈ 0.12 m/s).
pub const SLIP_SPEED_FRAC: f32 = 0.015;
/// A limited joint within this fraction of its range from a limit counts as
/// "at the limit".
pub const NEAR_LIMIT_FRAC: f32 = 0.05;
/// A part must have been off the ground for this many ticks before a new
/// contact counts as a touchdown (debounces chatter).
const TOUCHDOWN_DEBOUNCE_TICKS: u32 = 3;
/// Parts touching the ground in at least this fraction of ticks are "feet"
/// for stride frequency.
const FOOT_CONTACT_FRAC: f32 = 0.08;

/// Raw per-episode accumulators; several episodes merge by summation.
#[derive(Debug, Clone, Default)]
pub struct GaitAccum {
    pub episodes: u32,
    pub reached: u32,
    pub progress_sum: f64,
    pub ticks: u64,
    pub secs: f64,
    /// Horizontal core displacement, metres (canonical frame).
    pub dx: f64,
    pub tilt_abs_sum: f64,
    pub tilt_peak: f32,
    /// Per-episode tilt range (5th–95th percentile), summed.
    pub tilt_range_sum: f64,
    pub tilt_rate_sq_sum: f64,
    pub height_ratio_sum: f64,
    pub height_ticks: u64,
    pub vy_sq_sum: f64,
    pub vy_sum: f64,
    pub flight_ticks: u64,
    pub contact_part_ticks: u64,
    pub slip_part_ticks: u64,
    pub slip_speed_sum: f64,
    pub touchdowns: u64,
    /// Σ over feet of seconds observed (foot-seconds).
    pub foot_secs: f64,
    /// Per episode with at least one foot: min ÷ max of the feet's duty
    /// factors (fraction of ticks on the ground), summed; and that count.
    pub duty_balance_sum: f64,
    pub duty_episodes: u32,
    pub rock_crossings: u64,
    pub action_change_sum: f64,
    pub action_samples: u64,
    pub saturated_samples: u64,
    pub limit_ticks: u64,
    pub limit_samples: u64,
    pub effort_sum: f64,
}

/// Derived gait metrics (see [`GaitAccum::summary`]).
#[derive(Debug, Clone, Copy, Default)]
pub struct GaitSummary {
    pub episodes: u32,
    pub completion: f32,
    pub progress: f32,
    /// Mean horizontal speed, m/s, and the same ÷ `speed_ref(scale)`.
    pub speed: f32,
    pub speed_rel: f32,
    /// Core rotation from its rest pose, degrees: mean |θ|, peak |θ|, mean
    /// per-episode 5–95 % range, RMS angular velocity (deg/s).
    pub tilt_mean_deg: f32,
    pub tilt_peak_deg: f32,
    pub tilt_range_deg: f32,
    pub tilt_rate_rms_deg: f32,
    /// Core height above the ground below it ÷ the same at rest.
    pub height_ratio: f32,
    /// Std of the core's vertical velocity, m/s.
    pub bounce: f32,
    /// Fraction of ticks with no part touching the ground.
    pub flight: f32,
    /// Fraction of part-contact ticks whose contact point slides faster than
    /// [`SLIP_SPEED_FRAC`]` × speed_ref`, and the mean contact-point speed.
    pub slip: f32,
    pub slip_speed: f32,
    /// Touchdowns per second per foot.
    pub stride_hz: f32,
    /// Least ÷ most time any foot spends on the ground (1 = every foot
    /// bears weight equally, as in walking or trotting; near 0 = one foot
    /// stays planted or drags while another taps, as in a scoot).
    pub duty_balance: f32,
    /// Core pitch oscillation frequency (mean-crossings / 2 per second).
    pub rock_hz: f32,
    /// Mean |Δaction| per tick (actions in [−1, 1]).
    pub jerk: f32,
    /// Fraction of action samples with |a| > 0.95.
    pub saturated: f32,
    /// Fraction of (limited joint, tick) samples within
    /// [`NEAR_LIMIT_FRAC`] of a limit.
    pub at_limit: f32,
    pub effort: f32,
}

impl GaitAccum {
    pub fn merge(&mut self, o: &GaitAccum) {
        self.episodes += o.episodes;
        self.reached += o.reached;
        self.progress_sum += o.progress_sum;
        self.ticks += o.ticks;
        self.secs += o.secs;
        self.dx += o.dx;
        self.tilt_abs_sum += o.tilt_abs_sum;
        self.tilt_peak = self.tilt_peak.max(o.tilt_peak);
        self.tilt_range_sum += o.tilt_range_sum;
        self.tilt_rate_sq_sum += o.tilt_rate_sq_sum;
        self.height_ratio_sum += o.height_ratio_sum;
        self.height_ticks += o.height_ticks;
        self.vy_sq_sum += o.vy_sq_sum;
        self.vy_sum += o.vy_sum;
        self.flight_ticks += o.flight_ticks;
        self.contact_part_ticks += o.contact_part_ticks;
        self.slip_part_ticks += o.slip_part_ticks;
        self.slip_speed_sum += o.slip_speed_sum;
        self.touchdowns += o.touchdowns;
        self.foot_secs += o.foot_secs;
        self.duty_balance_sum += o.duty_balance_sum;
        self.duty_episodes += o.duty_episodes;
        self.rock_crossings += o.rock_crossings;
        self.action_change_sum += o.action_change_sum;
        self.action_samples += o.action_samples;
        self.saturated_samples += o.saturated_samples;
        self.limit_ticks += o.limit_ticks;
        self.limit_samples += o.limit_samples;
        self.effort_sum += o.effort_sum;
    }

    pub fn summary(&self, scale: f32) -> GaitSummary {
        let div = |a: f64, b: f64| if b > 0.0 { (a / b) as f32 } else { 0.0 };
        let t = self.ticks as f64;
        let n = self.episodes as f64;
        let deg = 180.0 / std::f32::consts::PI;
        let vy_mean = div(self.vy_sum, t) as f64;
        let speed = div(self.dx, self.secs);
        GaitSummary {
            episodes: self.episodes,
            completion: div(self.reached as f64, n),
            progress: div(self.progress_sum, n),
            speed,
            speed_rel: speed / speed_ref(scale),
            tilt_mean_deg: div(self.tilt_abs_sum, t) * deg,
            tilt_peak_deg: self.tilt_peak * deg,
            tilt_range_deg: div(self.tilt_range_sum, n) * deg,
            tilt_rate_rms_deg: div(self.tilt_rate_sq_sum, t).sqrt() * deg,
            height_ratio: div(self.height_ratio_sum, self.height_ticks as f64),
            bounce: (div(self.vy_sq_sum, t) as f64 - vy_mean * vy_mean).max(0.0).sqrt() as f32,
            flight: div(self.flight_ticks as f64, t),
            slip: div(self.slip_part_ticks as f64, self.contact_part_ticks as f64),
            slip_speed: div(self.slip_speed_sum, self.contact_part_ticks as f64),
            stride_hz: div(self.touchdowns as f64, self.foot_secs),
            duty_balance: div(self.duty_balance_sum, self.duty_episodes as f64),
            rock_hz: div(self.rock_crossings as f64 * 0.5, self.secs),
            jerk: div(self.action_change_sum, self.action_samples as f64),
            saturated: div(self.saturated_samples as f64, self.action_samples as f64),
            at_limit: div(self.limit_ticks as f64, self.limit_samples as f64),
            effort: div(self.effort_sum, n),
        }
    }
}

/// One recorded episode: transforms per frame (`3 × n_parts` floats, frame 0
/// = spawn) plus per-frame contact flags, core tilt and the result.
#[derive(Debug, Clone)]
pub struct GaitTrace {
    pub n_parts: usize,
    pub transforms: Vec<f32>,
    /// The course's moving parts: `x, y, angle` per moving part per frame
    /// (`frames × 3 × course.movers.len()`), in the convention of the
    /// trajectory format (applied to the part as drawn in `course`).
    pub mover_transforms: Vec<f32>,
    /// `frames × n_parts`.
    pub contacts: Vec<bool>,
    pub tilt: Vec<f32>,
    pub result: EpisodeResult,
    /// The course in the canonical frame the transforms are in.
    pub course: CourseSpec,
}

impl GaitTrace {
    pub fn frames(&self) -> usize {
        self.transforms.len() / (3 * self.n_parts).max(1)
    }
}

/// Design-space point of `shape` that is lowest in the world for a part
/// rotated by `angle`: the bottom of the lower capsule end cap, or of the
/// circle.
fn lowest_local_point(shape: &PartShape, angle: f32) -> Vec2 {
    let (s, c) = angle.sin_cos();
    // World "down" expressed in the body frame: R(−angle)·(0, −1).
    let down = Vec2::new(-s, -c);
    let rot_y = |p: Vec2| s * p.x + c * p.y;
    match *shape {
        PartShape::Capsule { a, b, radius } => {
            let e = if rot_y(a) <= rot_y(b) { a } else { b };
            Vec2::new(e.x + down.x * radius, e.y + down.y * radius)
        }
        PartShape::Circle { center, radius } => {
            Vec2::new(center.x + down.x * radius, center.y + down.y * radius)
        }
    }
}

#[inline]
fn apply(t: &[f32], p: Vec2) -> Vec2 {
    let (s, c) = t[2].sin_cos();
    Vec2::new(t[0] + c * p.x - s * p.y, t[1] + s * p.x + c * p.y)
}

fn wrap(a: f32) -> f32 {
    let tau = std::f32::consts::TAU;
    let mut x = (a + std::f32::consts::PI).rem_euclid(tau) - std::f32::consts::PI;
    if !x.is_finite() {
        x = 0.0;
    }
    x
}

/// Replays `brain` on one course without randomization and measures its gait.
pub fn analyze(
    robot: &RobotSpec,
    robot_bp: &RobotBlueprint,
    brain: &BrainSnapshot,
    course_bp: &CourseBlueprint,
    max_secs: f32,
) -> (GaitAccum, GaitTrace) {
    let (mlp, params) = Mlp::from_snapshot(brain).expect("brain matches its own spec");
    let mut worker = Worker::new(&mlp);
    worker.params.copy_from_slice(&params);
    worker.load(0);
    let opts = EpisodeOptions {
        seed: 0,
        randomization: tobor_model::Randomization::NONE,
        max_secs,
        terminate: true,
    };
    let canon = if course_bp.mirrored() {
        course_bp.spec().mirrored()
    } else {
        course_bp.spec().clone()
    };
    let n_parts = robot.parts.len();
    let core = robot.part_index(robot.core).unwrap_or(0);
    let core_center = robot.parts[core].shape.center();
    let bounds = robot.bounds();
    let rest_height = (core_center.y - bounds.min.y).max(1e-3);
    // The episode's reference scale (the design's, for a tuned body).
    let scale = robot_bp.scale();
    let slip_thr = SLIP_SPEED_FRAC * speed_ref(scale);
    let limits: Vec<Option<AngleLimits>> = robot.joints.iter().map(|j| j.limits).collect();

    let mut ep = Episode::new(robot_bp, course_bp, &opts);
    let mut obs = vec![0.0f32; ep.n_inputs()];
    let mut act = vec![0.0f32; ep.n_outputs()];
    let mut prev_act = vec![0.0f32; ep.n_outputs()];
    let mut tf = vec![0.0f32; 3 * n_parts];
    ep.write_transforms(&mut tf);
    let mut mtf = vec![0.0f32; 3 * ep.n_movers()];
    ep.write_mover_transforms(&mut mtf);
    let start_x = apply(&tf[3 * core..3 * core + 3], core_center).x;

    let mut acc = GaitAccum {
        episodes: 1,
        tilt_peak: 0.0,
        ..Default::default()
    };
    let mut trace = GaitTrace {
        n_parts,
        transforms: tf.clone(),
        mover_transforms: mtf.clone(),
        contacts: vec![false; n_parts],
        tilt: vec![0.0],
        result: ep.result(),
        course: canon.clone(),
    };
    let mut part_ticks = vec![0u64; n_parts];
    let mut part_touchdowns = vec![0u64; n_parts];
    let mut off_ticks = vec![u32::MAX; n_parts];
    let mut was_touching = vec![false; n_parts];
    let mut tilts: Vec<f32> = Vec::new();
    let mut prev_tf = tf.clone();
    let mut prev_tilt = 0.0f32;
    let mut prev_core_y = apply(&tf[3 * core..3 * core + 3], core_center).y;
    let policy = &mut worker.policy;
    let dt = 1.0 / TICK_HZ;

    loop {
        ep.observe(&mut obs);
        act.fill(0.0);
        policy.act(&obs, &mut act);
        for a in act.iter_mut() {
            *a = if a.is_finite() { a.clamp(-1.0, 1.0) } else { 0.0 };
        }
        let end = ep.step(&act);
        let tick0 = ep.ticks() == 1;
        ep.write_transforms(&mut tf);
        ep.write_mover_transforms(&mut mtf);
        let contacts = ep.part_contacts();

        // Actions.
        // Change is counted from the second tick; saturation over the same
        // samples.
        if !tick0 {
            for (a, p) in act.iter().zip(&prev_act) {
                acc.action_change_sum += (a - p).abs() as f64;
                acc.action_samples += 1;
                if a.abs() > 0.95 {
                    acc.saturated_samples += 1;
                }
            }
        }
        prev_act.copy_from_slice(&act);

        // Core.
        let tilt = wrap(tf[3 * core + 2]);
        acc.tilt_abs_sum += tilt.abs() as f64;
        acc.tilt_peak = acc.tilt_peak.max(tilt.abs());
        let rate = wrap(tilt - prev_tilt) / dt;
        acc.tilt_rate_sq_sum += (rate * rate) as f64;
        prev_tilt = tilt;
        tilts.push(tilt);
        let cp = apply(&tf[3 * core..3 * core + 3], core_center);
        let vy = (cp.y - prev_core_y) / dt;
        prev_core_y = cp.y;
        acc.vy_sum += vy as f64;
        acc.vy_sq_sum += (vy * vy) as f64;
        if let Some(g) = tobor_terrain::ground_height(&canon, cp.x) {
            acc.height_ratio_sum += ((cp.y - g) / rest_height) as f64;
            acc.height_ticks += 1;
        }

        // Contacts and slip.
        let mut any = false;
        for i in 0..n_parts {
            let touching = contacts[i];
            if touching {
                any = true;
                part_ticks[i] += 1;
                acc.contact_part_ticks += 1;
                let local = lowest_local_point(&robot.parts[i].shape, tf[3 * i + 2]);
                let now = apply(&tf[3 * i..3 * i + 3], local);
                let before = apply(&prev_tf[3 * i..3 * i + 3], local);
                let v = (now.x - before.x).abs() / dt;
                acc.slip_speed_sum += v as f64;
                if v > slip_thr {
                    acc.slip_part_ticks += 1;
                }
                if !was_touching[i] && off_ticks[i] >= TOUCHDOWN_DEBOUNCE_TICKS {
                    part_touchdowns[i] += 1;
                }
                off_ticks[i] = 0;
            } else {
                off_ticks[i] = off_ticks[i].saturating_add(1);
            }
            was_touching[i] = touching;
        }
        if !any {
            acc.flight_ticks += 1;
        }

        // Joint limits.
        for (j, l) in limits.iter().enumerate() {
            if let Some(l) = l {
                acc.limit_samples += 1;
                if l.normalize(ep.joint_angles()[j]).abs() >= 1.0 - NEAR_LIMIT_FRAC {
                    acc.limit_ticks += 1;
                }
            }
        }

        trace.transforms.extend_from_slice(&tf);
        trace.mover_transforms.extend_from_slice(&mtf);
        trace.contacts.extend_from_slice(contacts);
        trace.tilt.push(tilt);
        prev_tf.copy_from_slice(&tf);
        acc.ticks += 1;
        if end.is_some() || ep.faulted() {
            break;
        }
    }

    let result = ep.result();
    trace.result = result;
    acc.reached = result.reached as u32;
    acc.progress_sum = result.progress as f64;
    acc.secs = result.secs as f64;
    acc.effort_sum = result.effort as f64;
    acc.dx = (apply(&tf[3 * core..3 * core + 3], core_center).x - start_x) as f64;

    // Tilt range and rocking frequency.
    if !tilts.is_empty() {
        let mut s = tilts.clone();
        s.sort_by(f32::total_cmp);
        let q = |f: f32| s[((s.len() - 1) as f32 * f).round() as usize];
        acc.tilt_range_sum = (q(0.95) - q(0.05)) as f64;
        let mean = tilts.iter().sum::<f32>() / tilts.len() as f32;
        // Mean crossings with a small hysteresis band.
        let band = 0.02f32;
        let mut side = 0i8;
        for &t in &tilts {
            let d = t - mean;
            let ns = if d > band {
                1
            } else if d < -band {
                -1
            } else {
                side
            };
            if side != 0 && ns != side {
                acc.rock_crossings += 1;
            }
            side = ns;
        }
    }
    // Feet: parts on the ground often enough.
    let mut duty_min = f32::INFINITY;
    let mut duty_max = 0.0f32;
    for i in 0..n_parts {
        if i == core {
            continue;
        }
        let duty = if acc.ticks > 0 { part_ticks[i] as f32 / acc.ticks as f32 } else { 0.0 };
        if duty >= FOOT_CONTACT_FRAC {
            acc.touchdowns += part_touchdowns[i];
            acc.foot_secs += acc.secs;
            duty_min = duty_min.min(duty);
            duty_max = duty_max.max(duty);
        }
    }
    if duty_max > 0.0 {
        acc.duty_balance_sum = (duty_min / duty_max) as f64;
        acc.duty_episodes = 1;
    }
    (acc, trace)
}

/// One header line and one data line per labelled summary.
pub fn table(rows: &[(String, GaitSummary)]) -> String {
    let mut s = String::new();
    let _ = writeln!(
        s,
        "{:<22} {:>3} {:>6} {:>6} {:>6} {:>5} | {:>6} {:>6} {:>6} {:>7} | {:>6} {:>6} | {:>6} {:>6} {:>6} | {:>6} {:>5} {:>6} | {:>6} {:>6} {:>6} {:>6}",
        "set", "n", "done", "prog", "m/s", "v/vr", "tilt", "peak", "range", "rate", "height", "bounce", "flight", "slip", "slipv",
        "strHz", "duty", "rockHz", "jerk", "sat", "limit", "effort"
    );
    for (name, g) in rows {
        let _ = writeln!(
            s,
            "{:<22} {:>3} {:>5.0}% {:>6.3} {:>6.2} {:>5.2} | {:>5.1}° {:>5.1}° {:>5.1}° {:>6.0}° | {:>6.2} {:>6.2} | {:>5.1}% {:>5.1}% {:>6.3} | {:>6.2} {:>5.2} {:>6.2} | {:>6.3} {:>5.1}% {:>5.1}% {:>6.3}",
            name,
            g.episodes,
            100.0 * g.completion,
            g.progress,
            g.speed,
            g.speed_rel,
            g.tilt_mean_deg,
            g.tilt_peak_deg,
            g.tilt_range_deg,
            g.tilt_rate_rms_deg,
            g.height_ratio,
            g.bounce,
            100.0 * g.flight,
            100.0 * g.slip,
            g.slip_speed,
            g.stride_hz,
            g.duty_balance,
            g.rock_hz,
            g.jerk,
            100.0 * g.saturated,
            100.0 * g.at_limit,
            g.effort,
        );
    }
    s
}

/// A text gait diagram of `secs` seconds from `from` seconds: one row per
/// part that touches the ground (`#` = on the ground, `.` = in the air, one
/// character per two ticks) plus a row of the core tilt sign (`+` leaning
/// back, `-` leaning forward, `0` within 5°).
pub fn ascii_diagram(robot: &RobotSpec, tr: &GaitTrace, from: f32, secs: f32) -> String {
    let frames = tr.frames();
    let f0 = ((from * TICK_HZ) as usize).min(frames.saturating_sub(1));
    let f1 = (f0 + (secs * TICK_HZ) as usize).min(frames);
    let mut out = String::new();
    for i in 0..tr.n_parts {
        if !(0..frames).any(|f| tr.contacts[f * tr.n_parts + i]) {
            continue;
        }
        let _ = write!(out, "part {:>3} ", robot.parts[i].id);
        for f in (f0..f1).step_by(2) {
            out.push(if tr.contacts[f * tr.n_parts + i] { '#' } else { '.' });
        }
        out.push('\n');
    }
    out.push_str("tilt     ");
    for f in (f0..f1).step_by(2) {
        let t = tr.tilt[f].to_degrees();
        out.push(if t > 5.0 { '+' } else if t < -5.0 { '-' } else { '0' });
    }
    out.push('\n');
    out
}

// ---------------------------------------------------------------------------
// Filmstrip
// ---------------------------------------------------------------------------

/// One filmstrip section: a recorded episode with a caption.
pub struct FilmRow<'a> {
    pub title: String,
    pub trace: &'a GaitTrace,
    pub summary: GaitSummary,
}

const PART_COLORS: [&str; 6] = ["#3b6fb6", "#d0703c", "#4f9a5a", "#9a5fb0", "#c4a33a", "#4aa3a8"];

fn esc(s: &str) -> String {
    s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;")
}

/// SVG elements for one pose. `map` turns world coordinates into SVG pixels;
/// `k` is pixels per metre.
fn pose_svg(
    out: &mut String,
    robot: &RobotSpec,
    tf: &[f32],
    map: &dyn Fn(Vec2) -> (f32, f32),
    k: f32,
    opacity: f32,
    core: usize,
) {
    let _ = write!(out, "<g opacity=\"{opacity:.2}\">");
    // Draw the core last so it sits on top.
    let order: Vec<usize> = (0..robot.parts.len()).filter(|&i| i != core).chain([core]).collect();
    for i in order {
        let p = &robot.parts[i];
        let t = &tf[3 * i..3 * i + 3];
        let col = if i == core { "#333a44" } else { PART_COLORS[i % PART_COLORS.len()] };
        match p.shape {
            PartShape::Capsule { a, b, radius } => {
                let (x1, y1) = map(apply(t, a));
                let (x2, y2) = map(apply(t, b));
                let _ = write!(
                    out,
                    "<line x1=\"{x1:.1}\" y1=\"{y1:.1}\" x2=\"{x2:.1}\" y2=\"{y2:.1}\" stroke=\"{col}\" stroke-width=\"{:.1}\" stroke-linecap=\"round\"/>",
                    (2.0 * radius * k).max(1.0)
                );
            }
            PartShape::Circle { center, radius } => {
                let (cx, cy) = map(apply(t, center));
                let (sx, sy) = map(apply(t, Vec2::new(center.x + radius, center.y)));
                let _ = write!(
                    out,
                    "<circle cx=\"{cx:.1}\" cy=\"{cy:.1}\" r=\"{:.1}\" fill=\"{col}\" fill-opacity=\"0.35\" stroke=\"{col}\" stroke-width=\"1.5\"/><line x1=\"{cx:.1}\" y1=\"{cy:.1}\" x2=\"{sx:.1}\" y2=\"{sy:.1}\" stroke=\"{col}\" stroke-width=\"1.5\"/>",
                    radius * k
                );
            }
        }
    }
    out.push_str("</g>");
}

/// A self-contained `<svg>` of `robot` in its rest pose, `px` pixels
/// square, with a ground line under it (the drawing of the filmstrip).
pub fn robot_svg(robot: &RobotSpec, px: f32) -> String {
    let (mut lo, mut hi) = (Vec2::new(f32::INFINITY, f32::INFINITY), Vec2::new(f32::NEG_INFINITY, f32::NEG_INFINITY));
    for p in &robot.parts {
        let (a, b, r) = match p.shape {
            PartShape::Capsule { a, b, radius } => (a, b, radius),
            PartShape::Circle { center, radius } => (center, center, radius),
        };
        lo = Vec2::new(lo.x.min(a.x.min(b.x) - r), lo.y.min(a.y.min(b.y) - r));
        hi = Vec2::new(hi.x.max(a.x.max(b.x) + r), hi.y.max(a.y.max(b.y) + r));
    }
    let span = (hi.x - lo.x).max(hi.y - lo.y).max(1e-3);
    let margin = 0.08 * px;
    let k = (px - 2.0 * margin) / span;
    let cx = 0.5 * (lo.x + hi.x);
    let map = move |p: Vec2| (0.5 * px + (p.x - cx) * k, px - margin - (p.y - lo.y) * k);
    let core = robot.parts.iter().position(|p| p.id == robot.core).unwrap_or(0);
    let tf = vec![0.0f32; 3 * robot.parts.len()];
    let mut out = format!("<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{px:.0}\" height=\"{px:.0}\" viewBox=\"0 0 {px:.0} {px:.0}\">");
    let gy = px - margin;
    let _ = write!(out, "<line x1=\"0\" y1=\"{gy:.1}\" x2=\"{px:.0}\" y2=\"{gy:.1}\" stroke=\"#999\" stroke-width=\"1\"/>");
    pose_svg(&mut out, robot, &tf, &map, k, 1.0, core);
    out.push_str("</svg>");
    out
}

/// SVG elements for the course's moving parts at one frame (`tf` = `x, y,
/// angle` per moving part).
fn movers_svg(out: &mut String, course: &CourseSpec, tf: &[f32], map: &dyn Fn(Vec2) -> (f32, f32), k: f32, opacity: f32) {
    const COL: &str = "#b08a3c";
    let _ = write!(out, "<g opacity=\"{opacity:.2}\">");
    for (m, t) in course.movers.iter().zip(tf.as_chunks::<3>().0) {
        match m.shape {
            MoverShape::Capsule { a, b, radius } => {
                let (x1, y1) = map(apply(t, a));
                let (x2, y2) = map(apply(t, b));
                let _ = write!(
                    out,
                    "<line x1=\"{x1:.1}\" y1=\"{y1:.1}\" x2=\"{x2:.1}\" y2=\"{y2:.1}\" stroke=\"{COL}\" stroke-width=\"{:.1}\" stroke-linecap=\"round\"/>",
                    (2.0 * radius * k).max(1.0)
                );
            }
            MoverShape::Circle { center, radius } => {
                let (cx, cy) = map(apply(t, center));
                let (sx, sy) = map(apply(t, Vec2::new(center.x + radius, center.y)));
                let _ = write!(
                    out,
                    "<circle cx=\"{cx:.1}\" cy=\"{cy:.1}\" r=\"{:.1}\" fill=\"{COL}\" fill-opacity=\"0.3\" stroke=\"{COL}\" stroke-width=\"1.5\"/><line x1=\"{cx:.1}\" y1=\"{cy:.1}\" x2=\"{sx:.1}\" y2=\"{sy:.1}\" stroke=\"{COL}\" stroke-width=\"1.5\"/>",
                    radius * k
                );
            }
            MoverShape::Box { .. } => {
                // The outline before rounding, as a closed path.
                let pts: Vec<String> = m
                    .shape
                    .corners()
                    .unwrap_or_default()
                    .iter()
                    .map(|&c| {
                        let (x, y) = map(apply(t, c));
                        format!("{x:.1},{y:.1}")
                    })
                    .collect();
                let _ = write!(
                    out,
                    "<polygon points=\"{}\" fill=\"{COL}\" fill-opacity=\"0.3\" stroke=\"{COL}\" stroke-width=\"1.5\" stroke-linejoin=\"round\"/>",
                    pts.join(" ")
                );
            }
        }
    }
    out.push_str("</g>");
}

fn terrain_svg(out: &mut String, course: &CourseSpec, map: &dyn Fn(Vec2) -> (f32, f32), k: f32) {
    for pl in &course.terrain {
        let pts: Vec<String> = pl
            .points
            .iter()
            .map(|&p| {
                let (x, y) = map(p);
                format!("{x:.1},{y:.1}")
            })
            .collect();
        let _ = write!(
            out,
            "<polyline points=\"{}\" fill=\"none\" stroke=\"#8a7f6f\" stroke-width=\"{:.1}\" stroke-linejoin=\"round\" stroke-linecap=\"round\"/>",
            pts.join(" "),
            (2.0 * TERRAIN_HALF_THICKNESS * k).max(1.0)
        );
    }
}

/// A self-contained HTML page: for each row a track view (every
/// `every_frames` frames at true positions, later poses darker, time labels),
/// a "strip" of one gait window with each pose re-centred on the core, and a
/// contact diagram with the core tilt trace.
pub fn filmstrip_html(title: &str, robot: &RobotSpec, rows: &[FilmRow], every_frames: usize) -> String {
    let core = robot.part_index(robot.core).unwrap_or(0);
    let scale = robot.scale();
    let mut h = String::new();
    let _ = write!(
        h,
        "<!doctype html><html><head><meta charset=\"utf-8\"><meta name=\"viewport\" content=\"width=device-width, initial-scale=1\"><title>{}</title><style>
:root{{--bg:#fbfaf7;--fg:#222;--muted:#666;--card:#fff;--line:#ddd}}
@media (prefers-color-scheme: dark){{:root{{--bg:#1c1d20;--fg:#e8e8e8;--muted:#aaa;--card:#26282c;--line:#3a3c40}}}}
body{{background:var(--bg);color:var(--fg);font:14px/1.4 system-ui,sans-serif;margin:16px}}
section{{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:12px;margin:0 0 18px}}
.scroll{{overflow-x:auto}} .m{{color:var(--muted);font-size:12px}} h1{{font-size:18px}} h2{{font-size:15px;margin:0 0 4px}}
svg text{{fill:var(--muted);font-size:10px}}
</style></head><body><h1>{}</h1>",
        esc(title),
        esc(title)
    );
    let sr = speed_ref(scale);
    for row in rows {
        let tr = row.trace;
        let g = &row.summary;
        let frames = tr.frames();
        let _ = write!(
            h,
            "<section><h2>{}</h2><div class=\"m\">{} after {:.1} s, progress {:.2} · {:.2} m/s ({:.2} speed_ref) · tilt mean {:.0}° peak {:.0}° range {:.0}° · height {:.2} · flight {:.0}% · slip {:.0}% · stride {:.2} Hz · duty balance {:.2} · rock {:.2} Hz · jerk {:.3} · at limit {:.0}% · speed_ref {:.2} m/s</div>",
            esc(&row.title),
            format!("{:?}", tr.result.end).to_lowercase(),
            tr.result.secs,
            tr.result.progress,
            g.speed,
            g.speed_rel,
            g.tilt_mean_deg,
            g.tilt_peak_deg,
            g.tilt_range_deg,
            g.height_ratio,
            100.0 * g.flight,
            100.0 * g.slip,
            g.stride_hz,
            g.duty_balance,
            g.rock_hz,
            g.jerk,
            100.0 * g.at_limit,
            sr
        );

        // ---- track view ----
        let mut minx = f32::INFINITY;
        let mut maxx = f32::NEG_INFINITY;
        let mut miny = f32::INFINITY;
        let mut maxy = f32::NEG_INFINITY;
        for f in 0..frames {
            let base = 3 * tr.n_parts * f;
            for i in 0..tr.n_parts {
                let x = tr.transforms[base + 3 * i];
                let y = tr.transforms[base + 3 * i + 1];
                minx = minx.min(x);
                maxx = maxx.max(x);
                miny = miny.min(y);
                maxy = maxy.max(y);
            }
        }
        let rb = robot.bounds();
        let pad = scale * 0.6;
        let x0 = minx + rb.min.x.min(0.0) - pad;
        let x1 = maxx + rb.max.x.max(0.0) + pad;
        // Include the terrain under the path.
        for pl in &tr.course.terrain {
            for p in &pl.points {
                if p.x >= x0 && p.x <= x1 {
                    miny = miny.min(p.y);
                }
            }
        }
        let y0 = miny.max(maxy - 6.0 * scale) - 0.3 * scale;
        let y1 = maxy + rb.max.y.max(0.0) + 0.3 * scale;
        let k = (90.0 / scale).clamp(20.0, 400.0);
        let w = (x1 - x0) * k;
        let hh = (y1 - y0) * k + 16.0;
        let map = |p: Vec2| ((p.x - x0) * k, (y1 - p.y) * k);
        let _ = write!(h, "<div class=\"scroll\"><svg width=\"{w:.0}\" height=\"{hh:.0}\" viewBox=\"0 0 {w:.0} {hh:.0}\">");
        terrain_svg(&mut h, &tr.course, &map, k);
        let (gx, gy) = map(tr.course.goal);
        let _ = write!(h, "<line x1=\"{gx:.1}\" y1=\"{gy:.1}\" x2=\"{gx:.1}\" y2=\"{:.1}\" stroke=\"#c33\" stroke-width=\"2\"/>", gy - 0.8 * scale * k);
        let step = every_frames.max(1);
        let nm = 3 * tr.course.movers.len();
        let mut f = 0;
        let mut last_label = f32::NEG_INFINITY;
        while f < frames {
            let tf = &tr.transforms[3 * tr.n_parts * f..3 * tr.n_parts * (f + 1)];
            let op = 0.25 + 0.6 * (f as f32 / frames.max(1) as f32);
            // Moving parts where they were at this frame, under the pose.
            if nm > 0 && tr.mover_transforms.len() >= nm * (f + 1) {
                movers_svg(&mut h, &tr.course, &tr.mover_transforms[nm * f..nm * (f + 1)], &map, k, 0.6 * op);
            }
            pose_svg(&mut h, robot, tf, &map, k, op, core);
            let cpos = apply(&tf[3 * core..3 * core + 3], robot.parts[core].shape.center());
            let (tx, _) = map(cpos);
            if tx - last_label >= 40.0 {
                last_label = tx;
                let _ = write!(h, "<text x=\"{tx:.0}\" y=\"{:.0}\" text-anchor=\"middle\">{:.2}s</text>", hh - 3.0, f as f32 / TICK_HZ);
            }
            f += step;
        }
        h.push_str("</svg></div>");

        // ---- strip: a 1.5 s window from 3 s (or the start), re-centred ----
        let win_start = ((3.0 * TICK_HZ) as usize).min(frames.saturating_sub((1.5 * TICK_HZ) as usize));
        let win_end = (win_start + (1.5 * TICK_HZ) as usize).min(frames);
        let strip_step = 5;
        let n_poses = (win_end - win_start).div_ceil(strip_step);
        let cell = (rb.width().max(0.5 * scale) + 0.5 * scale) * k * 0.8;
        let sw = cell * n_poses as f32 + 20.0;
        let sh = (rb.height() + 0.5 * scale) * k * 0.8 + 18.0;
        let ks = k * 0.8;
        let _ = write!(h, "<div class=\"m\">Gait window, every {strip_step} frames, each pose centred on the core:</div><div class=\"scroll\"><svg width=\"{sw:.0}\" height=\"{sh:.0}\">");
        for (n, f) in (win_start..win_end).step_by(strip_step).enumerate() {
            let tf = &tr.transforms[3 * tr.n_parts * f..3 * tr.n_parts * (f + 1)];
            let cpos = apply(&tf[3 * core..3 * core + 3], robot.parts[core].shape.center());
            let g0 = tobor_terrain::ground_height(&tr.course, cpos.x).unwrap_or(cpos.y - (robot.parts[core].shape.center().y - rb.min.y));
            let cx = 10.0 + cell * (n as f32 + 0.5);
            let base_y = sh - 16.0;
            let map = |p: Vec2| (cx + (p.x - cpos.x) * ks, base_y - (p.y - g0) * ks);
            let _ = write!(h, "<line x1=\"{:.1}\" y1=\"{base_y:.1}\" x2=\"{:.1}\" y2=\"{base_y:.1}\" stroke=\"#8a7f6f\" stroke-width=\"1\"/>", cx - cell * 0.45, cx + cell * 0.45);
            pose_svg(&mut h, robot, tf, &map, ks, 1.0, core);
            let _ = write!(h, "<text x=\"{cx:.0}\" y=\"{:.0}\" text-anchor=\"middle\">{:.2}</text>", sh - 3.0, f as f32 / TICK_HZ);
        }
        h.push_str("</svg></div>");

        // ---- contact diagram + tilt ----
        let parts_on: Vec<usize> = (0..tr.n_parts)
            .filter(|&i| (0..frames).any(|f| tr.contacts[f * tr.n_parts + i]))
            .collect();
        let px_per_frame = 2.0f32;
        let dw = frames as f32 * px_per_frame + 60.0;
        let lane = 9.0;
        let th = 60.0;
        let dh = parts_on.len() as f32 * lane + th + 24.0;
        let _ = write!(h, "<div class=\"m\">Ground contact per part (bars) and core tilt (line, ±90°):</div><div class=\"scroll\"><svg width=\"{dw:.0}\" height=\"{dh:.0}\">");
        for (lane_i, &i) in parts_on.iter().enumerate() {
            let y = 4.0 + lane_i as f32 * lane;
            let col = if i == core { "#333a44" } else { PART_COLORS[i % PART_COLORS.len()] };
            let _ = write!(h, "<text x=\"0\" y=\"{:.0}\">part {}</text>", y + 7.0, robot.parts[i].id);
            let mut f = 0;
            while f < frames {
                if tr.contacts[f * tr.n_parts + i] {
                    let s = f;
                    while f < frames && tr.contacts[f * tr.n_parts + i] {
                        f += 1;
                    }
                    let _ = write!(h, "<rect x=\"{:.1}\" y=\"{y:.1}\" width=\"{:.1}\" height=\"{:.1}\" fill=\"{col}\"/>", 50.0 + s as f32 * px_per_frame, (f - s) as f32 * px_per_frame, lane - 2.0);
                } else {
                    f += 1;
                }
            }
        }
        let ty = 8.0 + parts_on.len() as f32 * lane + th / 2.0;
        let _ = write!(h, "<line x1=\"50\" y1=\"{ty:.1}\" x2=\"{:.1}\" y2=\"{ty:.1}\" stroke=\"#aaa\" stroke-width=\"0.5\"/>", dw - 10.0);
        let pts: Vec<String> = tr
            .tilt
            .iter()
            .enumerate()
            .map(|(f, &t)| format!("{:.1},{:.1}", 50.0 + f as f32 * px_per_frame, ty - t / std::f32::consts::FRAC_PI_2 * th / 2.0))
            .collect();
        let _ = write!(h, "<polyline points=\"{}\" fill=\"none\" stroke=\"#c33\" stroke-width=\"1\"/>", pts.join(" "));
        let mut s = 0;
        while (s as f32) < frames as f32 / TICK_HZ {
            let x = 50.0 + s as f32 * TICK_HZ * px_per_frame;
            let _ = write!(h, "<text x=\"{x:.0}\" y=\"{:.0}\">{s}s</text>", dh - 2.0);
            s += 1;
        }
        h.push_str("</svg></div></section>");
    }
    h.push_str("</body></html>");
    h
}
