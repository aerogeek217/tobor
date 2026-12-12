//! One robot in one physics world for one episode. Everything here is
//! backend-independent; the world itself is `backend::World`.

use crate::backend;
use crate::blueprint::{CourseData, MotorKind, PartGeom, RobotData, SensorInfo, V2};
use crate::consts::*;
use crate::rng::{SplitMix64, hash3, mix64, unit_signed};
use crate::{CourseBlueprint, EpisodeOptions, RobotBlueprint};
use std::sync::Arc;
use tobor_model::{ANGULAR_SPEED_REF, EndReason, EpisodeResult, GOAL_DIST_SCALES, OBS_CLAMP};

const RAND_STREAM: u64 = 0x5EED_0F7A_B1E5;
const NOISE_STREAM: u64 = 0x0153_C0FF_EE00_D1CE;

/// One robot in its own physics world. Owns all of its state (`Send`), so
/// thousands can run concurrently without affecting each other.
///
/// Typical loop: [`Episode::observe`] → policy → [`Episode::step`], until
/// `step` returns `Some(reason)`. See [`crate::run_episode`].
pub struct Episode {
    robot: Arc<RobotData>,
    course: Arc<CourseData>,
    opts: EpisodeOptions,
    world: backend::World,

    /// Per joint: motor torque multiplier from randomization.
    torque_scale: Vec<f32>,
    /// Per joint: servo target angle (rad) or spin target speed (rad/s).
    target: Vec<f32>,

    noise_seed: u64,
    sensor_noise: f32,
    ticks: u64,
    steps: u64,
    end: Option<EndReason>,
    faulted: bool,
    reached: bool,
    start_goal_dist: f32,
    best_dist: f32,
    stall_ref_dist: f32,
    last_improve_tick: u64,
    effort_sum: f64,
    /// Running sums for the gait-quality measures of `EpisodeResult`
    /// (`posture`, `slip`, `action_change`); see the crate docs.
    posture_sum: f64,
    slip_sum: f64,
    action_change_sum: f64,
    prev_actions: Vec<f32>,
    /// Height of the core's centre above the robot's lowest point in the
    /// rest pose (> 0).
    rest_core_height: f32,
    /// Last finite transforms (`x, y, angle` per part) and core centre.
    transforms: Vec<f32>,
    /// Last finite moving-part transforms (`x, y, angle` per moving part).
    mover_transforms: Vec<f32>,
    core_pos: V2,
    oob_min: V2,
    oob_max: V2,
}

#[inline]
fn point_segment_distance(p: V2, a: V2, b: V2) -> f32 {
    let ab = b - a;
    let len2 = ab.dot(ab);
    let t = if len2 > 0.0 {
        ((p - a).dot(ab) / len2).clamp(0.0, 1.0)
    } else {
        0.0
    };
    p.distance(a + ab * t)
}

#[inline]
fn sanitize_fraction(v: f32) -> f32 {
    if v.is_finite() { v.clamp(0.0, 0.95) } else { 0.0 }
}

impl Episode {
    /// Builds the world: clones the robot prototype, places it in its rest
    /// pose at the course start, shares the course's terrain, and applies the
    /// seeded per-episode randomization.
    pub fn new(robot: &RobotBlueprint, course: &CourseBlueprint, opts: &EpisodeOptions) -> Episode {
        let r = &robot.data;
        let c = &course.data;
        let n_parts = r.parts.len();
        let n_joints = r.joint_infos.len();

        // Spawn: rest pose, bounding box centred on start.x, bottom of the
        // bounding box SPAWN_CLEARANCE above start.y.
        let offset = V2::new(
            c.start.x - 0.5 * (r.bounds.min.x + r.bounds.max.x),
            c.start.y + SPAWN_CLEARANCE - r.bounds.min.y,
        );

        // Randomization. Draws happen only for non-zero amounts, so with
        // `Randomization::NONE` the seed has no influence at all.
        let rz = opts.randomization;
        let fr = sanitize_fraction(rz.friction);
        let ms = sanitize_fraction(rz.motor_strength);
        let mut rng = SplitMix64::new(mix64(opts.seed ^ RAND_STREAM));
        let friction: Option<Vec<f32>> = (fr > 0.0).then(|| {
            r.parts
                .iter()
                .map(|p| (p.friction * (1.0 + fr * rng.signed())).max(0.0))
                .collect()
        });
        let mut torque_scale = vec![1.0f32; n_joints];
        if ms > 0.0 {
            for (k, j) in r.joint_infos.iter().enumerate() {
                if let MotorKind::Servo { .. } | MotorKind::Spin { .. } = j.motor {
                    torque_scale[k] = 1.0 + ms * rng.signed();
                }
            }
        }

        // Servos hold the rest pose (target 0) until the first action arrives.
        let target = vec![0.0f32; n_joints];
        let world = backend::World::new(r, c, offset, friction.as_deref(), &torque_scale, &target);

        let mut transforms = vec![0.0f32; 3 * n_parts];
        for i in 0..n_parts {
            transforms[3 * i] = offset.x;
            transforms[3 * i + 1] = offset.y;
        }
        let mut mover_transforms = vec![0.0f32; 3 * c.n_movers];
        world.write_mover_transforms(&mut mover_transforms);
        let core_pos = offset + part_center(&r.parts[r.core].geom);
        let start_goal_dist = c.start.distance(c.goal).max(1e-3);
        let best_dist = core_pos.distance(c.goal);

        let scale = r.scale;
        let margin_x = OOB_MARGIN_X + OOB_MARGIN_X_SCALES * scale;
        let oob_min = V2::new(
            c.bounds.min.x - margin_x,
            c.bounds.min.y - (OOB_MARGIN_BELOW + OOB_MARGIN_BELOW_SCALES * scale),
        );
        let oob_max = V2::new(
            c.bounds.max.x + margin_x,
            c.bounds.max.y + (OOB_MARGIN_ABOVE + OOB_MARGIN_ABOVE_SCALES * scale),
        );

        Episode {
            robot: robot.data.clone(),
            course: course.data.clone(),
            opts: *opts,
            world,
            torque_scale,
            target,
            noise_seed: mix64(opts.seed ^ NOISE_STREAM),
            sensor_noise: if rz.sensor_noise.is_finite() {
                rz.sensor_noise.clamp(0.0, 1.0)
            } else {
                0.0
            },
            ticks: 0,
            steps: 0,
            end: None,
            faulted: false,
            reached: false,
            start_goal_dist,
            best_dist,
            stall_ref_dist: best_dist,
            last_improve_tick: 0,
            effort_sum: 0.0,
            posture_sum: 0.0,
            slip_sum: 0.0,
            action_change_sum: 0.0,
            prev_actions: vec![0.0; r.n_outputs],
            rest_core_height: (part_center(&r.parts[r.core].geom).y - r.bounds.min.y).max(1e-3 * scale),
            transforms,
            mover_transforms,
            core_pos,
            oob_min,
            oob_max,
        }
    }

    /// Number of brain inputs (`layout.n_inputs()`).
    pub fn n_inputs(&self) -> usize {
        self.robot.n_inputs
    }

    /// Number of brain outputs (`layout.n_outputs()`).
    pub fn n_outputs(&self) -> usize {
        self.robot.n_outputs
    }

    /// Number of parts (`write_transforms` writes `3 × n_parts` floats).
    pub fn n_parts(&self) -> usize {
        self.robot.parts.len()
    }

    /// Number of the course's moving parts (`write_mover_transforms`
    /// writes `3 × n_movers` floats).
    pub fn n_movers(&self) -> usize {
        self.course.n_movers
    }

    /// True if the course runs mirrored (see [`CourseBlueprint::mirrored`]).
    pub fn mirrored(&self) -> bool {
        self.course.mirrored
    }

    /// Fills `obs` (length `n_inputs`) exactly as documented in
    /// `tobor_model::layout`. Idempotent: calling it twice in the same tick
    /// gives the same values (sensor noise is a pure function of seed, tick
    /// and input index).
    pub fn observe(&mut self, obs: &mut [f32]) {
        let r = &*self.robot;
        assert_eq!(obs.len(), r.n_inputs, "observation buffer has the wrong length");
        if self.faulted {
            obs.fill(0.0);
            return;
        }
        let w = &self.world;
        let mut k = 0;
        let mut push = |v: f32| {
            obs[k] = v;
            k += 1;
        };

        let (sin, cos) = w.sin_cos(r.core);
        push(sin);
        push(cos);
        push(w.angvel(r.core) / ANGULAR_SPEED_REF);
        let vref = tobor_model::speed_ref(r.scale);
        let v = w.linvel(r.core);
        push(v.x / vref);
        push(v.y / vref);

        let core_pos = w.transform_point(r.core, part_center(&r.parts[r.core].geom));
        let to_goal = self.course.goal - core_pos;
        let d = to_goal.length();
        let dir = if d > 1e-6 { to_goal * (1.0 / d) } else { V2::ZERO };
        push(dir.x);
        push(dir.y);
        push((d / (GOAL_DIST_SCALES * r.scale)).min(1.0));

        if r.clock_hz > 0.0 {
            let phase = std::f32::consts::TAU * r.clock_hz * self.time();
            push(phase.sin());
            push(phase.cos());
        }

        let angles = w.joint_angles();
        for (j, info) in r.joint_infos.iter().enumerate() {
            let ang = angles[j];
            let speed = (w.angvel(info.b) - w.angvel(info.a)) / ANGULAR_SPEED_REF;
            match info.limits {
                Some((lo, hi)) => {
                    let ang = if info.turns_freely { within_turns(ang, lo, hi) } else { ang };
                    push(tobor_model::AngleLimits { min: lo, max: hi }.normalize(ang));
                }
                None => {
                    push(ang.sin());
                    push(ang.cos());
                }
            }
            push(speed);
        }

        let touching = w.touching();
        for s in &r.sensors {
            match *s {
                SensorInfo::Range {
                    part,
                    origin,
                    dir,
                    range,
                } => {
                    let o = w.transform_point(part, origin);
                    let d = w.rotate_vector(part, dir);
                    let mut hit = self.course.terrain.cast_ray(o, d, range);
                    if self.course.n_movers > 0
                        && let Some(m) = w.cast_ray_movers(o, d, range)
                    {
                        hit = Some(hit.map_or(m, |t| t.min(m)));
                    }
                    push(match hit {
                        Some(toi) => 1.0 - toi / range,
                        None => 0.0,
                    });
                }
                SensorInfo::Contact { part } => {
                    push(if touching[part] { 1.0 } else { 0.0 });
                }
            }
        }
        debug_assert_eq!(k, obs.len());

        let noise = self.sensor_noise;
        for (i, o) in obs.iter_mut().enumerate() {
            let mut v = *o;
            if noise > 0.0 {
                v += noise * unit_signed(hash3(self.noise_seed, self.ticks, i as u64));
            }
            *o = if v.is_finite() {
                v.clamp(-OBS_CLAMP, OBS_CLAMP)
            } else {
                0.0
            };
        }
    }

    /// Applies `actions` (length `n_outputs`, each clamped to [−1, 1]; NaN
    /// counts as 0) and advances one control tick (`1 / TICK_HZ` seconds,
    /// [`PHYSICS_STEPS_PER_TICK`] physics steps). Returns the end reason once
    /// the episode has ended (and keeps returning it without simulating).
    pub fn step(&mut self, actions: &[f32]) -> Option<EndReason> {
        if self.end.is_some() || self.faulted {
            return self.end;
        }
        let r: &RobotData = &self.robot;
        assert_eq!(actions.len(), r.n_outputs, "action buffer has the wrong length");

        // Actions → motor targets, through the motor response lag (see
        // `MOTOR_RESPONSE_SECS`).
        let mut out = 0;
        for (k, j) in r.joint_infos.iter().enumerate() {
            match j.motor {
                MotorKind::Passive => {}
                MotorKind::Servo { .. } => {
                    let a = clamp_action(actions[out]);
                    out += 1;
                    let (lo, hi) = j.limits.unwrap_or((-1.0, 1.0));
                    // 0 = rest pose; see `AngleLimits::target`.
                    let want = tobor_model::AngleLimits { min: lo, max: hi }.target(a);
                    self.target[k] += MOTOR_RESPONSE_ALPHA * (want - self.target[k]);
                }
                MotorKind::Spin { max_speed, .. } => {
                    let a = clamp_action(actions[out]);
                    out += 1;
                    self.target[k] += MOTOR_RESPONSE_ALPHA * (a * max_speed - self.target[k]);
                }
            }
        }

        // The tick ends at `time()` after it: scheduled moving parts follow
        // that clock exactly.
        let t_end = ((self.ticks + 1) as f64 / TICK_HZ as f64) as f32;
        let tick = self.world.step(r, &self.target, &self.torque_scale, t_end);
        self.steps += tick.steps;
        self.ticks += 1;

        let nonfinite = tick.nonfinite || !self.world.is_finite();
        if nonfinite {
            if self.opts.terminate {
                self.end = Some(EndReason::OutOfBounds);
            } else {
                self.faulted = true;
            }
            return self.end;
        }
        let fell = tick.fell;

        // Record transforms and the core position.
        let w = &self.world;
        for i in 0..r.parts.len() {
            let (x, y, a) = w.transform(i);
            self.transforms[3 * i] = x;
            self.transforms[3 * i + 1] = y;
            self.transforms[3 * i + 2] = a;
        }
        if self.course.n_movers > 0 {
            w.write_mover_transforms(&mut self.mover_transforms);
        }
        self.core_pos = w.transform_point(r.core, part_center(&r.parts[r.core].geom));

        // Effort: see `EpisodeResult::effort` and the crate docs.
        if r.max_power > 0.0 {
            let drive = w.drive();
            let mut p = 0.0f32;
            for (k, j) in r.joint_infos.iter().enumerate() {
                if let MotorKind::Servo { max_torque, max_speed } | MotorKind::Spin { max_torque, max_speed } =
                    j.motor
                {
                    let ws = (w.angvel(j.b) - w.angvel(j.a)).abs();
                    p += max_torque * max_speed * drive[k] * (ws / max_speed).min(1.0);
                }
            }
            self.effort_sum += (p / r.max_power).clamp(0.0, 1.0) as f64;
        }

        // Gait quality: see `EpisodeResult::{posture, slip, action_change}`
        // and the crate docs.
        let (sin, cos) = w.sin_cos(r.core);
        let tilt = sin.atan2(cos).abs() / std::f32::consts::PI;
        let mut lowest = f32::INFINITY;
        for (i, p) in r.parts.iter().enumerate() {
            lowest = lowest.min(part_lowest_y(&p.geom, w, i));
        }
        let crouch = (1.0 - (self.core_pos.y - lowest) / self.rest_core_height).max(0.0);
        self.posture_sum += (tilt + crouch).clamp(0.0, 1.0) as f64;
        let touching = w.touching();
        let mut slip = 0.0f32;
        let movers = self.course.n_movers > 0;
        for (i, p) in r.parts.iter().enumerate() {
            if touching[i] {
                slip += contact_slip_speed(&p.geom, w, i, movers);
            }
        }
        // Metres skated this tick.
        self.slip_sum += (slip / TICK_HZ) as f64;
        if self.ticks > 1 && !actions.is_empty() {
            let mut d = 0.0f32;
            for (a, p) in actions.iter().zip(&self.prev_actions) {
                d += (clamp_action(*a) - p).abs();
            }
            self.action_change_sum += (0.5 * d / actions.len() as f32).clamp(0.0, 1.0) as f64;
        }
        for (p, a) in self.prev_actions.iter_mut().zip(actions) {
            *p = clamp_action(*a);
        }

        // Goal and progress.
        let goal = self.course.goal;
        let d = self.core_pos.distance(goal);
        if d < self.best_dist {
            self.best_dist = d;
        }
        if self.stall_ref_dist - d >= STALL_MIN_GAIN_SCALES * r.scale {
            self.stall_ref_dist = d;
            self.last_improve_tick = self.ticks;
        }
        if !self.reached {
            let gr = self.course.goal_radius;
            for (i, p) in r.parts.iter().enumerate() {
                if part_distance(&p.geom, w, i, goal) <= gr {
                    self.reached = true;
                    break;
                }
            }
        }

        if !self.opts.terminate {
            return None;
        }
        let t = self.time();
        let reason = if self.reached {
            Some(EndReason::Reached)
        } else if fell {
            Some(EndReason::Fell)
        } else if self.out_of_bounds() {
            Some(EndReason::OutOfBounds)
        } else if t - (self.last_improve_tick as f32 / TICK_HZ).max(STALL_GRACE_SECS) >= STALL_SECS - 1e-4 {
            Some(EndReason::Stalled)
        } else if t >= self.opts.max_secs - 1e-4 || self.opts.max_secs.is_nan() {
            Some(EndReason::TimeUp)
        } else {
            None
        };
        self.end = reason;
        reason
    }

    /// The end reason, once the episode has ended. Always `None` when
    /// `opts.terminate` is false.
    pub fn ended(&self) -> Option<EndReason> {
        self.end
    }

    /// True while the core part is outside the course's out-of-bounds box
    /// (the test behind [`EndReason::OutOfBounds`]). Unlike [`Self::ended`]
    /// this also works when `opts.terminate` is false, so a playground can
    /// respawn a robot that drove or fell off the world.
    pub fn out_of_bounds(&self) -> bool {
        self.core_pos.x < self.oob_min.x
            || self.core_pos.y < self.oob_min.y
            || self.core_pos.x > self.oob_max.x
            || self.core_pos.y > self.oob_max.y
    }

    /// True if the simulation became non-finite in playground mode
    /// (`terminate == false`). The world is then frozen: `step` does nothing,
    /// `observe` returns zeros and transforms stay at the last finite state.
    /// Start a new episode to reset.
    pub fn faulted(&self) -> bool {
        self.faulted
    }

    /// True once any part has come within `goal_radius` of the goal.
    pub fn reached(&self) -> bool {
        self.reached
    }

    /// Best progress so far, 0..=1 (exactly 1 once reached).
    pub fn progress(&self) -> f32 {
        if self.reached {
            1.0
        } else {
            (1.0 - self.best_dist / self.start_goal_dist).clamp(0.0, 1.0)
        }
    }

    /// The outcome so far. While the episode is still running (or in
    /// playground mode) `end` is reported as `TimeUp`, as if time ran out now.
    pub fn result(&self) -> EpisodeResult {
        EpisodeResult {
            end: self.end.unwrap_or(EndReason::TimeUp),
            reached: self.reached,
            progress: self.progress(),
            secs: self.time(),
            effort: if self.ticks > 0 {
                ((self.effort_sum / self.ticks as f64) as f32).clamp(0.0, 1.0)
            } else {
                0.0
            },
            final_x: self.core_pos.x,
            final_y: self.core_pos.y,
            posture: self.mean_per_tick(self.posture_sum),
            slip: {
                let travelled = (self.start_goal_dist - self.best_dist).max(self.robot.scale);
                ((self.slip_sum / travelled as f64) as f32).clamp(0.0, 1.0)
            },
            action_change: if self.ticks > 1 {
                ((self.action_change_sum / (self.ticks - 1) as f64) as f32).clamp(0.0, 1.0)
            } else {
                0.0
            },
        }
    }

    fn mean_per_tick(&self, sum: f64) -> f32 {
        if self.ticks > 0 {
            ((sum / self.ticks as f64) as f32).clamp(0.0, 1.0)
        } else {
            0.0
        }
    }

    /// Writes `x, y, angle` for every part (`RobotSpec::parts` order) into
    /// `out[..3 * n_parts]`, in the canonical frame: the world position of
    /// the part's design-space origin and its rotation from rest, so a
    /// design-space point `p` of that part is at `(x, y) + rotate(p, angle)`.
    pub fn write_transforms(&self, out: &mut [f32]) {
        out[..self.transforms.len()].copy_from_slice(&self.transforms);
    }

    /// Writes `x, y, angle` for every moving part (`CourseSpec::movers`
    /// order) into `out[..3 * n_movers]`, in the canonical frame: a point
    /// `p` of the part as drawn in the canonical course (mirrored for a
    /// leftward course) is at `(x, y) + rotate(p, angle)`, so a part that
    /// has not moved reads `0, 0, 0` (the convention of the trajectory
    /// format). Sliding and turning parts read exactly
    /// `MovingPart::scheduled_transform(time())`.
    pub fn write_mover_transforms(&self, out: &mut [f32]) {
        out[..self.mover_transforms.len()].copy_from_slice(&self.mover_transforms);
    }

    /// Writes one trajectory robot-frame without extras: the part
    /// transforms then the moving-part transforms (`3 × (n_parts +
    /// n_movers)` floats).
    pub fn write_frame(&self, out: &mut [f32]) {
        let n = self.transforms.len();
        out[..n].copy_from_slice(&self.transforms);
        out[n..n + self.mover_transforms.len()].copy_from_slice(&self.mover_transforms);
    }

    /// Simulated seconds elapsed (`ticks / TICK_HZ`).
    pub fn time(&self) -> f32 {
        (self.ticks as f64 / TICK_HZ as f64) as f32
    }

    /// Control ticks taken so far.
    pub fn ticks(&self) -> u64 {
        self.ticks
    }

    /// Physics steps taken so far (`ticks × PHYSICS_STEPS_PER_TICK`, unless
    /// a tick was cut short by a non-finite state). What a step is depends on
    /// the backend; see the crate docs.
    pub fn physics_steps(&self) -> u64 {
        self.steps
    }

    /// Core centre of mass, canonical frame (last finite value).
    pub fn core_position(&self) -> tobor_model::Vec2 {
        self.core_pos
    }

    /// Unwrapped joint angles (rad from rest), `RobotSpec::joints` order.
    pub fn joint_angles(&self) -> &[f32] {
        self.world.joint_angles()
    }

    /// Per part: touching terrain at the end of the last tick.
    pub fn part_contacts(&self) -> &[bool] {
        self.world.touching()
    }

    /// Torque multiplier applied to each joint's motor by randomization
    /// (`RobotSpec::joints` order; 1 for passive joints).
    pub fn motor_strength_scales(&self) -> &[f32] {
        &self.torque_scale
    }

    /// The running sums behind `EpisodeResult::{effort, posture, slip,
    /// action_change}` so far. Read before and after a [`Self::step`], their
    /// difference is what that one tick added, which a learner can use as
    /// per-tick feedback. Reading them changes nothing.
    pub fn running_sums(&self) -> RunningSums {
        RunningSums {
            effort: self.effort_sum,
            posture: self.posture_sum,
            skated: self.slip_sum,
            action_change: self.action_change_sum,
        }
    }

    /// Distance from the start to the goal, metres (at least 1 mm): what
    /// [`Self::progress`] is a fraction of.
    pub fn start_goal_distance(&self) -> f32 {
        self.start_goal_dist
    }
}

/// See [`Episode::running_sums`]. Each is a sum over the ticks taken so far.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct RunningSums {
    /// Per tick: motor power as a fraction of the robot's maximum, 0..=1
    /// (`EpisodeResult::effort` is this ÷ ticks).
    pub effort: f64,
    /// Per tick: `min(1, |θ| / π + crouch)` (`EpisodeResult::posture` is this
    /// ÷ ticks).
    pub posture: f64,
    /// Metres that touching parts slid along the ground
    /// (`EpisodeResult::slip` is this ÷ the distance progressed).
    pub skated: f64,
    /// Per tick from the second on: `min(1, mean |a(t) − a(t−1)| / 2)`
    /// (`EpisodeResult::action_change` is this ÷ (ticks − 1)).
    pub action_change: f64,
}

/// Per-tick blend factor of the motor command lag:
/// `1 − exp(−1 / (TICK_HZ · MOTOR_RESPONSE_SECS))`.
const MOTOR_RESPONSE_ALPHA: f32 = {
    // exp(−x) by its series (const fn has no `exp`); x = 1/3 at the
    // defaults, where 8 terms are exact to f32 precision.
    let x = 1.0 / (TICK_HZ * MOTOR_RESPONSE_SECS);
    let mut term = 1.0f32;
    let mut sum = 1.0f32;
    let mut n = 1;
    while n < 12 {
        term *= -x / n as f32;
        sum += term;
        n += 1;
    }
    1.0 - sum
};

#[inline]
/// `angle` less whole turns so that it lies within `lo..=hi`, limits that
/// span a full turn or more; unchanged if it already does.
fn within_turns(angle: f32, lo: f32, hi: f32) -> f32 {
    const TAU: f32 = std::f32::consts::TAU;
    if angle > hi {
        angle - TAU * ((angle - hi) / TAU).ceil()
    } else if angle < lo {
        angle + TAU * ((lo - angle) / TAU).ceil()
    } else {
        angle
    }
}

fn clamp_action(a: f32) -> f32 {
    if a.is_finite() { a.clamp(-1.0, 1.0) } else { 0.0 }
}

/// Centre (= centre of mass) of a part, body-local.
#[inline]
pub(crate) fn part_center(g: &PartGeom) -> V2 {
    match *g {
        PartGeom::Capsule { a, b, .. } => (a + b) * 0.5,
        PartGeom::Circle { c, .. } => c,
    }
}

/// Horizontal speed (m/s) of the material point of part `i` that is lowest
/// in the world: the bottom of its lower capsule end cap, or of the circle.
/// On level ground that is the contact point, so this is how fast a touching
/// part slides (0 for a planted foot or a rolling wheel). With `movers`, it
/// is measured against the surface the part stands on: the moving part's
/// velocity there is subtracted (a foot riding a platform does not slip).
#[inline]
fn contact_slip_speed(g: &PartGeom, w: &backend::World, i: usize, movers: bool) -> f32 {
    let (s, c) = w.sin_cos(i);
    // World y of a body-local point, relative to the body origin.
    let wy = |p: V2| s * p.x + c * p.y;
    let (end, r) = match *g {
        PartGeom::Capsule { a, b, r } => (if wy(a) <= wy(b) { a } else { b }, r),
        PartGeom::Circle { c, r } => (c, r),
    };
    let com = w.transform_point(i, part_center(g));
    let contact = w.transform_point(i, end) - V2::new(0.0, r);
    let v = w.linvel(i);
    let omega = w.angvel(i);
    // v + ω × (p − com); only the x component is needed.
    let vx = v.x - omega * (contact.y - com.y);
    if movers { (vx - w.ground_velocity(i).x).abs() } else { vx.abs() }
}

/// World y of the lowest point of part `i`.
#[inline]
fn part_lowest_y(g: &PartGeom, w: &backend::World, i: usize) -> f32 {
    match *g {
        PartGeom::Capsule { a, b, r } => w.transform_point(i, a).y.min(w.transform_point(i, b).y) - r,
        PartGeom::Circle { c, r } => w.transform_point(i, c).y - r,
    }
}

/// Distance from `p` to the surface of part `i` (0 inside).
#[inline]
fn part_distance(g: &PartGeom, w: &backend::World, i: usize, p: V2) -> f32 {
    match *g {
        PartGeom::Capsule { a, b, r } => {
            (point_segment_distance(p, w.transform_point(i, a), w.transform_point(i, b)) - r).max(0.0)
        }
        PartGeom::Circle { c, r } => (p.distance(w.transform_point(i, c)) - r).max(0.0),
    }
}
