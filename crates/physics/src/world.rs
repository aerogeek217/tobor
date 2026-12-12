//! One robot in one world: state, motors, the soft-step solver and queries.
//! The course's moving parts, when there are any, live in [`movers`].

mod movers;

use crate::collide::{CandBuf, collide_body};
use crate::math::{Rot, Vec2, clampf, cross_sv, max0, point_segment, wrap_angle};
use crate::model::RobotModel;
use crate::movers::MoverSet;
use crate::terrain::Terrain;
use crate::{MAX_BODIES, MAX_CONTACTS, MAX_JOINTS};
use movers::{GROUND, MOVER_BASE, MoverWorld};
pub use movers::{WEDGE_COS, WEDGE_WEIGHTS};
use std::sync::Arc;

/// A joint motor command. All values are sanitised when set (non-finite →
/// 0, torques and speeds made non-negative). Motors are implicit velocity
/// constraints whose impulse per sub-step is capped at
/// `max_torque × sub-step`, so the torque cap is exact and stiff motors are
/// stable; the velocity target of `Servo` and `Spin` is recomputed from the
/// current joint angle at the start of every sub-step.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub enum Motor {
    /// No motor (a passive spring/damper from the model still applies).
    #[default]
    Off,
    /// Track a relative angular velocity (rad/s).
    Velocity { speed: f32, max_torque: f32 },
    /// Position servo: velocity target `clamp(gain · (target − angle),
    /// ±max_speed)`.
    Servo {
        target: f32,
        gain: f32,
        max_speed: f32,
        max_torque: f32,
    },
    /// Wheel drive: tracks `speed` plus a position hold on the integral of
    /// `speed`, kept within `window` rad of the actual angle, so a commanded
    /// speed is held without slip and a zero command holds the joint still.
    /// Velocity target `clamp(speed + gain · (ref − angle), ±max_speed)`.
    Spin {
        speed: f32,
        gain: f32,
        window: f32,
        max_speed: f32,
        max_torque: f32,
    },
}

/// Motor command values are limited to ±this (torques to [0, this]): far
/// beyond any real robot (`tobor_model::MAX_TORQUE` is 2·10⁴), small enough
/// that impulse products stay finite.
pub const MAX_COMMAND: f32 = 1.0e6;
/// Longest accepted step, seconds.
pub const MAX_DT: f32 = 0.1;

#[inline]
fn fin(v: f32) -> f32 {
    if v.is_finite() { v.clamp(-MAX_COMMAND, MAX_COMMAND) } else { 0.0 }
}

#[inline]
fn nonneg(v: f32) -> f32 {
    if v.is_finite() { v.clamp(0.0, MAX_COMMAND) } else { 0.0 }
}

impl Motor {
    fn sanitized(self) -> Motor {
        match self {
            Motor::Off => Motor::Off,
            Motor::Velocity { speed, max_torque } => Motor::Velocity {
                speed: fin(speed),
                max_torque: nonneg(max_torque),
            },
            Motor::Servo {
                target,
                gain,
                max_speed,
                max_torque,
            } => Motor::Servo {
                target: fin(target),
                gain: nonneg(gain),
                max_speed: nonneg(max_speed),
                max_torque: nonneg(max_torque),
            },
            Motor::Spin {
                speed,
                gain,
                window,
                max_speed,
                max_torque,
            } => Motor::Spin {
                speed: fin(speed),
                gain: nonneg(gain),
                window: nonneg(window),
                max_speed: nonneg(max_speed),
                max_torque: nonneg(max_torque),
            },
        }
    }
}

/// Velocity state, 16 bytes so the solver loads and stores it whole.
#[derive(Clone, Copy, Debug, Default)]
#[repr(C, align(16))]
struct Vel {
    v: Vec2,
    w: f32,
    _pad: f32,
}

/// Motion since the start of the current step (identity between steps).
#[derive(Clone, Copy, Debug, Default)]
#[repr(C, align(16))]
struct Delta {
    dp: Vec2,
    dq: Rot,
}

/// Centre of mass and rotation at the start of the current step (= the
/// current pose between steps).
#[derive(Clone, Copy, Debug, Default)]
#[repr(C, align(16))]
struct Pose {
    c: Vec2,
    q: Rot,
}

#[derive(Clone, Copy, Debug, Default)]
struct InvMass {
    m: f32,
    i: f32,
}

#[derive(Clone, Copy, Debug, Default)]
struct JointDyn {
    // Prepared per step.
    ra0: Vec2,
    /// Current anchors (`ra0`, `rb0` rotated by the bodies' delta rotations),
    /// refreshed once per sub-step after the position update.
    ra: Vec2,
    rb: Vec2,
    rb0: Vec2,
    dc: Vec2,
    axial_mass: f32,
    /// Inverse of the point constraint's 2×2 effective mass matrix:
    /// `[i11, i12, i22]`. From the step-start anchors, except for a far
    /// anchor ([`crate::model::far_anchor`]), where it follows the current
    /// ones.
    kinv: [f32; 3],
    spring_bias_rate: f32,
    spring_mass_scale: f32,
    spring_impulse_scale: f32,
    // Accumulated impulses (warm-started across sub-steps and steps).
    lin: Vec2,
    spring: f32,
    motor: f32,
    lower: f32,
    upper: f32,
    // State.
    angle: f32,
    v_cmd: f32,
    max_impulse: f32,
    spin_ref: f32,
}

#[derive(Clone, Copy, Debug, Default)]
struct Contact {
    /// Anchor (point on the body's core) relative to the centre of mass,
    /// world frame, at the start of the step.
    r0: Vec2,
    n: Vec2,
    sep: f32,
    key: u32,
    body: u32,
    // Prepared per step. The lever arm `r` (centre of mass to the contact
    // point on the surface) enters only through `r×n`, `r×t` and their
    // products with the inverse inertia.
    rxn: f32,
    rxt: f32,
    wn: f32,
    wt: f32,
    sep_adj: f32,
    /// `r0·n` and `r0×n`, so the separation update is `dq.c·rn.0 + dq.s·rn.1`.
    rn0: (f32, f32),
    normal_mass: f32,
    tangent_mass: f32,
    friction: f32,
    // Accumulated impulses.
    ni: f32,
    ti: f32,
}

#[derive(Clone, Copy, Debug, Default)]
struct CacheEntry {
    body: u32,
    key: u32,
    ni: f32,
    ti: f32,
}

/// A contact as seen from outside (diagnostics and tests).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ContactInfo {
    pub body: usize,
    /// World point on the body's surface (at the last collision pass).
    pub point: Vec2,
    /// Unit normal from the terrain towards the body.
    pub normal: Vec2,
    /// Separation at the last collision pass (negative = overlap).
    pub separation: f32,
    /// Accumulated normal impulse of the last sub-step, N·s.
    pub normal_impulse: f32,
}

/// One side of a contact between bodies.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BodyRef {
    /// Robot body `i`.
    Robot(usize),
    /// Moving part `k`.
    Mover(usize),
    Terrain,
}

/// A contact between two bodies (diagnostics and tests).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PairContactInfo {
    pub a: BodyRef,
    pub b: BodyRef,
    /// World point on `a`'s surface (at the last collision pass).
    pub point: Vec2,
    /// Unit normal from `b` towards `a`.
    pub normal: Vec2,
    pub separation: f32,
    /// Accumulated normal impulse of the last sub-step, N·s.
    pub normal_impulse: f32,
}

fn body_ref(id: usize) -> BodyRef {
    if id < MOVER_BASE {
        BodyRef::Robot(id)
    } else if id < GROUND {
        BodyRef::Mover(id - MOVER_BASE)
    } else {
        BodyRef::Terrain
    }
}

#[derive(Clone, Copy)]
struct Soft {
    bias_rate: f32,
    mass_scale: f32,
    impulse_scale: f32,
}

/// Box2D v3's soft constraint coefficients for stiffness `hertz`, damping
/// ratio `zeta` and time step `h`.
fn make_soft(hertz: f32, zeta: f32, h: f32) -> Soft {
    if hertz <= 0.0 {
        return Soft {
            bias_rate: 0.0,
            mass_scale: 1.0,
            impulse_scale: 0.0,
        };
    }
    let omega = 2.0 * std::f32::consts::PI * hertz;
    let a1 = 2.0 * zeta + h * omega;
    let a2 = h * omega * a1;
    let a3 = 1.0 / (1.0 + a2);
    Soft {
        bias_rate: omega / a1,
        mass_scale: a2 * a3,
        impulse_scale: a3,
    }
}

#[derive(Clone)]
struct State {
    nb: usize,
    nj: usize,
    nc: usize,
    vel: [Vel; MAX_BODIES],
    delta: [Delta; MAX_BODIES],
    pose: [Pose; MAX_BODIES],
    inv: [InvMass; MAX_BODIES],
    friction: [f32; MAX_BODIES],
    /// Per body: start of its contacts in `contacts` (`nb + 1` entries).
    cstart: [u16; MAX_BODIES + 1],
    /// Joint state and motors in solver order (`RobotModel::hot`); public
    /// joint `j` is at `model.slot[j]`.
    joints: [JointDyn; MAX_JOINTS],
    motors: [Motor; MAX_JOINTS],
    contacts: [Contact; MAX_CONTACTS],
    /// Scratch for warm-start matching (kept here to avoid re-initialising
    /// it every step).
    cache: [CacheEntry; MAX_CONTACTS],
    touching: u32,
    /// Contacts must be regenerated before the next solve (fresh world or
    /// teleported bodies).
    stale: bool,
    /// Sub-step length of the last step (for rescaling warm-start impulses).
    last_h: f32,
    steps: u64,
}

/// One robot against static terrain and, optionally, a course's moving
/// parts ([`World::with_movers`]). Self-contained (`Send`, `Clone`); no heap
/// allocation after construction and none per step.
///
/// Conventions:
/// - Body `i` is the model's body `i`. Its *origin* is the body's
///   design-space origin, its *angle* the rotation from the rest pose, so a
///   design-space point `p` of that body is at `origin + rotate(p, angle)`.
///   This is exactly the protocol's per-part transform.
/// - Velocities are those of the centre of mass (`linear_velocity`) and the
///   body's angular velocity, like Rapier's `linvel`/`angvel`.
/// - Joint angles are unwrapped (they count full turns), 0 at rest.
/// - Mover `k` (the set's `k`-th) has the same kind of transform: its
///   origin is the course origin, so a mover that has not moved reads
///   `(0, 0), 0`.
#[derive(Clone)]
pub struct World {
    model: Arc<RobotModel>,
    terrain: Arc<Terrain>,
    st: State,
    /// Moving parts (`None` without any: the robot-only code path, exactly
    /// as before movers existed).
    mv: Option<Box<MoverWorld>>,
    /// Simulated time, seconds (what scheduled movers follow).
    time: f64,
}

impl std::fmt::Debug for World {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("World")
            .field("bodies", &self.st.nb)
            .field("joints", &self.st.nj)
            .field("contacts", &self.st.nc)
            .field("steps", &self.st.steps)
            .finish()
    }
}

impl World {
    /// A world with the robot in its rest pose, translated by `offset`
    /// (every body origin at `offset`, rotation 0), at rest, motors off.
    pub fn new(model: &Arc<RobotModel>, terrain: &Arc<Terrain>, offset: Vec2) -> World {
        let m = &**model;
        let mut st = State {
            nb: m.bodies.len(),
            nj: m.joints.len(),
            nc: 0,
            vel: [Vel::default(); MAX_BODIES],
            delta: [Delta::default(); MAX_BODIES],
            pose: [Pose::default(); MAX_BODIES],
            inv: [InvMass::default(); MAX_BODIES],
            friction: [0.0; MAX_BODIES],
            cstart: [0; MAX_BODIES + 1],
            joints: [JointDyn::default(); MAX_JOINTS],
            motors: [Motor::Off; MAX_JOINTS],
            contacts: [Contact::default(); MAX_CONTACTS],
            cache: [CacheEntry::default(); MAX_CONTACTS],
            touching: 0,
            stale: true,
            last_h: 0.0,
            steps: 0,
        };
        init_state(m, &mut st, offset);
        World {
            model: model.clone(),
            terrain: terrain.clone(),
            st,
            mv: None,
            time: 0.0,
        }
    }

    /// Like [`World::new`], plus the course's moving parts as drawn, at
    /// time 0. An empty set gives exactly [`World::new`].
    pub fn with_movers(model: &Arc<RobotModel>, terrain: &Arc<Terrain>, movers: &Arc<MoverSet>, offset: Vec2) -> World {
        let mut w = World::new(model, terrain, offset);
        if !movers.is_empty() {
            w.mv = Some(Box::new(MoverWorld::new(movers)));
        }
        w
    }

    /// Resets this world in place to the rest pose at `offset` (same model
    /// and terrain, movers as drawn at time 0): like [`World::new`] without
    /// moving the struct.
    pub fn reset(&mut self, offset: Vec2) {
        init_state(&self.model, &mut self.st, offset);
        if let Some(mv) = self.mv.as_deref_mut() {
            mv.reset();
        }
        self.time = 0.0;
    }

    pub fn model(&self) -> &Arc<RobotModel> {
        &self.model
    }

    pub fn terrain(&self) -> &Arc<Terrain> {
        &self.terrain
    }

    pub fn body_count(&self) -> usize {
        self.st.nb
    }

    pub fn joint_count(&self) -> usize {
        self.st.nj
    }

    /// Steps taken so far.
    pub fn steps(&self) -> u64 {
        self.st.steps
    }

    /// Advances the world by `dt` seconds: one collision pass (if needed),
    /// then `settings.substeps` solver sub-steps, then a collision pass on
    /// the final positions (which refreshes [`World::touching`] and the
    /// contacts the next step starts from). A `dt` outside `(0, MAX_DT]`
    /// (including NaN) does nothing.
    ///
    /// Simulated time advances by `dt`; scheduled movers end the step at
    /// their schedule for the new time (see [`World::step_to`]).
    pub fn step(&mut self, dt: f32) {
        if !(dt > 0.0 && dt <= MAX_DT) {
            return;
        }
        let t = self.time + dt as f64;
        self.step_impl::<false>(dt, t as f32, &mut [0; 8]);
        self.time = t;
    }

    /// Like [`World::step`], but simulated time becomes `t_end` (the
    /// caller's clock): scheduled movers end the step exactly where their
    /// schedule puts them at `t_end`. Use it when the caller defines time
    /// itself (for example as ticks / rate), so scheduled movers match that
    /// definition bit for bit.
    pub fn step_to(&mut self, dt: f32, t_end: f32) {
        if !(dt > 0.0 && dt <= MAX_DT) {
            return;
        }
        self.step_impl::<false>(dt, t_end, &mut [0; 8]);
        self.time = t_end as f64;
    }

    /// Simulated seconds (the sum of step lengths, or the last `t_end`).
    pub fn time(&self) -> f64 {
        self.time
    }

    /// `prof`: [collide, prepare, integrate (velocities + contact warm start,
    /// positions), motors + joint warm start, solve joints, solve contacts,
    /// finalize, -]. Diagnostics only.
    #[doc(hidden)]
    pub fn step_profiled(&mut self, dt: f32, prof: &mut [u64; 8]) {
        if !(dt > 0.0 && dt <= MAX_DT) {
            return;
        }
        let t = self.time + dt as f64;
        self.step_impl::<true>(dt, t as f32, prof);
        self.time = t;
    }

    #[inline(always)]
    fn step_impl<const PROF: bool>(&mut self, dt: f32, t_end: f32, prof: &mut [u64; 8]) {
        #[inline(always)]
        fn tsc<const P: bool>() -> u64 {
            #[cfg(target_arch = "x86_64")]
            if P {
                return unsafe { std::arch::x86_64::_rdtsc() };
            }
            0
        }
        if !(dt > 0.0 && dt <= MAX_DT) {
            return;
        }
        let mut t_last = tsc::<PROF>();
        let mut lap = |k: usize, prof: &mut [u64; 8]| {
            if PROF {
                let now = tsc::<PROF>();
                prof[k] += now - t_last;
                t_last = now;
            }
        };
        let m = &*self.model;
        let t = &*self.terrain;
        let st = &mut self.st;
        let mut mv = self.mv.as_deref_mut();
        if let Some(mv) = mv.as_deref_mut() {
            mv.begin_step(dt, t_end);
        }
        if st.stale {
            collide(m, t, st, dt);
            if let Some(mv) = mv.as_deref_mut() {
                collide_movers(mv, m, t, st, dt);
            }
        }
        let n = m.settings.substeps.max(1);
        let h = dt / n as f32;
        let inv_h = 1.0 / h;
        let s = &m.settings;
        let contact_soft = make_soft(s.contact_hertz.min(0.25 * inv_h), s.contact_damping_ratio, h);
        let joint_soft = make_soft(s.joint_hertz.min(0.5 * inv_h), s.joint_damping_ratio, h);
        let limit_soft = make_soft(s.limit_hertz.min(0.5 * inv_h), s.limit_damping_ratio, h);
        let gravity = s.gravity;
        lap(0, prof);

        if let Some(mv) = mv.as_deref_mut() {
            let ratio = if st.last_h > 0.0 { h / st.last_h } else { 1.0 };
            mv.prepare(m, st, h, ratio);
        }
        prepare(m, t, st, h);
        lap(1, prof);
        for _ in 0..n {
            integrate_velocities_and_warm_contacts(m, st, h, gravity);
            if let Some(mv) = mv.as_deref_mut() {
                mv.integrate_velocities_and_warm(st, s, h);
            }
            lap(2, prof);
            update_motors_and_warm_joints(m, st, h);
            lap(3, prof);
            solve_joints::<true>(m, st, inv_h, joint_soft, limit_soft);
            lap(4, prof);
            solve_contacts::<true>(st, inv_h, contact_soft, s.contact_push_speed);
            if let Some(mv) = mv.as_deref_mut() {
                mv.solve_pins::<true>(inv_h, joint_soft, limit_soft);
                mv.solve_pairs::<true>(st, inv_h, contact_soft, s.contact_push_speed);
            }
            lap(5, prof);
            integrate_positions(m, st, h);
            if let Some(mv) = mv.as_deref_mut() {
                mv.integrate_positions(s, h);
            }
            lap(2, prof);
            solve_joints::<false>(m, st, inv_h, joint_soft, limit_soft);
            lap(4, prof);
            solve_contacts::<false>(st, inv_h, contact_soft, s.contact_push_speed);
            if let Some(mv) = mv.as_deref_mut() {
                mv.solve_pins::<false>(inv_h, joint_soft, limit_soft);
                mv.solve_pairs::<false>(st, inv_h, contact_soft, s.contact_push_speed);
            }
            lap(5, prof);
        }
        finalize(m, st);
        if let Some(mv) = mv.as_deref_mut() {
            mv.finalize(s);
        }
        lap(6, prof);
        collide(m, t, st, dt);
        if let Some(mv) = mv {
            collide_movers(mv, m, t, st, dt);
        }
        lap(0, prof);
        st.last_h = h;
        st.steps += 1;
    }

    // ----------------------------------------------------------------- motors

    /// Sets joint `j`'s motor (sanitised). Switching a joint into `Spin`
    /// from another mode starts its hold reference at the current angle.
    pub fn set_motor(&mut self, j: usize, motor: Motor) {
        let m = motor.sanitized();
        let k = self.model.slot[j];
        let prev = self.st.motors[k];
        if matches!(m, Motor::Spin { .. }) && !matches!(prev, Motor::Spin { .. }) {
            self.st.joints[k].spin_ref = self.st.joints[k].angle;
        }
        self.st.motors[k] = m;
    }

    pub fn motor(&self, j: usize) -> Motor {
        self.st.motors[self.model.slot[j]]
    }

    /// The motor's velocity target during the last sub-step (rad/s; 0 when
    /// off). Servo/spin targets are computed inside the solver, so this is
    /// how a caller learns how hard a motor was driven.
    pub fn motor_speed_command(&self, j: usize) -> f32 {
        self.st.joints[self.model.slot[j]].v_cmd
    }

    /// Motor torque applied during the last sub-step, N·m.
    pub fn motor_torque(&self, j: usize) -> f32 {
        if self.st.last_h > 0.0 {
            self.st.joints[self.model.slot[j]].motor / self.st.last_h
        } else {
            0.0
        }
    }

    // ----------------------------------------------------------------- joints

    /// Unwrapped joint angle (rad from rest, rotation of `b` relative to
    /// `a`).
    pub fn joint_angle(&self, j: usize) -> f32 {
        self.st.joints[self.model.slot[j]].angle
    }

    /// Relative angular velocity `ω_b − ω_a`, rad/s.
    pub fn joint_speed(&self, j: usize) -> f32 {
        let js = &self.model.joints[j];
        self.st.vel[js.b].w - self.st.vel[js.a].w
    }

    /// World-space distance between the joint's anchor as carried by body
    /// `a` and by body `b` (0 for a perfect joint).
    pub fn joint_separation(&self, j: usize) -> f32 {
        let js = &self.model.joints[j];
        let pa = &self.st.pose[js.a];
        let pb = &self.st.pose[js.b];
        (pa.c + pa.q.rotate(js.la)).distance(pb.c + pb.q.rotate(js.lb))
    }

    /// Largest [`World::joint_separation`] over all joints.
    pub fn max_joint_separation(&self) -> f32 {
        (0..self.st.nj).map(|j| self.joint_separation(j)).fold(0.0, f32::max)
    }

    // ----------------------------------------------------------------- bodies

    /// World position of body `i`'s origin (its design-space origin).
    pub fn body_origin(&self, i: usize) -> Vec2 {
        let p = &self.st.pose[i];
        p.c - p.q.rotate(self.model.bodies[i].local_com)
    }

    /// Body `i`'s rotation from rest, in (−π, π].
    pub fn body_angle(&self, i: usize) -> f32 {
        self.st.pose[i].q.angle()
    }

    pub fn body_rotation(&self, i: usize) -> Rot {
        self.st.pose[i].q
    }

    /// `(origin, angle)`; see [`World::body_origin`].
    pub fn body_transform(&self, i: usize) -> (Vec2, f32) {
        (self.body_origin(i), self.body_angle(i))
    }

    /// World position of body `i`'s centre of mass.
    pub fn body_center(&self, i: usize) -> Vec2 {
        self.st.pose[i].c
    }

    /// World position of design-space point `p` of body `i`.
    pub fn body_point(&self, i: usize, p: Vec2) -> Vec2 {
        let ps = &self.st.pose[i];
        ps.c + ps.q.rotate(p - self.model.bodies[i].local_com)
    }

    /// Velocity of body `i`'s centre of mass, m/s.
    pub fn linear_velocity(&self, i: usize) -> Vec2 {
        self.st.vel[i].v
    }

    /// Angular velocity of body `i`, rad/s.
    pub fn angular_velocity(&self, i: usize) -> f32 {
        self.st.vel[i].w
    }

    /// Writes `x, y, angle` per body into `out[..3 * body_count]`.
    pub fn write_transforms(&self, out: &mut [f32]) {
        for i in 0..self.st.nb {
            let (o, a) = self.body_transform(i);
            out[3 * i] = o.x;
            out[3 * i + 1] = o.y;
            out[3 * i + 2] = a;
        }
    }

    /// Teleports body `i` (origin and angle as in [`World::body_transform`]).
    /// Joint angles are re-derived from the new rotations (wrapped) and
    /// contacts are regenerated at the next step.
    pub fn set_body_transform(&mut self, i: usize, origin: Vec2, angle: f32) {
        if !(origin.is_finite() && angle.is_finite()) {
            return;
        }
        let q = Rot::from_angle(angle);
        self.st.pose[i] = Pose {
            c: origin + q.rotate(self.model.bodies[i].local_com),
            q,
        };
        self.st.stale = true;
        self.st.nc = 0;
        if let Some(mv) = self.mv.as_deref_mut() {
            mv.np = 0;
        }
        let nj = self.st.nj;
        for (js, jd) in self.model.hot.iter().zip(self.st.joints[..nj].iter_mut()) {
            let rel = self.st.pose[js.a].q.inv_mul(self.st.pose[js.b].q);
            jd.angle = rel.angle();
            jd.spin_ref = jd.angle;
        }
    }

    /// Sets body `i`'s centre-of-mass velocity and angular velocity
    /// (non-finite values are ignored; fixed bodies stay still).
    pub fn set_body_velocity(&mut self, i: usize, v: Vec2, w: f32) {
        if !(v.is_finite() && w.is_finite()) || self.model.bodies[i].def.fixed {
            return;
        }
        self.st.vel[i].v = v;
        self.st.vel[i].w = w;
    }

    /// Friction coefficient of body `i` against terrain (before combining
    /// with the terrain's).
    pub fn body_friction(&self, i: usize) -> f32 {
        self.st.friction[i]
    }

    /// Overrides body `i`'s friction (randomisation). Non-finite → the
    /// model's value; negative → 0.
    pub fn set_body_friction(&mut self, i: usize, friction: f32) {
        self.st.friction[i] = if friction.is_finite() {
            friction.clamp(0.0, 1.0e3)
        } else {
            self.model.bodies[i].def.friction
        };
    }

    // ---------------------------------------------------------------- queries

    /// True if body `i` was within `touch_distance` of the terrain or of a
    /// moving part after the last step (false before the first step).
    pub fn touching(&self, i: usize) -> bool {
        self.st.touching & (1 << i) != 0
    }

    /// Bit `i` set ⇔ body `i` touching (terrain or moving parts).
    pub fn touching_mask(&self) -> u32 {
        self.st.touching
    }

    /// Bit `i` set ⇔ body `i` touching a moving part.
    pub fn touching_movers_mask(&self) -> u32 {
        self.mv.as_ref().map_or(0, |mv| mv.touching)
    }

    /// Ray cast against the terrain and the moving parts (see
    /// [`Terrain::ray_cast`]; robot bodies are not hit).
    pub fn ray_cast(&self, origin: Vec2, dir: Vec2, max_dist: f32) -> Option<f32> {
        let t = self.terrain.ray_cast(origin, dir, max_dist);
        match (t, self.ray_cast_movers(origin, dir, max_dist)) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        }
    }

    /// Ray cast against the moving parts only (`None` without any).
    pub fn ray_cast_movers(&self, origin: Vec2, dir: Vec2, max_dist: f32) -> Option<f32> {
        self.mv.as_ref()?.ray_cast(origin, dir, max_dist)
    }

    // ---------------------------------------------------------------- movers

    /// Number of moving parts.
    pub fn mover_count(&self) -> usize {
        self.mv.as_ref().map_or(0, |mv| mv.n)
    }

    /// `(origin, angle)` of mover `k`: a point `p` of the mover as drawn is
    /// at `origin + rotate(p, angle)`. Scheduled movers report their
    /// schedule exactly; the angle of a hinged or loose one is in (−π, π].
    pub fn mover_transform(&self, k: usize) -> (Vec2, f32) {
        self.mv.as_ref().expect("world has no movers").transform(k)
    }

    /// Writes `x, y, angle` per mover into `out[..3 * mover_count]`.
    pub fn write_mover_transforms(&self, out: &mut [f32]) {
        if let Some(mv) = self.mv.as_ref() {
            for k in 0..mv.n {
                let (o, a) = mv.transform(k);
                out[3 * k] = o.x;
                out[3 * k + 1] = o.y;
                out[3 * k + 2] = a;
            }
        }
    }

    /// World position of mover `k`'s centre of mass.
    pub fn mover_center(&self, k: usize) -> Vec2 {
        self.mv.as_ref().expect("world has no movers").pose[k].c
    }

    /// Velocity of mover `k`'s centre of mass and its angular velocity.
    pub fn mover_velocity(&self, k: usize) -> (Vec2, f32) {
        let v = self.mv.as_ref().expect("world has no movers").vel[k];
        (v.v, v.w)
    }

    /// Unwrapped angle of hinged mover `k` from where it is drawn (0 for
    /// other motions).
    pub fn hinge_angle(&self, k: usize) -> f32 {
        self.mv.as_ref().map_or(0.0, |mv| mv.hinge_angle(k))
    }

    /// Velocity of the surface robot body `i` stands on, when that is a
    /// moving part (zero on terrain or in the air): of the body's touching
    /// contacts, the one with the largest normal impulse decides.
    pub fn ground_velocity(&self, i: usize) -> Vec2 {
        match self.mv.as_ref() {
            Some(mv) => mv.ground_velocity(&self.st, &self.model, i),
            None => Vec2::ZERO,
        }
    }

    /// Number of contacts between bodies (robot–mover, mover–mover,
    /// mover–terrain), speculative ones included.
    pub fn pair_contact_count(&self) -> usize {
        self.mv.as_ref().map_or(0, |mv| mv.np)
    }

    /// The contacts between bodies from the last collision pass.
    pub fn pair_contacts(&self) -> impl Iterator<Item = PairContactInfo> + '_ {
        let pairs = self.mv.as_ref().map_or(&[][..], |mv| &mv.pairs[..mv.np]);
        pairs.iter().map(move |c| {
            let a = c.a as usize;
            let (center, radius) = if a < MOVER_BASE {
                (self.st.pose[a].c, self.model.bodies[a].radius)
            } else {
                let mv = self.mv.as_ref().unwrap();
                (mv.pose[a - MOVER_BASE].c, mv.set.movers[a - MOVER_BASE].radius)
            };
            PairContactInfo {
                a: body_ref(a),
                b: body_ref(c.b as usize),
                point: center + c.ra0 - c.n * radius,
                normal: c.n,
                separation: c.sep,
                normal_impulse: c.ni,
            }
        })
    }

    /// Distance from `p` to the surface of body `i` (0 inside).
    pub fn body_distance_to_point(&self, i: usize, p: Vec2) -> f32 {
        let bs = &self.model.bodies[i];
        let ps = &self.st.pose[i];
        let q0 = ps.c + ps.q.rotate(bs.p0);
        let d = if bs.is_circle {
            q0.distance(p)
        } else {
            point_segment(p, q0, ps.c + ps.q.rotate(bs.p1)).0
        };
        (d - bs.radius).max(0.0)
    }

    /// Smallest [`World::body_distance_to_point`] over all bodies.
    pub fn distance_to_point(&self, p: Vec2) -> f32 {
        (0..self.st.nb).map(|i| self.body_distance_to_point(i, p)).fold(f32::INFINITY, f32::min)
    }

    /// True if every position, rotation and velocity is finite.
    pub fn is_finite(&self) -> bool {
        let n = self.st.nb;
        self.st.pose[..n].iter().all(|p| p.c.is_finite() && p.q.is_finite())
            && self.st.vel[..n].iter().all(|v| v.v.is_finite() && v.w.is_finite())
            && self.st.joints[..self.st.nj].iter().all(|j| j.angle.is_finite())
            && self.mv.as_ref().is_none_or(|mv| mv.is_finite())
    }

    /// Number of contacts (including speculative ones) from the last
    /// collision pass.
    pub fn contact_count(&self) -> usize {
        self.st.nc
    }

    /// The contacts from the last collision pass.
    pub fn contacts(&self) -> impl Iterator<Item = ContactInfo> + '_ {
        self.st.contacts[..self.st.nc].iter().map(move |c| {
            let p = &self.st.pose[c.body as usize];
            let r = self.model.bodies[c.body as usize].radius;
            ContactInfo {
                body: c.body as usize,
                point: p.c + c.r0 - c.n * r,
                normal: c.n,
                separation: c.sep,
                normal_impulse: c.ni,
            }
        })
    }

    /// Smallest contact separation of body `i` at the last collision pass
    /// (`None` without contacts). Negative values are overlap depths.
    pub fn body_min_separation(&self, i: usize) -> Option<f32> {
        let (s, e) = (self.st.cstart[i] as usize, self.st.cstart[i + 1] as usize);
        if self.st.stale || i >= self.st.nb {
            return None;
        }
        self.st.contacts[s..e].iter().map(|c| c.sep).reduce(f32::min)
    }

    /// Total kinetic energy, J.
    pub fn kinetic_energy(&self) -> f32 {
        let mut e = 0.0;
        for (i, v) in self.st.vel[..self.st.nb].iter().enumerate() {
            let bs = &self.model.bodies[i];
            if bs.def.fixed {
                continue;
            }
            e += 0.5 * bs.mass * v.v.length_squared() + 0.5 * bs.inertia * v.w * v.w;
        }
        e
    }

    /// Total gravitational potential energy relative to the origin along the
    /// gravity direction, J.
    pub fn potential_energy(&self) -> f32 {
        let g = self.model.settings.gravity;
        let mut e = 0.0;
        for (i, p) in self.st.pose[..self.st.nb].iter().enumerate() {
            let bs = &self.model.bodies[i];
            if bs.def.fixed {
                continue;
            }
            e -= bs.mass * g.dot(p.c);
        }
        e
    }
}

fn init_state(m: &RobotModel, st: &mut State, offset: Vec2) {
    let offset = if offset.is_finite() { offset } else { Vec2::ZERO };
    st.nb = m.bodies.len();
    st.nj = m.joints.len();
    st.nc = 0;
    for (i, bs) in m.bodies.iter().enumerate() {
        st.vel[i] = Vel::default();
        st.delta[i] = Delta {
            dp: Vec2::ZERO,
            dq: Rot::IDENTITY,
        };
        st.pose[i] = Pose {
            c: offset + bs.local_com,
            q: Rot::IDENTITY,
        };
        st.inv[i] = InvMass {
            m: bs.inv_mass,
            i: bs.inv_inertia,
        };
        st.friction[i] = bs.def.friction;
    }
    for j in 0..st.nj {
        st.joints[j] = JointDyn::default();
        st.motors[j] = Motor::Off;
    }
    st.cstart = [0; MAX_BODIES + 1];
    st.touching = 0;
    st.stale = true;
    st.last_h = 0.0;
    st.steps = 0;
}

/// Regenerates all contacts from the current poses, carrying impulses over
/// from matching contacts (same body and feature key) for warm starting.
fn collide(m: &RobotModel, t: &Terrain, st: &mut State, dt: f32) {
    let s = &m.settings;
    // Warm-start cache: contacts are grouped by body in ascending order.
    let old_n = st.nc;
    for k in 0..old_n {
        let c = &st.contacts[k];
        st.cache[k] = CacheEntry {
            body: c.body,
            key: c.key,
            ni: c.ni,
            ti: c.ti,
        };
    }
    let mut cursor = 0usize;
    let mut nc = 0usize;
    let mut touching = 0u32;
    let g_term = 0.5 * s.gravity.length() * dt * dt;
    // A motor can swing a limb from rest to its full speed within one step,
    // which the body's current velocity does not show: add, per body, the
    // speed each adjacent motor could give its farthest point.
    let mut motor_speed = [0.0f32; MAX_BODIES];
    for (js, motor) in m.hot.iter().zip(&st.motors[..st.nj]) {
        let ms = match *motor {
            Motor::Off => continue,
            Motor::Velocity { speed, .. } => speed.abs(),
            Motor::Servo { max_speed, .. } | Motor::Spin { max_speed, .. } => max_speed,
        };
        let (a, b) = (js.a & (MAX_BODIES - 1), js.b & (MAX_BODIES - 1));
        motor_speed[a] += ms * js.reach_a;
        motor_speed[b] += ms * js.reach_b;
    }
    let mut buf = CandBuf::new();
    for i in 0..st.nb {
        st.cstart[i] = nc as u16;
        let bs = &m.bodies[i];
        if bs.def.fixed {
            continue;
        }
        let p = st.pose[i];
        let vel = st.vel[i];
        let speed = vel.v.length() + vel.w.abs() * bs.extent + motor_speed[i & (MAX_BODIES - 1)];
        let margin = s.speculative_distance + 1.25 * speed * dt + g_term;
        let margin = if margin.is_finite() { margin.min(1.0e3) } else { s.speculative_distance };
        let q0 = p.c + p.q.rotate(bs.p0);
        let q1 = if bs.is_circle { q0 } else { p.c + p.q.rotate(bs.p1) };
        if !(q0.is_finite() && q1.is_finite()) {
            continue;
        }
        buf.len = 0;
        collide_body(t, q0, q1, bs.radius, bs.is_circle, margin, &mut buf);
        if buf.len == 0 {
            continue;
        }

        while cursor < old_n && (st.cache[cursor].body as usize) < i {
            cursor += 1;
        }
        let cs = cursor;
        while cursor < old_n && st.cache[cursor].body as usize == i {
            cursor += 1;
        }
        let ce = cursor;
        for cand in &buf.items[..buf.len] {
            if nc == MAX_CONTACTS {
                break;
            }
            let (mut ni, mut ti) = (0.0, 0.0);
            for e in &st.cache[cs..ce] {
                if e.key == cand.key {
                    ni = e.ni;
                    ti = e.ti;
                    break;
                }
            }
            if cand.sep <= s.touch_distance {
                touching |= 1 << i;
            }
            st.contacts[nc] = Contact {
                r0: cand.anchor - p.c,
                n: cand.n,
                sep: cand.sep,
                key: cand.key,
                body: i as u32,
                ni,
                ti,
                ..Contact::default()
            };
            nc += 1;
        }
    }
    st.cstart[st.nb] = nc as u16;
    st.nc = nc;
    st.touching = touching;
    st.stale = false;
}

/// The movers' collision pass, after the robot's terrain pass: contacts
/// with movers count as touching too.
#[inline(never)]
fn collide_movers(mv: &mut MoverWorld, m: &RobotModel, t: &Terrain, st: &mut State, dt: f32) {
    mv.collide(m, t, st, dt);
    st.touching |= mv.touching;
}

/// Inverse of the 2×2 effective mass matrix of a point constraint between
/// two bodies with anchors `ra`, `rb` (from their centres of mass, world
/// frame): `[i11, i12, i22]`.
#[inline(always)]
fn point_kinv(a: InvMass, b: InvMass, ra: Vec2, rb: Vec2) -> [f32; 3] {
    let (ma, ia, mb, ib) = (a.m, a.i, b.m, b.i);
    let k11 = ma + mb + ra.y * ra.y * ia + rb.y * rb.y * ib;
    let k12 = -ra.y * ra.x * ia - rb.y * rb.x * ib;
    let k22 = ma + mb + ra.x * ra.x * ia + rb.x * rb.x * ib;
    let det = k11 * k22 - k12 * k12;
    let inv = if det != 0.0 { 1.0 / det } else { 0.0 };
    [inv * k22, -inv * k12, inv * k11]
}

fn prepare(m: &RobotModel, t: &Terrain, st: &mut State, h: f32) {
    // Warm-start impulses scale with the sub-step length.
    let ratio = if st.last_h > 0.0 { h / st.last_h } else { 1.0 };
    let rescale = ratio != 1.0;
    for k in 0..st.nc {
        let c = &mut st.contacts[k];
        let i = c.body as usize;
        let inv = st.inv[i];
        let r = c.r0 - c.n * m.bodies[i].radius;
        let rn = r.cross(c.n);
        let kn = inv.m + inv.i * rn * rn;
        let tg = c.n.right_perp();
        let rt = r.cross(tg);
        let kt = inv.m + inv.i * rt * rt;
        c.rxn = rn;
        c.rxt = rt;
        c.wn = inv.i * rn;
        c.wt = inv.i * rt;
        c.rn0 = (c.r0.dot(c.n), c.r0.cross(c.n));
        c.sep_adj = c.sep - c.rn0.0;
        c.normal_mass = if kn > 0.0 { 1.0 / kn } else { 0.0 };
        c.tangent_mass = if kt > 0.0 { 1.0 / kt } else { 0.0 };
        c.friction = st.friction[i] * t.friction;
        if rescale {
            c.ni *= ratio;
            c.ti *= ratio;
        }
    }
    let nj = st.nj;
    for (js, jd) in m.hot.iter().zip(st.joints[..nj].iter_mut()) {
        let pa = st.pose[js.a];
        let pb = st.pose[js.b];
        let ka = st.inv[js.a].i + st.inv[js.b].i;
        jd.ra0 = pa.q.rotate(js.la);
        jd.rb0 = pb.q.rotate(js.lb);
        jd.ra = jd.ra0;
        jd.rb = jd.rb0;
        jd.dc = pb.c - pa.c;
        jd.axial_mass = if ka > 0.0 { 1.0 / ka } else { 0.0 };
        jd.kinv = point_kinv(st.inv[js.a], st.inv[js.b], jd.ra0, jd.rb0);
        jd.spring_bias_rate = 0.0;
        jd.spring_mass_scale = 0.0;
        jd.spring_impulse_scale = 0.0;
        if js.has_spring && jd.axial_mass > 0.0 {
            // Implicit spring-damper from absolute stiffness and damping
            // (Catto's soft constraint: γ = 1/(h(c + hk)), β = hk/(c + hk)).
            let denom = js.c + h * js.k;
            if denom > 0.0 {
                let gamma = 1.0 / (h * denom);
                let gm = gamma * jd.axial_mass;
                jd.spring_bias_rate = js.k / denom;
                jd.spring_mass_scale = 1.0 / (1.0 + gm);
                jd.spring_impulse_scale = gm / (1.0 + gm);
            }
        } else {
            jd.spring = 0.0;
        }
        if rescale {
            jd.lin *= ratio;
            jd.spring *= ratio;
            jd.motor *= ratio;
            jd.lower *= ratio;
            jd.upper *= ratio;
        }
        if !js.has_limit {
            jd.lower = 0.0;
            jd.upper = 0.0;
        }
    }
}

/// Body indices are always `< MAX_BODIES` (a power of two); masking makes
/// that visible to the compiler so array accesses need no bounds checks.
const BODY_MASK: usize = MAX_BODIES - 1;

/// Start of a sub-step, per body: gravity and speed caps, then the warm
/// start of the body's contacts.
/// Start of a sub-step: gravity and speed caps, then the warm start of
/// every body's contacts. (Kept as two simple loops: fusing them measured
/// slower.)
#[inline(always)]
fn integrate_velocities_and_warm_contacts(m: &RobotModel, st: &mut State, h: f32, g: Vec2) {
    let s = &m.settings;
    let vmax2 = s.max_linear_speed * s.max_linear_speed;
    let wmax = s.max_angular_speed;
    let nb = st.nb;
    for (vel, bs) in st.vel[..nb].iter_mut().zip(&m.bodies) {
        let mut v = vel.v + g * (h * bs.gravity_scale);
        let v2 = v.length_squared();
        if v2 > vmax2 {
            v *= s.max_linear_speed / v2.sqrt();
        }
        *vel = Vel {
            v,
            w: clampf(vel.w, -wmax, wmax),
            _pad: 0.0,
        };
    }
    for i in 0..nb {
        let i = i & BODY_MASK;
        let (cs, ce) = (st.cstart[i] as usize, st.cstart[i + 1] as usize);
        if cs >= ce {
            continue;
        }
        let inv = st.inv[i];
        let mut vel = st.vel[i];
        for c in &st.contacts[cs..ce] {
            let p = c.n * c.ni + c.n.right_perp() * c.ti;
            vel.v += p * inv.m;
            vel.w += c.ni * c.wn + c.ti * c.wt;
        }
        st.vel[i] = vel;
    }
}

/// Start of a sub-step: every motor's velocity target from the current
/// angle, then the warm start of every joint's impulses.
#[inline(always)]
fn update_motors_and_warm_joints(m: &RobotModel, st: &mut State, h: f32) {
    let nj = st.nj;
    for (jd, motor) in st.joints[..nj].iter_mut().zip(&st.motors[..nj]) {
        let (v, max_t) = match *motor {
            Motor::Off => (0.0, 0.0),
            Motor::Velocity { speed, max_torque } => (speed, max_torque),
            Motor::Servo {
                target,
                gain,
                max_speed,
                max_torque,
            } => (clampf(gain * (target - jd.angle), -max_speed, max_speed), max_torque),
            Motor::Spin {
                speed,
                gain,
                window,
                max_speed,
                max_torque,
            } => {
                jd.spin_ref = clampf(jd.spin_ref + speed * h, jd.angle - window, jd.angle + window);
                (clampf(speed + gain * (jd.spin_ref - jd.angle), -max_speed, max_speed), max_torque)
            }
        };
        jd.v_cmd = v;
        jd.max_impulse = max_t * h;
        jd.motor = clampf(jd.motor, -jd.max_impulse, jd.max_impulse);
    }
    for (js, jd) in m.hot.iter().zip(st.joints[..nj].iter()) {
        let (a, b) = (js.a & BODY_MASK, js.b & BODY_MASK);
        let (ia, ib) = (st.inv[a], st.inv[b]);
        let ra = jd.ra;
        let rb = jd.rb;
        let axial = jd.spring + jd.motor + jd.lower - jd.upper;
        let p = jd.lin;
        let mut va = st.vel[a];
        va.v -= p * ia.m;
        va.w -= ia.i * (ra.cross(p) + axial);
        st.vel[a] = va;
        let mut vb = st.vel[b];
        vb.v += p * ib.m;
        vb.w += ib.i * (rb.cross(p) + axial);
        st.vel[b] = vb;
    }
}

#[inline(always)]
fn solve_joints<const USE_BIAS: bool>(m: &RobotModel, st: &mut State, inv_h: f32, soft: Soft, lsoft: Soft) {
    let nj = st.nj;
    for (js, jd) in m.hot.iter().zip(st.joints[..nj].iter_mut()) {
        let (a, b) = (js.a & BODY_MASK, js.b & BODY_MASK);
        let InvMass { m: ma, i: ia } = st.inv[a];
        let InvMass { m: mb, i: ib } = st.inv[b];
        let vel_a = st.vel[a];
        let vel_b = st.vel[b];
        let (mut va, mut wa, mut vb, mut wb) = (vel_a.v, vel_a.w, vel_b.v, vel_b.w);

        // Passive spring/damper (soft, uncapped).
        if js.has_spring && jd.axial_mass > 0.0 {
            let cdot = wb - wa;
            let imp = -jd.spring_mass_scale * jd.axial_mass * (cdot + jd.spring_bias_rate * jd.angle)
                - jd.spring_impulse_scale * jd.spring;
            jd.spring += imp;
            wa -= ia * imp;
            wb += ib * imp;
        }

        // Motor (rigid velocity constraint, impulse capped).
        if jd.max_impulse > 0.0 {
            let cdot = wb - wa - jd.v_cmd;
            let imp = -jd.axial_mass * cdot;
            let old = jd.motor;
            jd.motor = clampf(old + imp, -jd.max_impulse, jd.max_impulse);
            let imp = jd.motor - old;
            wa -= ia * imp;
            wb += ib * imp;
        }

        // Point constraint (soft position bias in the solve pass, rigid in
        // relax; effective mass from the step-start anchors, or the current
        // ones for a far anchor).
        {
            let da = st.delta[a];
            let db = st.delta[b];
            let (ra, rb) = (jd.ra, jd.rb);
            let cdot = (vb + cross_sv(wb, rb)) - (va + cross_sv(wa, ra));
            let (bias, ms, is) = if USE_BIAS {
                let sep = (db.dp - da.dp) + (rb - ra) + jd.dc;
                (sep * soft.bias_rate, soft.mass_scale, soft.impulse_scale)
            } else {
                (Vec2::ZERO, 1.0, 0.0)
            };
            let rhs = cdot + bias;
            let [i11, i12, i22] = jd.kinv;
            let x = Vec2::new(i11 * rhs.x + i12 * rhs.y, i12 * rhs.x + i22 * rhs.y);
            let imp = Vec2::new(-ms * x.x - is * jd.lin.x, -ms * x.y - is * jd.lin.y);
            jd.lin += imp;
            va -= imp * ma;
            wa -= ia * ra.cross(imp);
            vb += imp * mb;
            wb += ib * rb.cross(imp);
        }

        // Limits, solved last so motors cannot push through them
        // (speculative when not yet reached, stiff-soft when violated).
        if js.has_limit {
            // A speculative row with no impulse whose velocity already keeps
            // the gap open stays inactive: skipping it is exact.
            let c = jd.angle - js.lo;
            if !(jd.lower == 0.0 && c > 0.0 && (wb - wa) + c * inv_h >= 0.0) {
                let (bias, ms, is) = if c > 0.0 {
                    (c * inv_h, 1.0, 0.0)
                } else if USE_BIAS {
                    (lsoft.bias_rate * c, lsoft.mass_scale, lsoft.impulse_scale)
                } else {
                    (0.0, 1.0, 0.0)
                };
                let cdot = wb - wa;
                let imp = -jd.axial_mass * ms * (cdot + bias) - is * jd.lower;
                let new = max0(jd.lower + imp);
                let imp = new - jd.lower;
                jd.lower = new;
                wa -= ia * imp;
                wb += ib * imp;
            }
            let c = js.hi - jd.angle;
            if !(jd.upper == 0.0 && c > 0.0 && (wa - wb) + c * inv_h >= 0.0) {
                let (bias, ms, is) = if c > 0.0 {
                    (c * inv_h, 1.0, 0.0)
                } else if USE_BIAS {
                    (lsoft.bias_rate * c, lsoft.mass_scale, lsoft.impulse_scale)
                } else {
                    (0.0, 1.0, 0.0)
                };
                let cdot = wa - wb;
                let imp = -jd.axial_mass * ms * (cdot + bias) - is * jd.upper;
                let new = max0(jd.upper + imp);
                let imp = new - jd.upper;
                jd.upper = new;
                wa += ia * imp;
                wb -= ib * imp;
            }
        }

        st.vel[a] = Vel {
            v: va,
            w: wa,
            _pad: 0.0,
        };
        st.vel[b] = Vel {
            v: vb,
            w: wb,
            _pad: 0.0,
        };
    }
}

#[inline(always)]
fn solve_contacts<const USE_BIAS: bool>(st: &mut State, inv_h: f32, soft: Soft, push: f32) {
    for i in 0..st.nb {
        let i = i & BODY_MASK;
        let (s, e) = (st.cstart[i] as usize, st.cstart[i + 1] as usize);
        if s >= e {
            continue;
        }
        let im = st.inv[i].m;
        let d = st.delta[i];
        let vel = st.vel[i];
        let (mut v, mut w) = (vel.v, vel.w);
        let cs = &mut st.contacts[s..e];
        for c in cs.iter_mut() {
            let sep = c.sep_adj + d.dp.dot(c.n) + d.dq.c * c.rn0.0 + d.dq.s * c.rn0.1;
            let vn = v.dot(c.n) + w * c.rxn;
            if c.ni == 0.0 && sep > 0.0 && vn + sep * inv_h >= 0.0 {
                continue; // speculative and staying apart: exact skip
            }
            let (bias, ms, is) = if sep > 0.0 {
                (sep * inv_h, 1.0, 0.0)
            } else if USE_BIAS {
                (clampf(soft.bias_rate * sep, -push, 0.0), soft.mass_scale, soft.impulse_scale)
            } else {
                (0.0, 1.0, 0.0)
            };
            let imp = -c.normal_mass * ms * (vn + bias) - is * c.ni;
            let new = max0(c.ni + imp);
            let imp = new - c.ni;
            c.ni = new;
            v += c.n * (imp * im);
            w += imp * c.wn;
        }
        for c in cs.iter_mut() {
            if c.ni == 0.0 && c.ti == 0.0 {
                continue; // no normal force and no friction to undo: exact skip
            }
            let tg = c.n.right_perp();
            let vt = v.dot(tg) + w * c.rxt;
            let imp = -c.tangent_mass * vt;
            let maxf = c.friction * c.ni;
            let new = clampf(c.ti + imp, -maxf, maxf);
            let imp = new - c.ti;
            c.ti = new;
            v += tg * (imp * im);
            w += imp * c.wt;
        }
        st.vel[i] = Vel { v, w, _pad: 0.0 };
    }
}

#[inline(always)]
fn integrate_positions(m: &RobotModel, st: &mut State, h: f32) {
    let n = st.nb;
    let s = &m.settings;
    let vmax2 = s.max_linear_speed * s.max_linear_speed;
    let wmax = s.max_angular_speed;
    for (d, vel) in st.delta[..n].iter_mut().zip(st.vel[..n].iter_mut()) {
        // Re-apply the speed caps: a solve pass under garbage input can
        // exceed them, and the trig-free rotation update needs |w h| small.
        let mut v = vel.v;
        let v2 = v.length_squared();
        if v2 > vmax2 {
            v *= s.max_linear_speed / v2.sqrt();
        }
        let w = clampf(vel.w, -wmax, wmax);
        *vel = Vel { v, w, _pad: 0.0 };
        *d = Delta {
            dp: d.dp + v * h,
            dq: d.dq.integrate(w * h),
        };
    }
    let nj = st.nj;
    for (js, jd) in m.hot.iter().zip(st.joints[..nj].iter_mut()) {
        let (a, b) = (js.a & BODY_MASK, js.b & BODY_MASK);
        jd.angle += h * (st.vel[b].w - st.vel[a].w);
        jd.ra = st.delta[a].dq.rotate(jd.ra0);
        jd.rb = st.delta[b].dq.rotate(jd.rb0);
        if js.far_anchor {
            jd.kinv = point_kinv(st.inv[a], st.inv[b], jd.ra, jd.rb);
        }
    }
}

fn finalize(m: &RobotModel, st: &mut State) {
    let n = st.nb;
    let s = &m.settings;
    let vmax2 = s.max_linear_speed * s.max_linear_speed;
    for vel in st.vel[..n].iter_mut() {
        // The caps hold for everything a caller can observe.
        let v2 = vel.v.length_squared();
        if v2 > vmax2 {
            vel.v *= s.max_linear_speed / v2.sqrt();
        }
        vel.w = clampf(vel.w, -s.max_angular_speed, s.max_angular_speed);
    }
    for (p, d) in st.pose[..n].iter_mut().zip(st.delta[..n].iter_mut()) {
        *p = Pose {
            c: p.c + d.dp,
            q: d.dq.mul(p.q).normalize(),
        };
        *d = Delta {
            dp: Vec2::ZERO,
            dq: Rot::IDENTITY,
        };
    }
    // Re-anchor the integrated joint angles on the exact relative rotation
    // (removes integration drift; keeps the full-turn count).
    let nj = st.nj;
    for (js, jd) in m.hot.iter().zip(st.joints[..nj].iter_mut()) {
        let rel = st.pose[js.a & BODY_MASK].q.inv_mul(st.pose[js.b & BODY_MASK].q).angle();
        let a = jd.angle;
        let fixed = a + wrap_angle(rel - a);
        if fixed.is_finite() {
            jd.angle = fixed;
        }
    }
}
