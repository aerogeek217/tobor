//! Moving parts inside a [`super::World`]: their state, collision against
//! robot bodies, terrain and each other, and their solver rows.
//!
//! Bodies are addressed by one id space so a contact can join any two:
//! robot body `i` is `i`, mover `k` is `MOVER_BASE + k`, and the terrain is
//! `GROUND` (infinite mass, at rest). Scheduled movers have infinite mass
//! too but a velocity, which every contact row sees: that is what carries
//! a robot standing on a platform.
//!
//! Contacts between bodies use the same rows as terrain contacts
//! (speculative while apart, soft when overlapping, no bias in relax,
//! Coulomb friction with the product of the two coefficients), solved after
//! the robot's terrain contacts in each pass. Hinges are a point constraint
//! to a fixed pivot plus a damper and the two limit rows, written like the
//! robot's joints with the world as body `a`.

use super::{Delta, InvMass, Pose, Soft, State, Vel};
use crate::collide::{CandBuf, collide_body, collide_box};
use crate::math::{Rot, Vec2, clampf, cross_sv, max0, wrap_angle};
use crate::model::{RobotModel, Settings};
use crate::movers::{Core, Kind, MAX_MOVERS, MAX_PAIR_CONTACTS, MoverSet, PairBuf, PairCand, collide_cores, ray_core};
use crate::terrain::Terrain;
use crate::{MAX_BODIES, Motor};
use std::sync::Arc;

pub(super) const MOVER_BASE: usize = MAX_BODIES;
pub(super) const GROUND: usize = MAX_BODIES + MAX_MOVERS;
const MOVER_MASK: usize = MAX_MOVERS - 1;
const BODY_MASK: usize = MAX_BODIES - 1;

/// A contact between two bodies (`b` may be the terrain).
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Pair {
    pub a: u8,
    pub b: u8,
    pub key: u32,
    /// Unit normal from `b` towards `a`.
    pub n: Vec2,
    pub sep: f32,
    /// Anchors (points on the cores) relative to each centre of mass, world
    /// frame, at the start of the step (`rb0` = 0 for the terrain).
    pub ra0: Vec2,
    pub rb0: Vec2,
    pub friction: f32,
    /// Rolling resistance length (0 = none).
    pub roll: f32,
    /// Largest normal force this contact may apply, N (infinite except
    /// where a scheduled mover squeezes a body against terrain: see
    /// [`WEDGE_WEIGHTS`]).
    pub max_force: f32,
    // Prepared per step.
    max_ni: f32,
    rna: f32,
    rta: f32,
    rnb: f32,
    rtb: f32,
    rn0a: (f32, f32),
    rn0b: (f32, f32),
    sep_adj: f32,
    normal_mass: f32,
    tangent_mass: f32,
    roll_mass: f32,
    // Accumulated impulses.
    pub ni: f32,
    ti: f32,
    ri: f32,
}

#[derive(Clone, Copy, Debug, Default)]
struct PairCache {
    a: u8,
    b: u8,
    key: u32,
    ni: f32,
    ti: f32,
    ri: f32,
}

/// Inverse of the 2×2 effective mass matrix of a point constraint between
/// the world and a body whose anchor is `r` from its centre of mass:
/// `[i11, i12, i22]`.
#[inline(always)]
fn pin_kinv(inv: InvMass, r: Vec2) -> [f32; 3] {
    let k11 = inv.m + r.y * r.y * inv.i;
    let k12 = -r.y * r.x * inv.i;
    let k22 = inv.m + r.x * r.x * inv.i;
    let det = k11 * k22 - k12 * k12;
    let id = if det != 0.0 { 1.0 / det } else { 0.0 };
    [id * k22, -id * k12, id * k11]
}

/// Hinge state (world = body `a`, the mover = body `b`).
#[derive(Clone, Copy, Debug, Default)]
struct Pin {
    r0: Vec2,
    r: Vec2,
    dc: Vec2,
    /// Inverse effective mass of the point constraint, as for a joint
    /// (`JointDyn::kinv`): from `r0`, or from `r` for a far pivot.
    kinv: [f32; 3],
    axial_mass: f32,
    damp_ms: f32,
    damp_is: f32,
    lin: Vec2,
    damp: f32,
    lower: f32,
    upper: f32,
    /// Unwrapped angle from the rest pose.
    angle: f32,
}

#[derive(Clone)]
pub(super) struct MoverWorld {
    pub set: Arc<MoverSet>,
    pub n: usize,
    pub pose: [Pose; MAX_MOVERS],
    pub vel: [Vel; MAX_MOVERS],
    delta: [Delta; MAX_MOVERS],
    inv: [InvMass; MAX_MOVERS],
    /// Scheduled movers: the exact transform at the current time, and the
    /// target at the end of the step in progress.
    sched: [[f32; 3]; MAX_MOVERS],
    next: [[f32; 3]; MAX_MOVERS],
    pins: [Pin; MAX_MOVERS],
    pub pairs: [Pair; MAX_PAIR_CONTACTS],
    pub np: usize,
    cache: [PairCache; MAX_PAIR_CONTACTS],
    /// Bit `i`: robot body `i` touches a mover.
    pub touching: u32,
}

const IDENTITY_DELTA: Delta = Delta {
    dp: Vec2::ZERO,
    dq: Rot::IDENTITY,
};

impl MoverWorld {
    pub fn new(set: &Arc<MoverSet>) -> MoverWorld {
        let mut w = MoverWorld {
            set: set.clone(),
            n: set.len().min(MAX_MOVERS),
            pose: [Pose::default(); MAX_MOVERS],
            vel: [Vel::default(); MAX_MOVERS],
            delta: [IDENTITY_DELTA; MAX_MOVERS],
            inv: [InvMass::default(); MAX_MOVERS],
            sched: [[0.0; 3]; MAX_MOVERS],
            next: [[0.0; 3]; MAX_MOVERS],
            pins: [Pin::default(); MAX_MOVERS],
            pairs: [Pair::default(); MAX_PAIR_CONTACTS],
            np: 0,
            cache: [PairCache::default(); MAX_PAIR_CONTACTS],
            touching: 0,
        };
        w.reset();
        w
    }

    /// Every mover as drawn, at rest, at time 0.
    pub fn reset(&mut self) {
        for k in 0..self.n {
            let ms = &self.set.movers[k];
            self.vel[k] = Vel::default();
            self.delta[k] = IDENTITY_DELTA;
            self.inv[k] = InvMass {
                m: ms.inv_mass,
                i: ms.inv_inertia,
            };
            self.pins[k] = Pin::default();
            match ms.def.motion.scheduled_transform(0.0) {
                Some((x, y, a)) => self.place_scheduled(k, [x, y, a]),
                None => {
                    self.pose[k] = Pose {
                        c: ms.local_com,
                        q: Rot::IDENTITY,
                    }
                }
            }
        }
        self.np = 0;
        self.touching = 0;
    }

    fn place_scheduled(&mut self, k: usize, tf: [f32; 3]) {
        let q = Rot::from_angle(tf[2]);
        self.pose[k] = Pose {
            c: Vec2::new(tf[0], tf[1]) + q.rotate(self.set.movers[k].local_com),
            q,
        };
        self.sched[k] = tf;
    }

    /// Sets the scheduled movers' velocities so that they reach their pose
    /// at time `t_end` at the end of a step of `dt`.
    #[inline(never)]
    pub fn begin_step(&mut self, dt: f32, t_end: f32) {
        let inv_dt = 1.0 / dt;
        for k in 0..self.n {
            let ms = &self.set.movers[k];
            if let Some((x, y, a)) = ms.def.motion.scheduled_transform(t_end) {
                let q = Rot::from_angle(a);
                let c1 = Vec2::new(x, y) + q.rotate(ms.local_com);
                self.next[k] = [x, y, a];
                self.vel[k] = Vel {
                    v: (c1 - self.pose[k].c) * inv_dt,
                    w: (a - self.sched[k][2]) * inv_dt,
                    _pad: 0.0,
                };
            }
        }
    }

    /// `(origin, angle)` of mover `k`: scheduled movers report their
    /// schedule exactly.
    pub fn transform(&self, k: usize) -> (Vec2, f32) {
        let ms = &self.set.movers[k];
        if ms.kind == Kind::Scheduled {
            let s = self.sched[k];
            (Vec2::new(s[0], s[1]), s[2])
        } else {
            let p = &self.pose[k];
            (p.c - p.q.rotate(ms.local_com), p.q.angle())
        }
    }

    pub fn core(&self, k: usize) -> Core {
        let ms = &self.set.movers[k];
        let p = &self.pose[k];
        if ms.is_box {
            return Core::rect(p.c, p.q.rotate(ms.ax), ms.he, ms.radius);
        }
        let q0 = p.c + p.q.rotate(ms.p0);
        Core::segment(
            q0,
            if ms.is_circle { q0 } else { p.c + p.q.rotate(ms.p1) },
            ms.radius,
            ms.is_circle,
        )
    }

    pub fn is_finite(&self) -> bool {
        self.pose[..self.n].iter().all(|p| p.c.is_finite() && p.q.is_finite())
            && self.vel[..self.n].iter().all(|v| v.v.is_finite() && v.w.is_finite())
    }

    /// Closest hit of a ray (any non-zero `dir`) against the movers.
    pub fn ray_cast(&self, origin: Vec2, dir: Vec2, max_dist: f32) -> Option<f32> {
        let d = dir.normalize_or_zero();
        if !origin.is_finite() || d == Vec2::ZERO || !(max_dist >= 0.0) || !max_dist.is_finite() {
            return None;
        }
        let mut best: Option<f32> = None;
        for k in 0..self.n {
            let lim = best.unwrap_or(max_dist);
            if let Some(t) = ray_core(origin, d, &self.core(k), lim)
                && t <= lim
            {
                best = Some(t);
            }
        }
        best
    }

    /// Velocity of the surface robot body `i` rests on, when that is a
    /// mover: of all the body's touching contacts (terrain included), the
    /// one with the largest normal impulse decides; terrain → zero.
    pub fn ground_velocity(&self, st: &State, m: &RobotModel, i: usize) -> Vec2 {
        let touch = m.settings.touch_distance;
        let mut best: Option<(f32, usize)> = None;
        for (k, c) in self.pairs[..self.np].iter().enumerate() {
            if c.a as usize == i && c.sep <= touch && best.is_none_or(|(ni, _)| c.ni > ni) {
                best = Some((c.ni, k));
            }
        }
        let Some((ni, k)) = best else {
            return Vec2::ZERO;
        };
        if !st.stale && i < st.nb {
            let (s, e) = (st.cstart[i] as usize, st.cstart[i + 1] as usize);
            if st.contacts[s..e].iter().any(|c| c.sep <= touch && c.ni > ni) {
                return Vec2::ZERO;
            }
        }
        let c = &self.pairs[k];
        let mk = (c.b as usize).wrapping_sub(MOVER_BASE) & MOVER_MASK;
        let p = &self.pose[mk];
        let point = p.c + c.rb0 + c.n * self.set.movers[mk].radius;
        let v = &self.vel[mk];
        v.v + cross_sv(v.w, point - p.c)
    }

    // ------------------------------------------------------------- collide

    /// Regenerates every contact between bodies from the current poses
    /// (warm-starting matches by bodies and feature key) and the touching
    /// mask of robot bodies against movers.
    #[inline(never)]
    pub fn collide(&mut self, m: &RobotModel, t: &Terrain, st: &State, dt: f32) {
        let s = &m.settings;
        let old_n = self.np;
        for k in 0..old_n {
            let p = &self.pairs[k];
            self.cache[k] = PairCache {
                a: p.a,
                b: p.b,
                key: p.key,
                ni: p.ni,
                ti: p.ti,
                ri: p.ri,
            };
        }
        let g_term = 0.5 * s.gravity.length() * dt * dt;
        let cap = |margin: f32| {
            if margin.is_finite() {
                margin.min(1.0e3)
            } else {
                s.speculative_distance
            }
        };

        // Robot bodies: cores and speeds (as in the terrain pass, motors
        // included).
        let mut motor_speed = [0.0f32; MAX_BODIES];
        for (js, motor) in m.hot.iter().zip(&st.motors[..st.nj]) {
            let ms = match *motor {
                Motor::Off => continue,
                Motor::Velocity { speed, .. } => speed.abs(),
                Motor::Servo { max_speed, .. } | Motor::Spin { max_speed, .. } => max_speed,
            };
            motor_speed[js.a & BODY_MASK] += ms * js.reach_a;
            motor_speed[js.b & BODY_MASK] += ms * js.reach_b;
        }
        let empty = Core::segment(Vec2::ZERO, Vec2::ZERO, 0.0, true);
        let mut rc = [empty; MAX_BODIES];
        let mut rspeed = [0.0f32; MAX_BODIES];
        let mut rok = [false; MAX_BODIES];
        for i in 0..st.nb {
            let bs = &m.bodies[i];
            if bs.def.fixed {
                continue;
            }
            let p = st.pose[i];
            let vel = st.vel[i];
            rspeed[i] = vel.v.length() + vel.w.abs() * bs.extent + motor_speed[i];
            let q0 = p.c + p.q.rotate(bs.p0);
            let q1 = if bs.is_circle { q0 } else { p.c + p.q.rotate(bs.p1) };
            rc[i] = Core::segment(q0, q1, bs.radius, bs.is_circle);
            rok[i] = q0.is_finite() && q1.is_finite();
        }
        let mut mc = [empty; MAX_MOVERS];
        let mut mspeed = [0.0f32; MAX_MOVERS];
        let mut mok = [false; MAX_MOVERS];
        for k in 0..self.n {
            mc[k] = self.core(k);
            let v = self.vel[k];
            mspeed[k] = v.v.length() + v.w.abs() * self.set.movers[k].extent;
            mok[k] = mc[k].q0.is_finite() && mc[k].q1.is_finite();
        }

        let mut e = Emitter {
            np: 0,
            cursor: 0,
            old_n,
            touching: 0,
            touch: s.touch_distance,
        };
        let mut buf = PairBuf::new();
        // Robot × movers.
        for i in 0..st.nb {
            if !rok[i] {
                continue;
            }
            for k in 0..self.n {
                if !mok[k] {
                    continue;
                }
                let margin = cap(s.speculative_distance + 1.25 * (rspeed[i] + mspeed[k]) * dt + g_term);
                if !boxes_overlap(&rc[i], &mc[k], margin) {
                    continue;
                }
                collide_cores(&rc[i], &mc[k], margin, &mut buf);
                if buf.len > 0 {
                    let fr = st.friction[i] * self.set.movers[k].def.friction;
                    e.emit(
                        &mut self.pairs,
                        &self.cache,
                        i,
                        MOVER_BASE + k,
                        &buf.items[..buf.len],
                        fr,
                        0.0,
                        st.pose[i].c,
                        self.pose[k].c,
                    );
                }
            }
        }
        // Movers × movers, then movers × terrain.
        let mut tbuf = CandBuf::new();
        for k in 0..self.n {
            if !mok[k] {
                continue;
            }
            let mk = &self.set.movers[k];
            for l in k + 1..self.n {
                let ml = &self.set.movers[l];
                if !mok[l] || (mk.kind == Kind::Scheduled && ml.kind == Kind::Scheduled) {
                    continue;
                }
                let margin = cap(s.speculative_distance + 1.25 * (mspeed[k] + mspeed[l]) * dt + g_term);
                if !boxes_overlap(&mc[k], &mc[l], margin) {
                    continue;
                }
                collide_cores(&mc[k], &mc[l], margin, &mut buf);
                if buf.len > 0 {
                    let roll = if mk.roll > 0.0 { mk.roll } else { ml.roll };
                    e.emit(
                        &mut self.pairs,
                        &self.cache,
                        MOVER_BASE + k,
                        MOVER_BASE + l,
                        &buf.items[..buf.len],
                        mk.def.friction * ml.def.friction,
                        roll,
                        self.pose[k].c,
                        self.pose[l].c,
                    );
                }
            }
            if mk.kind == Kind::Scheduled {
                continue;
            }
            let margin = cap(s.speculative_distance + 1.25 * mspeed[k] * dt + g_term);
            tbuf.len = 0;
            let c = &mc[k];
            if c.boxed {
                collide_box(t, c.c, c.ax, c.he, c.r, margin, &mut tbuf);
            } else {
                collide_body(t, c.q0, c.q1, c.r, c.circle, margin, &mut tbuf);
            }
            if tbuf.len > 0 {
                let mut cands = [PairCand::default(); crate::MAX_CONTACTS_PER_BODY];
                for (o, c) in cands.iter_mut().zip(&tbuf.items[..tbuf.len]) {
                    *o = PairCand {
                        pa: c.anchor,
                        pb: c.anchor,
                        n: c.n,
                        sep: c.sep,
                        key: c.key,
                    };
                }
                e.emit(
                    &mut self.pairs,
                    &self.cache,
                    MOVER_BASE + k,
                    GROUND,
                    &cands[..tbuf.len],
                    mk.def.friction * t.friction,
                    mk.roll,
                    self.pose[k].c,
                    Vec2::ZERO,
                );
            }
        }
        self.np = e.np;
        self.touching = e.touching;
        self.mark_wedges(m, st);
    }

    /// The wedging rule (see [`WEDGE_WEIGHTS`]): caps the normal force of
    /// every contact through which a scheduled mover pushes a body that is
    /// held, directly or through other bodies, by terrain on the opposite
    /// side.
    ///
    /// Bodies form groups: the robot (all its parts, one group: they are
    /// jointed), and each hinged or loose mover. A scheduled mover pushing
    /// group `g` along `d` (the contact normal into `g`) is *wedging* `g` if
    /// `g` has a terrain contact whose normal opposes `d` (dot below
    /// −[`WEDGE_COS`]), or a contact with another group `h`, whose normal
    /// opposes `d`, such that `h` is held the same way. A hinged mover is
    /// also held by its pivot when the push runs mostly along its arm (the
    /// sine of the angle between them below `WEDGE_COS`), and by a limit it
    /// is at when the push would turn it further past that limit. All
    /// contacts of the last collision pass count, speculative ones included,
    /// so a squeeze is seen before it starts. Finally, a scheduled mover
    /// more than `WEDGE_DEEP` inside a hinged one is capped the same way:
    /// only a squeeze gets it there, the hinged part cannot move out of its
    /// way, and pushing it out at full strength from deep inside (often at
    /// a short lever arm) is what flings it. (Loose parts and robots are
    /// free to leave, so they are pushed out at the usual speed.)
    fn mark_wedges(&mut self, m: &RobotModel, st: &State) {
        let np = self.np;
        let sched = |id: usize| (MOVER_BASE..GROUND).contains(&id) && self.set.movers[id - MOVER_BASE].kind == Kind::Scheduled;
        let mut any = false;
        for c in &self.pairs[..np] {
            if sched(c.a as usize) || sched(c.b as usize) {
                any = true;
                break;
            }
        }
        if !any {
            return;
        }
        // Group 0 = robot, 1 + k = mover k (simulated ones only matter).
        let group = |id: usize| if id < MOVER_BASE { 0 } else { 1 + (id - MOVER_BASE) };
        let mut mass = [f32::INFINITY; 1 + MAX_MOVERS];
        mass[0] = m.total_mass();
        for k in 0..self.n {
            let im = self.set.movers[k].inv_mass;
            if im > 0.0 {
                mass[1 + k] = 1.0 / im;
            }
        }
        let g = m.settings.gravity.length();
        let mut hinges = [None; MAX_MOVERS];
        let mut centres = [Vec2::ZERO; MAX_MOVERS];
        for k in 0..self.n {
            centres[k] = self.pose[k].c;
            let ms = &self.set.movers[k];
            let h = hinge_of(ms);
            if h.ok {
                let a = self.pins[k].angle;
                hinges[k] = Some(HingeHold {
                    pivot: h.pivot,
                    at_lo: ms.has_limit && a <= ms.lo + WEDGE_LIMIT_TOL,
                    at_hi: ms.has_limit && a >= ms.hi - WEDGE_LIMIT_TOL,
                });
            }
        }
        let ctx = WedgeCtx {
            pairs: &self.pairs[..np],
            robot_terrain: &st.contacts[..st.nc],
            sched: &sched,
            group: &group,
            mass: &mass,
            hinges: &hinges,
            centres: &centres,
        };
        let mut caps = [f32::INFINITY; MAX_PAIR_CONTACTS];
        for (k, c) in self.pairs[..np].iter().enumerate() {
            let (a, b) = (c.a as usize, c.b as usize);
            let (target, d) = if sched(b) && !sched(a) && a != GROUND {
                (group(a), c.n)
            } else if sched(a) && !sched(b) && b != GROUND {
                (group(b), -c.n)
            } else {
                continue;
            };
            let at = ctx.anchor(c, target);
            if c.sep < -WEDGE_DEEP && target > 0 && hinges[(target - 1) & MOVER_MASK].is_some() {
                // A pinned part already deep inside: it got there by being
                // squeezed, and cannot get out of the way.
                caps[k] = WEDGE_WEIGHTS * g * mass[target];
            } else if let Some(held) = ctx.held(target, d, at, 1 << target) {
                caps[k] = WEDGE_WEIGHTS * g * held;
            }
        }
        for (c, cap) in self.pairs[..np].iter_mut().zip(caps) {
            c.max_force = cap;
        }
    }

    // ------------------------------------------------------------- solver

    /// Per step: contact masses and lever arms, hinge anchors and masses;
    /// warm-start impulses rescaled by `ratio` (new / old sub-step length).
    #[inline(never)]
    pub fn prepare(&mut self, m: &RobotModel, st: &State, h: f32, ratio: f32) {
        let rescale = ratio != 1.0;
        for k in 0..self.np {
            let mut c = self.pairs[k];
            let (a, b) = (c.a as usize, c.b as usize);
            let ia = self.inv_of(st, a);
            let ib = self.inv_of(st, b);
            let rad_a = self.radius_of(m, a);
            let rad_b = self.radius_of(m, b);
            let ra = c.ra0 - c.n * rad_a;
            let rb = if b == GROUND { Vec2::ZERO } else { c.rb0 + c.n * rad_b };
            let tg = c.n.right_perp();
            c.rna = ra.cross(c.n);
            c.rnb = rb.cross(c.n);
            c.rta = ra.cross(tg);
            c.rtb = rb.cross(tg);
            let kn = ia.m + ib.m + ia.i * c.rna * c.rna + ib.i * c.rnb * c.rnb;
            let kt = ia.m + ib.m + ia.i * c.rta * c.rta + ib.i * c.rtb * c.rtb;
            c.normal_mass = if kn > 0.0 { 1.0 / kn } else { 0.0 };
            c.tangent_mass = if kt > 0.0 { 1.0 / kt } else { 0.0 };
            c.rn0a = (c.ra0.dot(c.n), c.ra0.cross(c.n));
            c.rn0b = (c.rb0.dot(c.n), c.rb0.cross(c.n));
            c.sep_adj = c.sep - c.rn0a.0 + c.rn0b.0;
            let ki = ia.i + ib.i;
            c.roll_mass = if c.roll > 0.0 && ki > 0.0 { 1.0 / ki } else { 0.0 };
            if rescale {
                c.ni *= ratio;
                c.ti *= ratio;
                c.ri *= ratio;
            }
            c.max_ni = c.max_force * h;
            if c.ni > c.max_ni {
                c.ni = c.max_ni;
            }
            self.pairs[k] = c;
        }
        for k in 0..self.n {
            let ms = &self.set.movers[k];
            let MoverStaticHinge { pivot, ok } = hinge_of(ms);
            if !ok {
                continue;
            }
            let p = self.pose[k];
            let inv = self.inv[k];
            let pin = &mut self.pins[k];
            pin.r0 = p.q.rotate(ms.pin);
            pin.r = pin.r0;
            pin.dc = p.c - pivot;
            pin.axial_mass = if inv.i > 0.0 { 1.0 / inv.i } else { 0.0 };
            pin.kinv = pin_kinv(inv, pin.r0);
            pin.damp_ms = 0.0;
            pin.damp_is = 0.0;
            if ms.damping > 0.0 && pin.axial_mass > 0.0 {
                // Implicit damper (Catto's soft constraint with k = 0).
                let gm = pin.axial_mass / (h * ms.damping);
                pin.damp_ms = 1.0 / (1.0 + gm);
                pin.damp_is = gm / (1.0 + gm);
            } else {
                pin.damp = 0.0;
            }
            if rescale {
                pin.lin *= ratio;
                pin.damp *= ratio;
                pin.lower *= ratio;
                pin.upper *= ratio;
            }
            if !ms.has_limit {
                pin.lower = 0.0;
                pin.upper = 0.0;
            }
        }
    }

    #[inline(always)]
    fn inv_of(&self, st: &State, id: usize) -> InvMass {
        if id < MOVER_BASE {
            st.inv[id & BODY_MASK]
        } else if id < GROUND {
            self.inv[(id - MOVER_BASE) & MOVER_MASK]
        } else {
            InvMass::default()
        }
    }

    #[inline(always)]
    fn radius_of(&self, m: &RobotModel, id: usize) -> f32 {
        if id < MOVER_BASE {
            m.bodies[id].radius
        } else if id < GROUND {
            self.set.movers[id - MOVER_BASE].radius
        } else {
            0.0
        }
    }

    #[inline(always)]
    fn load(&self, st: &State, id: usize) -> (Vel, InvMass, Delta) {
        if id < MOVER_BASE {
            let i = id & BODY_MASK;
            (st.vel[i], st.inv[i], st.delta[i])
        } else if id < GROUND {
            let k = (id - MOVER_BASE) & MOVER_MASK;
            (self.vel[k], self.inv[k], self.delta[k])
        } else {
            (Vel::default(), InvMass::default(), IDENTITY_DELTA)
        }
    }

    #[inline(always)]
    fn store(&mut self, st: &mut State, id: usize, v: Vel) {
        if id < MOVER_BASE {
            st.vel[id & BODY_MASK] = v;
        } else if id < GROUND {
            self.vel[(id - MOVER_BASE) & MOVER_MASK] = v;
        }
    }

    /// Start of a sub-step: gravity and speed caps for hinged and loose
    /// movers (scheduled ones keep their velocity), then the warm start of
    /// hinges and contacts.
    #[inline(never)]
    pub fn integrate_velocities_and_warm(&mut self, st: &mut State, s: &Settings, h: f32) {
        let vmax2 = s.max_linear_speed * s.max_linear_speed;
        let wmax = s.max_angular_speed;
        for k in 0..self.n {
            if self.set.movers[k].kind == Kind::Scheduled {
                continue;
            }
            let vel = self.vel[k];
            let mut v = vel.v + s.gravity * h;
            let v2 = v.length_squared();
            if v2 > vmax2 {
                v *= s.max_linear_speed / v2.sqrt();
            }
            self.vel[k] = Vel {
                v,
                w: clampf(vel.w, -wmax, wmax),
                _pad: 0.0,
            };
        }
        for k in 0..self.n {
            if self.set.movers[k].kind != Kind::Hinge {
                continue;
            }
            let pin = self.pins[k];
            let inv = self.inv[k];
            let axial = pin.damp + pin.lower - pin.upper;
            let vel = &mut self.vel[k];
            vel.v += pin.lin * inv.m;
            vel.w += inv.i * (pin.r.cross(pin.lin) + axial);
        }
        for k in 0..self.np {
            let c = self.pairs[k];
            let (a, b) = (c.a as usize, c.b as usize);
            let (mut va, ia, _) = self.load(st, a);
            let (mut vb, ib, _) = self.load(st, b);
            let p = c.n * c.ni + c.n.right_perp() * c.ti;
            va.v += p * ia.m;
            va.w += ia.i * (c.ni * c.rna + c.ti * c.rta + c.ri);
            vb.v -= p * ib.m;
            vb.w -= ib.i * (c.ni * c.rnb + c.ti * c.rtb + c.ri);
            self.store(st, a, va);
            self.store(st, b, vb);
        }
    }

    /// One pass over the hinges (damper, point constraint, limits).
    #[inline(never)]
    pub fn solve_pins<const USE_BIAS: bool>(&mut self, inv_h: f32, soft: Soft, lsoft: Soft) {
        for k in 0..self.n {
            let ms = &self.set.movers[k];
            if ms.kind != Kind::Hinge {
                continue;
            }
            let InvMass { m: im, i: ii } = self.inv[k];
            let d = self.delta[k];
            let vel = self.vel[k];
            let (mut v, mut w) = (vel.v, vel.w);
            let pin = &mut self.pins[k];

            if pin.damp_ms > 0.0 {
                let imp = -pin.damp_ms * pin.axial_mass * w - pin.damp_is * pin.damp;
                pin.damp += imp;
                w += ii * imp;
            }

            {
                let r = pin.r;
                let cdot = v + cross_sv(w, r);
                let (bias, mscale, iscale) = if USE_BIAS {
                    let sep = d.dp + r + pin.dc;
                    (sep * soft.bias_rate, soft.mass_scale, soft.impulse_scale)
                } else {
                    (Vec2::ZERO, 1.0, 0.0)
                };
                let rhs = cdot + bias;
                let [i11, i12, i22] = pin.kinv;
                let x = Vec2::new(i11 * rhs.x + i12 * rhs.y, i12 * rhs.x + i22 * rhs.y);
                let imp = Vec2::new(-mscale * x.x - iscale * pin.lin.x, -mscale * x.y - iscale * pin.lin.y);
                pin.lin += imp;
                v += imp * im;
                w += ii * r.cross(imp);
            }

            if ms.has_limit {
                let c = pin.angle - ms.lo;
                if !(pin.lower == 0.0 && c > 0.0 && w + c * inv_h >= 0.0) {
                    let (bias, mscale, iscale) = if c > 0.0 {
                        (c * inv_h, 1.0, 0.0)
                    } else if USE_BIAS {
                        (lsoft.bias_rate * c, lsoft.mass_scale, lsoft.impulse_scale)
                    } else {
                        (0.0, 1.0, 0.0)
                    };
                    let imp = -pin.axial_mass * mscale * (w + bias) - iscale * pin.lower;
                    let new = max0(pin.lower + imp);
                    let imp = new - pin.lower;
                    pin.lower = new;
                    w += ii * imp;
                }
                let c = ms.hi - pin.angle;
                if !(pin.upper == 0.0 && c > 0.0 && -w + c * inv_h >= 0.0) {
                    let (bias, mscale, iscale) = if c > 0.0 {
                        (c * inv_h, 1.0, 0.0)
                    } else if USE_BIAS {
                        (lsoft.bias_rate * c, lsoft.mass_scale, lsoft.impulse_scale)
                    } else {
                        (0.0, 1.0, 0.0)
                    };
                    let imp = -pin.axial_mass * mscale * (-w + bias) - iscale * pin.upper;
                    let new = max0(pin.upper + imp);
                    let imp = new - pin.upper;
                    pin.upper = new;
                    w -= ii * imp;
                }
            }
            self.vel[k] = Vel { v, w, _pad: 0.0 };
        }
    }

    /// One pass over the contacts between bodies.
    #[inline(never)]
    pub fn solve_pairs<const USE_BIAS: bool>(&mut self, st: &mut State, inv_h: f32, soft: Soft, push: f32) {
        for k in 0..self.np {
            let mut c = self.pairs[k];
            let (a, b) = (c.a as usize, c.b as usize);
            let (mut va, ia, da) = self.load(st, a);
            let (mut vb, ib, db) = self.load(st, b);
            let sep = c.sep_adj + (da.dp - db.dp).dot(c.n) + da.dq.c * c.rn0a.0 + da.dq.s * c.rn0a.1
                - (db.dq.c * c.rn0b.0 + db.dq.s * c.rn0b.1);
            let vn = va.v.dot(c.n) + va.w * c.rna - (vb.v.dot(c.n) + vb.w * c.rnb);
            if !(c.ni == 0.0 && sep > 0.0 && vn + sep * inv_h >= 0.0) {
                let (bias, mscale, iscale) = if sep > 0.0 {
                    (sep * inv_h, 1.0, 0.0)
                } else if USE_BIAS {
                    (clampf(soft.bias_rate * sep, -push, 0.0), soft.mass_scale, soft.impulse_scale)
                } else {
                    (0.0, 1.0, 0.0)
                };
                let imp = -c.normal_mass * mscale * (vn + bias) - iscale * c.ni;
                let new = max0(c.ni + imp).min(c.max_ni);
                let imp = new - c.ni;
                c.ni = new;
                va.v += c.n * (imp * ia.m);
                va.w += imp * ia.i * c.rna;
                vb.v -= c.n * (imp * ib.m);
                vb.w -= imp * ib.i * c.rnb;
            }
            if c.ni != 0.0 || c.ti != 0.0 {
                let tg = c.n.right_perp();
                let vt = va.v.dot(tg) + va.w * c.rta - (vb.v.dot(tg) + vb.w * c.rtb);
                let imp = -c.tangent_mass * vt;
                let maxf = c.friction * c.ni;
                let new = clampf(c.ti + imp, -maxf, maxf);
                let imp = new - c.ti;
                c.ti = new;
                va.v += tg * (imp * ia.m);
                va.w += imp * ia.i * c.rta;
                vb.v -= tg * (imp * ib.m);
                vb.w -= imp * ib.i * c.rtb;
            }
            if c.roll_mass > 0.0 && (c.ni != 0.0 || c.ri != 0.0) {
                let imp = -c.roll_mass * (va.w - vb.w);
                let maxr = c.roll * c.ni;
                let new = clampf(c.ri + imp, -maxr, maxr);
                let imp = new - c.ri;
                c.ri = new;
                va.w += ia.i * imp;
                vb.w -= ib.i * imp;
            }
            self.pairs[k] = c;
            self.store(st, a, va);
            self.store(st, b, vb);
        }
    }

    /// Position update of every mover and the hinge anchors and angles.
    #[inline(never)]
    pub fn integrate_positions(&mut self, s: &Settings, h: f32) {
        let vmax2 = s.max_linear_speed * s.max_linear_speed;
        let wmax = s.max_angular_speed;
        for k in 0..self.n {
            let vel = self.vel[k];
            let mut v = vel.v;
            let v2 = v.length_squared();
            if v2 > vmax2 {
                v *= s.max_linear_speed / v2.sqrt();
            }
            let w = clampf(vel.w, -wmax, wmax);
            self.vel[k] = Vel { v, w, _pad: 0.0 };
            let d = self.delta[k];
            self.delta[k] = Delta {
                dp: d.dp + v * h,
                dq: d.dq.integrate(w * h),
            };
            if self.set.movers[k].kind == Kind::Hinge {
                let pin = &mut self.pins[k];
                pin.angle += h * w;
                pin.r = self.delta[k].dq.rotate(pin.r0);
                if self.set.movers[k].far_pin {
                    pin.kinv = pin_kinv(self.inv[k], pin.r);
                }
            }
        }
    }

    /// End of a step: hinged and loose movers take their integrated pose;
    /// scheduled movers snap exactly onto their schedule.
    #[inline(never)]
    pub fn finalize(&mut self, s: &Settings) {
        let vmax2 = s.max_linear_speed * s.max_linear_speed;
        for k in 0..self.n {
            let kind = self.set.movers[k].kind;
            if kind == Kind::Scheduled {
                self.place_scheduled(k, self.next[k]);
            } else {
                let vel = &mut self.vel[k];
                let v2 = vel.v.length_squared();
                if v2 > vmax2 {
                    vel.v *= s.max_linear_speed / v2.sqrt();
                }
                vel.w = clampf(vel.w, -s.max_angular_speed, s.max_angular_speed);
                let p = self.pose[k];
                let d = self.delta[k];
                self.pose[k] = Pose {
                    c: p.c + d.dp,
                    q: d.dq.mul(p.q).normalize(),
                };
                if kind == Kind::Hinge {
                    let pin = &mut self.pins[k];
                    let rel = self.pose[k].q.angle();
                    let fixed = pin.angle + wrap_angle(rel - pin.angle);
                    if fixed.is_finite() {
                        pin.angle = fixed;
                    }
                }
            }
            self.delta[k] = IDENTITY_DELTA;
        }
    }

    /// Unwrapped angle of hinge `k` from where it is drawn (0 otherwise).
    pub fn hinge_angle(&self, k: usize) -> f32 {
        if self.set.movers[k].kind == Kind::Hinge {
            self.pins[k].angle
        } else {
            0.0
        }
    }
}

struct MoverStaticHinge {
    pivot: Vec2,
    ok: bool,
}

#[inline]
fn hinge_of(ms: &crate::movers::MoverStatic) -> MoverStaticHinge {
    match ms.def.motion {
        crate::movers::MoverMotion::Hinge { pivot, .. } => MoverStaticHinge { pivot, ok: true },
        _ => MoverStaticHinge {
            pivot: Vec2::ZERO,
            ok: false,
        },
    }
}

/// Fattened bounding boxes of two cores overlap.
#[inline]
fn boxes_overlap(a: &Core, b: &Core, margin: f32) -> bool {
    let ea = a.r + margin;
    let lo_a = a.q0.min(a.q1) - Vec2::new(ea, ea);
    let hi_a = a.q0.max(a.q1) + Vec2::new(ea, ea);
    let lo_b = b.q0.min(b.q1) - Vec2::new(b.r, b.r);
    let hi_b = b.q0.max(b.q1) + Vec2::new(b.r, b.r);
    !(hi_a.x < lo_b.x || hi_b.x < lo_a.x || hi_a.y < lo_b.y || hi_b.y < lo_a.y)
}

/// Writes contacts in (a, b) order, matching warm-start impulses from the
/// previous pass (which is in the same order) by bodies and key.
struct Emitter {
    np: usize,
    cursor: usize,
    old_n: usize,
    touching: u32,
    touch: f32,
}

impl Emitter {
    #[allow(clippy::too_many_arguments)]
    fn emit(
        &mut self,
        pairs: &mut [Pair; MAX_PAIR_CONTACTS],
        cache: &[PairCache; MAX_PAIR_CONTACTS],
        a: usize,
        b: usize,
        cands: &[PairCand],
        friction: f32,
        roll: f32,
        ca: Vec2,
        cb: Vec2,
    ) {
        let key_of = |e: &PairCache| (e.a as usize, e.b as usize);
        while self.cursor < self.old_n && key_of(&cache[self.cursor]) < (a, b) {
            self.cursor += 1;
        }
        let cs = self.cursor;
        let mut ce = cs;
        while ce < self.old_n && key_of(&cache[ce]) == (a, b) {
            ce += 1;
        }
        self.cursor = ce;
        for c in cands {
            if self.np == MAX_PAIR_CONTACTS {
                break;
            }
            let (mut ni, mut ti, mut ri) = (0.0, 0.0, 0.0);
            for e in &cache[cs..ce] {
                if e.key == c.key {
                    ni = e.ni;
                    ti = e.ti;
                    ri = e.ri;
                    break;
                }
            }
            if a < MOVER_BASE && c.sep <= self.touch {
                self.touching |= 1 << a;
            }
            pairs[self.np] = Pair {
                a: a as u8,
                b: b as u8,
                key: c.key,
                n: c.n,
                sep: c.sep,
                ra0: c.pa - ca,
                rb0: if b == GROUND { Vec2::ZERO } else { c.pb - cb },
                friction,
                roll,
                max_force: f32::INFINITY,
                ni,
                ti,
                ri,
                ..Pair::default()
            };
            self.np += 1;
        }
    }
}

/// The wedging rule. A scheduled mover cannot be stopped, so a body caught
/// between it and terrain cannot be both left outside the terrain and
/// moved out of the mover's way. Terrain wins: while the mover pushes a body
/// that terrain holds on the opposite side (directly or through other
/// bodies), each of those contacts pushes with at most this many times the
/// weight of the lightest group in the chain (the robot counts as one, with
/// its whole mass). That is enough to carry and lift what it carries, and
/// small enough that terrain contacts hold it with a small overlap; beyond
/// it the mover gives way and passes through the body, which is pushed out
/// of the mover, at the bounded contact push-out speed, once their cores
/// have passed each other.
pub const WEDGE_WEIGHTS: f32 = 2.0;
/// Two normals oppose each other when their dot product is below −this.
pub const WEDGE_COS: f32 = 0.25;
/// Longest chain of bodies followed from the mover to the terrain.
const WEDGE_DEPTH: u32 = 4;
/// A hinged mover's contact with a scheduled one deeper than this (m) is
/// capped too.
const WEDGE_DEEP: f32 = 0.05;
/// A hinge within this angle (rad) of a limit is at it.
const WEDGE_LIMIT_TOL: f32 = 0.05;

#[derive(Clone, Copy)]
struct HingeHold {
    pivot: Vec2,
    at_lo: bool,
    at_hi: bool,
}

struct WedgeCtx<'a, S: Fn(usize) -> bool, G: Fn(usize) -> usize> {
    pairs: &'a [Pair],
    robot_terrain: &'a [super::Contact],
    sched: &'a S,
    group: &'a G,
    mass: &'a [f32; 1 + MAX_MOVERS],
    hinges: &'a [Option<HingeHold>; MAX_MOVERS],
    centres: &'a [Vec2; MAX_MOVERS],
}

impl<S: Fn(usize) -> bool, G: Fn(usize) -> usize> WedgeCtx<'_, S, G> {
    /// Where contact `c` touches group `g`'s core (only needed for movers).
    fn anchor(&self, c: &Pair, g: usize) -> Vec2 {
        if g == 0 {
            return Vec2::ZERO;
        }
        let k = (g - 1) & MOVER_MASK;
        if (self.group)(c.a as usize) == g {
            self.centres[k] + c.ra0
        } else {
            self.centres[k] + c.rb0
        }
    }

    /// If group `g`, pushed along `d` at `at`, is held against it by
    /// terrain (directly or through other groups not in `seen`) or by its
    /// own pivot or limits: the smallest mass along the chain.
    fn held(&self, g: usize, d: Vec2, at: Vec2, seen: u32) -> Option<f32> {
        let opposes = |n: Vec2| n.dot(d) < -WEDGE_COS;
        if g == 0 && self.robot_terrain.iter().any(|c| opposes(c.n)) {
            return Some(self.mass[0]);
        }
        if g > 0
            && let Some(hh) = self.hinges[(g - 1) & MOVER_MASK]
        {
            let arm = at - hh.pivot;
            let len = arm.length();
            // Sine of the angle between the arm and the push (its sign is
            // the sense in which the push turns the hinge).
            let turn = if len > 1e-6 { arm.cross(d) / len } else { 0.0 };
            if turn.abs() < WEDGE_COS || (hh.at_lo && turn < 0.0) || (hh.at_hi && turn > 0.0) {
                return Some(self.mass[g]);
            }
        }
        let mut best: Option<f32> = None;
        for c in self.pairs {
            let (a, b) = (c.a as usize, c.b as usize);
            // `n` points from the other body into `g`.
            let (other, n) = if (self.group)(a) == g && a < GROUND {
                (b, c.n)
            } else if b < GROUND && (self.group)(b) == g {
                (a, -c.n)
            } else {
                continue;
            };
            if !opposes(n) {
                continue;
            }
            if other == GROUND {
                return Some(self.mass[g]);
            }
            if (self.sched)(other) {
                continue;
            }
            let h = (self.group)(other);
            if h == g || seen & (1 << h) != 0 || seen.count_ones() > WEDGE_DEPTH {
                continue;
            }
            if let Some(mh) = self.held(h, d, self.anchor(c, h), seen | (1 << h)) {
                let m = self.mass[g].min(mh);
                best = Some(best.map_or(m, |b: f32| b.min(m)));
            }
        }
        best
    }
}
