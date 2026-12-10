//! Structure changes (evolving bodies, stage 2): makes a new body from an
//! existing one by one change. The contract is the module documentation of
//! `tobor_model::search`; this module fixes the details it leaves open.
//!
//! # How a change is chosen
//!
//! [`mutate`] lists the kinds of change that are switched on and have at
//! least one place to apply on the body (see each kind below), picks one
//! uniformly, then picks a place and the change's random details. The
//! candidate body is then checked (see *Checks*). A candidate that fails is
//! dropped and another place or other details are drawn, up to
//! [`ATTEMPTS_PER_KIND`] times; when a kind runs out of attempts it is
//! struck off and another kind is drawn uniformly from the rest. `None`
//! only when every kind is struck off. Everything comes from a small
//! generator seeded by `seed`, so the same arguments give the same result.
//!
//! # Structure, found on the body being changed
//!
//! The bridge tree, closed loops and the mirror pairs are found on `body`
//! exactly as stage 1 finds them on a design (`Morph::new`, with the mirror
//! line through the centre of the core part). A part's *parent hinge* is the
//! joint by which its bridge-tree component hangs from its parent; a part in
//! a closed loop has none. A part's *mirror* is its partner, itself when it
//! is self-mirrored, or none.
//!
//! # Locks
//!
//! A part in `config.locked_parts` (with mirroring on: or whose partner is
//! locked) keeps everything that is its own: shape, size, density, friction,
//! its hinges (with their motors and limits) and its sensors. Nothing is
//! added to it, it is never removed, split, resized or copied (nor is a limb
//! containing it), and no leaf hanging from it is removed. It may still be
//! moved rigidly, when an unlocked bone it hangs from changes length (as in
//! stage 1).
//!
//! # The kinds
//!
//! New parts, joints and sensors get ids one above the largest of their
//! kind in `body` and in `design` (so an id of the design is never reused
//! for something else after it was removed), counting up, and are appended
//! in the order they are made. Survivors keep their ids and their order.
//! An id that an earlier change created and a later one removed may be
//! given out again (the contract only asks for ids above the parent's).
//! Every new joint has the part it is added to as `a` and the new part as
//! `b`, except a copied limb's hinge, which keeps the original's order.
//!
//! - **grow.** A new bone on a new servo. Where: an unlocked capsule's *tip*
//!   (its end away from its parent hinge); for the core, or a part in a
//!   closed loop, either end, a point along its axis (uniform in 10–90 %)
//!   or, for a self-mirrored part whose axis crosses the mirror line, the
//!   point on the line (each of these equally likely);
//!   an unlocked circle only if it is the core or hangs by a limited joint
//!   (never a wheel on a free spin), at its centre. Direction: continuing
//!   the bone outward (only at an end) or hanging straight down, then, half
//!   the time, turned by up to ±0.4 rad. Length 40–85 % of the part's
//!   length (a circle's diameter), radius 50–100 % of its radius but at most
//!   0.4 × the new length, the part's density and friction, never fragile.
//!   Limits: `min` in −1.2..−0.5 and `max` in 0.5..1.2 rad, drawn
//!   separately. Motor: see *New motors*.
//! - **remove.** A part that is not the core, is touched by exactly one
//!   joint (so nothing hangs beyond it) and is unlocked and hangs from an
//!   unlocked part. Its hinge and its sensors go with it. Not made when the
//!   body would have no driven joint or no rangefinder left (when it had
//!   one).
//! - **split.** An unlocked capsule that is not the core and not in a closed
//!   loop, at least twice the shortest allowed bone. The cut is at 40–60 %
//!   of its length measured from the end nearer its parent hinge (exactly
//!   the middle for a self-mirrored part that is not vertical). The near
//!   half keeps the id, the end and the parent hinge; the far half is a new
//!   part with the same radius, density, friction and fragility. Every
//!   other hinge on the part whose anchor projects beyond the cut moves to
//!   the far half (same joint id, same motor and limits), and so does every
//!   rangefinder whose origin does. A contact sensor goes with the half that
//!   reaches lower in the rest pose (ground contact is what it is for). The
//!   new servo between the halves has the limits of *grow*.
//! - **copy_limb.** A limb is a part whose parent hinge is a bridge, with
//!   everything beyond that hinge; it, and the part it hangs from, must be
//!   unlocked. The copy (new ids for parts, joints and sensors, motors and
//!   limits unchanged) hangs from the same part. Placement: on a capsule,
//!   the hinge moves to a uniform point along the axis (keeping its offset
//!   from the axis) and, 40 % of the time, the copy is also turned about its
//!   hinge by 0.3–0.8 rad either way; on a circle, it is turned about the
//!   circle's centre by 0.5–2.5 rad either way. A placement that would be
//!   (nearly) the original's (moved less than 15 % of the parent's length
//!   and turned less than 0.3 rad) gets a turn of 0.3–0.8 rad.
//! - **wheels.** A circle on a new spin motor without limits. Where: as for
//!   *grow*, but never on a circle; the wheel's centre is the hinge. Radius:
//!   70–110 % of the body's existing wheels (median), else 1.3–2.5 × the
//!   part's radius. The part's density, friction at least 1.0.
//! - **sensors.** One of the following, uniformly among those possible: add
//!   a contact sensor to an unlocked part that has none; add a rangefinder
//!   to the (unlocked) core: at the origin of one of the core's
//!   rangefinders (else at the core's front edge), pointing into the middle
//!   of the widest gap between the core's rangefinder directions and the
//!   bounds −1.5 and +0.2 rad (forward to almost straight down), with the
//!   median range of the body's rangefinders (else 2.5 design scales); or
//!   remove a sensor on an unlocked part (never the last rangefinder).
//! - **resize.** An unlocked part's length (capsules outside closed loops)
//!   or radius, times or divided by a factor in 1.1–1.35, through stage 1's
//!   machinery (`Morph::body`), so every hinge and rangefinder stays
//!   attached and everything beyond the bone moves with it. A radius never
//!   shrinks below the reach of a hinge on the part, so the factor recorded
//!   in `BodyChange::Resize` is the one that resulted.
//!
//! # New motors and the power budget
//!
//! A new servo's torque is `ratio × M × g × R`, with `M` the mass the hinge
//! carries (the new bone, or for a split the far half with everything
//! hanging from it), `R` the distance from the hinge to that mass's centre,
//! and `ratio` the median of the same quotient over the body's servos that
//! are bridges (6 if there are none); its speed is the median servo speed (8
//! rad/s if none). A new spin motor's torque is the median torque per metre
//! of wheel radius of the body's spin motors times the new radius (else
//! `0.3 × body mass × g × radius`), its speed their median (else 10 rad/s).
//!
//! Then the total power is rebalanced: if it is above the budget's cap
//! (`budget.power ×` the design's), every unlocked driven joint's torque
//! (new ones included) is multiplied by one factor that brings it just
//! under the cap. If a change removed motors, the power freed is handed back
//! the same way: every remaining unlocked torque is scaled up so the total
//! returns to the parent's (never above the cap, never a torque above
//! `MAX_TORQUE`). So at the cap, adding a motor shares the same power among
//! more motors, and growing then removing a part gives the parent's motors
//! back. Joints touching a locked part never change.
//!
//! # Mirroring (`config.mirror`)
//!
//! A change on a part with a partner is made on the partner too, reflected
//! across the mirror line: a grown bone or wheel is reflected (limits
//! reflected: `min' = −max`, `max' = −min`; motor identical); a split is made
//! at the same fraction; a copied limb is the partner's limb copied with the
//! reflected placement (so a limb whose own parts are not symmetric, like
//! the Walker's forward-pointing feet, stays as it is); a resize uses the
//! pair's shared stage 1 value; a removed leaf or sensor takes its mirror
//! image with it. A change on a self-mirrored part is a single change when
//! what it adds is itself self-mirrored (a vertical bone or a wheel on the
//! line, a contact sensor, a split of a vertical bone, or a split exactly in
//! the middle of a horizontal one); otherwise it is made twice, the second
//! the reflection of the first. `Mutation::changes` then holds both (for a
//! copied self-mirrored limb, both name the same `from`).
//! Exception: a rangefinder added to the core is never mirrored, because a
//! robot always travels toward +x and looks ahead (as every starter robot
//! does). A part with no mirror (for example the Walker's feet, which both
//! point forward) changes alone. After the change, the pairs are found
//! again on the new body: every pair whose two parts survive must still be
//! a pair, every self-mirrored survivor must still be self-mirrored or
//! paired, and every part added on a part that had a mirror must be
//! self-mirrored or paired; otherwise the candidate is dropped.
//!
//! # Checks on every candidate
//!
//! - `validate_robot` without errors; differs from `body`; same id, name and
//!   core.
//! - At most `design parts + max_new_parts` parts (and the limits).
//! - Keeps a driven joint and a rangefinder if `body` had them.
//! - Budgets against `design`: bounding box at most `budget.size ×` the
//!   design's width and height; mass within `design / budget.mass ..=
//!   design × budget.mass`; power at most `budget.power ×` the design's.
//! - Every hinge that sat on both its parts (within each part's radius of
//!   its axis or centre) in `body`, and every new hinge, still does.
//! - Every new or reshaped part: radius between `max(MIN_RADIUS, 0.5 ×` the
//!   design's thinnest radius`)` and `1.5 ×` the design's thickest; a capsule
//!   at least `max(radius, 0.04 × design scale)` long and at most the
//!   design's larger bounding-box side.
//! - Locks and mirror pairs as above.

use crate::{Morph, axis_distance, motor_power, reflect, robot_stats, shape_mirrors, wrap};
use std::collections::HashMap;
use std::f32::consts::PI;
use tobor_model::limits::{MAX_PARTS, MAX_RADIUS, MAX_RANGE, MAX_SENSORS, MAX_TORQUE, MIN_RADIUS};
use tobor_model::{
    AngleLimits, BodyBudget, BodyChange, BodySearchConfig, BodyStats, BodyTuning, GRAVITY, JointSpec, MotorSpec,
    PartId, PartShape, PartSpec, RobotSpec, SensorSpec, Vec2, has_errors, validate_robot,
};

/// Candidates tried per kind of change before the kind is struck off.
pub const ATTEMPTS_PER_KIND: usize = 24;
/// Range of a resize factor (applied as a multiplier or a divisor).
const RESIZE_FACTOR: (f32, f32) = (1.1, 1.35);
/// Tolerance on "a hinge sits on a part", relative to the radius, plus an
/// absolute slack, metres.
const ATTACH_REL: f32 = 1e-4;
const ATTACH_ABS: f32 = 1e-5;

/// A body made from another by one change (two when a mirror pair changed
/// together).
#[derive(Debug, Clone, PartialEq)]
pub struct Mutation {
    /// The new body. Same `id`, `name` and `core` as the body it was made
    /// from.
    pub robot: RobotSpec,
    /// What changed, in the new body's ids.
    pub changes: Vec<BodyChange>,
}

/// The kinds of change, in `StructureChanges` order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Grow,
    Remove,
    Split,
    CopyLimb,
    Wheel,
    Sensor,
    Resize,
}

impl Kind {
    pub const ALL: [Kind; 7] = [
        Kind::Grow,
        Kind::Remove,
        Kind::Split,
        Kind::CopyLimb,
        Kind::Wheel,
        Kind::Sensor,
        Kind::Resize,
    ];

    /// The kind a `BodyChange` belongs to.
    pub fn of(change: &BodyChange) -> Kind {
        match change {
            BodyChange::Grow { .. } => Kind::Grow,
            BodyChange::Remove { .. } => Kind::Remove,
            BodyChange::Split { .. } => Kind::Split,
            BodyChange::CopyLimb { .. } => Kind::CopyLimb,
            BodyChange::Wheel { .. } => Kind::Wheel,
            BodyChange::AddSensor { .. } | BodyChange::RemoveSensor { .. } => Kind::Sensor,
            BodyChange::Resize { .. } => Kind::Resize,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Kind::Grow => "grow",
            Kind::Remove => "remove",
            Kind::Split => "split",
            Kind::CopyLimb => "copy_limb",
            Kind::Wheel => "wheels",
            Kind::Sensor => "sensors",
            Kind::Resize => "resize",
        }
    }

    fn enabled(self, config: &BodySearchConfig) -> bool {
        let c = &config.changes;
        match self {
            Kind::Grow => c.grow,
            Kind::Remove => c.remove,
            Kind::Split => c.split,
            Kind::CopyLimb => c.copy_limb,
            Kind::Wheel => c.wheels,
            Kind::Sensor => c.sensors,
            Kind::Resize => c.resize,
        }
    }
}

/// One random change of `body`, which is `design` or was made from it by
/// earlier changes.
///
/// Guarantees:
///
/// - Deterministic: the same arguments give the same result.
/// - The new body passes `validate_robot` without errors and differs from
///   `body`.
/// - Parts, joints and sensors that survive keep their ids and their
///   relative order; new ones get ids larger than every id of their kind in
///   `body` and come after the survivors.
/// - Only the kinds of change switched on in `config.changes` are made;
///   `config.locked_parts`, `config.mirror`, `config.budget` (multiples of
///   `design`'s size, mass and motor power) and `config.max_new_parts`
///   (counted against `design`) are respected.
///
/// `None` when no allowed change fits.
pub fn mutate(design: &RobotSpec, body: &RobotSpec, config: &BodySearchConfig, seed: u64) -> Option<Mutation> {
    let ctx = Ctx::new(design, body, config)?;
    let mut rng = Rng::new(seed);
    let mut kinds: Vec<Kind> = Kind::ALL
        .iter()
        .copied()
        .filter(|&k| k.enabled(config) && ctx.applies(k))
        .collect();
    while !kinds.is_empty() {
        let pick = rng.below(kinds.len());
        let kind = kinds[pick];
        for _ in 0..ATTEMPTS_PER_KIND {
            if let Some(draft) = ctx.attempt(kind, &mut rng)
                && let Some(m) = ctx.finish(draft)
            {
                return Some(m);
            }
        }
        kinds.remove(pick);
    }
    None
}

// ---------------------------------------------------------------------------
// Random numbers.

/// SplitMix64: small, fast and the same everywhere.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Rng {
        Rng(seed ^ 0x6A09_E667_F3BC_C909)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in [0, 1).
    fn unit(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }

    fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.unit()
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n.max(1) as u64) as usize
    }

    fn chance(&mut self, p: f32) -> bool {
        self.unit() < p
    }

    fn sign(&mut self) -> f32 {
        if self.chance(0.5) { 1.0 } else { -1.0 }
    }

    fn pick<T: Copy>(&mut self, v: &[T]) -> T {
        v[self.below(v.len())]
    }
}

// ---------------------------------------------------------------------------
// Geometry helpers.

fn rot(v: Vec2, theta: f32) -> Vec2 {
    let (s, c) = theta.sin_cos();
    Vec2::new(v.x * c - v.y * s, v.x * s + v.y * c)
}

fn part_mass(p: &PartSpec) -> f32 {
    p.density * p.shape.area()
}

fn capsule_len(shape: &PartShape) -> Option<f32> {
    match *shape {
        PartShape::Capsule { a, b, .. } => Some(a.distance(b)),
        PartShape::Circle { .. } => None,
    }
}

/// Position along a capsule's axis of the projection of `p`, as a fraction
/// of the length measured from `from` toward `to` (not clamped).
fn project(from: Vec2, to: Vec2, p: Vec2) -> f32 {
    let d = to - from;
    let l2 = d.dot(d);
    if l2 > 0.0 { (p - from).dot(d) / l2 } else { 0.0 }
}

fn attached(robot: &RobotSpec, j: &JointSpec) -> bool {
    [j.a, j.b].iter().all(|&id| {
        robot.part(id).is_some_and(|p| {
            let r = p.shape.radius();
            axis_distance(&p.shape, j.anchor) <= r * (1.0 + ATTACH_REL) + ATTACH_ABS
        })
    })
}

fn reflect_shape(s: &PartShape, xc: f32) -> PartShape {
    match *s {
        PartShape::Capsule { a, b, radius } => PartShape::Capsule {
            a: reflect(a, xc),
            b: reflect(b, xc),
            radius,
        },
        PartShape::Circle { center, radius } => PartShape::Circle {
            center: reflect(center, xc),
            radius,
        },
    }
}

fn reflect_limits(l: Option<AngleLimits>) -> Option<AngleLimits> {
    l.map(|l| AngleLimits { min: -l.max, max: -l.min })
}

fn median(mut v: Vec<f32>) -> Option<f32> {
    v.retain(|x| x.is_finite());
    if v.is_empty() {
        return None;
    }
    v.sort_by(|a, b| a.total_cmp(b));
    let n = v.len();
    Some(if n % 2 == 1 { v[n / 2] } else { 0.5 * (v[n / 2 - 1] + v[n / 2]) })
}

fn torque_speed(m: &MotorSpec) -> Option<(f32, f32)> {
    match *m {
        MotorSpec::Servo { max_torque, max_speed } | MotorSpec::Spin { max_torque, max_speed } => {
            Some((max_torque, max_speed))
        }
        MotorSpec::Passive { .. } => None,
    }
}

/// A rigid motion: rotate by `theta` about `from`, then move `from` to `to`.
#[derive(Debug, Clone, Copy)]
struct Rigid {
    from: Vec2,
    to: Vec2,
    theta: f32,
}

impl Rigid {
    fn point(&self, p: Vec2) -> Vec2 {
        self.to + rot(p - self.from, self.theta)
    }

    fn shape(&self, s: &PartShape) -> PartShape {
        match *s {
            PartShape::Capsule { a, b, radius } => PartShape::Capsule {
                a: self.point(a),
                b: self.point(b),
                radius,
            },
            PartShape::Circle { center, radius } => PartShape::Circle {
                center: self.point(center),
                radius,
            },
        }
    }
}

/// Mirror pairs (by id) and self-mirrored parts (by id) of a robot, found as
/// stage 1 finds them.
fn symmetry(robot: &RobotSpec) -> (Vec<[PartId; 2]>, Vec<PartId>) {
    let Some(core) = robot.part(robot.core) else {
        return (Vec::new(), Vec::new());
    };
    let xc = core.shape.center().x;
    let morph = Morph::new(robot, &analysis_tuning(true));
    let selfs = robot
        .parts
        .iter()
        .filter(|p| shape_mirrors(&p.shape, &p.shape, xc))
        .map(|p| p.id)
        .collect();
    (morph.pairs().to_vec(), selfs)
}

fn analysis_tuning(mirror: bool) -> BodyTuning {
    BodyTuning {
        range: 0.3,
        lengths: false,
        radii: false,
        densities: false,
        motors: false,
        joint_limits: false,
        sensors: false,
        mirror,
        locked_parts: Vec::new(),
        locked_joints: Vec::new(),
        locked_sensors: Vec::new(),
        budget: BodyBudget { size: 4.0, mass: 4.0, power: 4.0 },
    }
}

// ---------------------------------------------------------------------------
// The body being changed.

struct Ctx<'a> {
    design: &'a RobotSpec,
    body: &'a RobotSpec,
    config: &'a BodySearchConfig,
    design_stats: BodyStats,
    mirror: bool,
    xc: f32,
    core: usize,
    index: HashMap<PartId, usize>,
    /// Per part: the joint (index) by which it hangs from its parent, when
    /// its component is a single part.
    parent_joint: Vec<Option<usize>>,
    /// Per part: the part on the other side of `parent_joint`.
    parent_part: Vec<Option<usize>>,
    in_loop: Vec<bool>,
    /// Per component: the parts of its whole subtree.
    subtree: Vec<Vec<usize>>,
    comp_of: Vec<usize>,
    /// Per component: (joint, part inside, part outside) of its parent hinge.
    comp_hinge: Vec<Option<(usize, usize, usize)>>,
    partner: Vec<Option<usize>>,
    self_mirror: Vec<bool>,
    locked: Vec<bool>,
    pairs: Vec<[PartId; 2]>,
    selfs: Vec<PartId>,
    /// Size sanity bounds (see the module docs).
    min_radius: f32,
    max_radius: f32,
    min_len_abs: f32,
    max_len: f32,
    servo_ratio: f32,
    servo_speed: f32,
    /// Torque per metre of wheel radius, and speed, of new spin motors;
    /// `None` = no spin motors yet.
    spin_ref: Option<(f32, f32)>,
    wheel_radius: Option<f32>,
    next_part: u32,
    next_joint: u32,
    next_sensor: u32,
}

/// A candidate body under construction.
struct Draft {
    robot: RobotSpec,
    changes: Vec<BodyChange>,
    /// New or reshaped parts (size sanity checks).
    touched: Vec<PartId>,
    /// Parts that must come out self-mirrored or paired (mirroring on).
    sym: Vec<PartId>,
    next_part: u32,
    next_joint: u32,
    next_sensor: u32,
}

impl Draft {
    fn part_id(&mut self) -> u32 {
        let id = self.next_part;
        self.next_part += 1;
        id
    }
    fn joint_id(&mut self) -> u32 {
        let id = self.next_joint;
        self.next_joint += 1;
        id
    }
    fn sensor_id(&mut self) -> u32 {
        let id = self.next_sensor;
        self.next_sensor += 1;
        id
    }
    fn part(&self, id: PartId) -> &PartSpec {
        self.robot.part(id).expect("part in draft")
    }
}

impl<'a> Ctx<'a> {
    fn new(design: &'a RobotSpec, body: &'a RobotSpec, config: &'a BodySearchConfig) -> Option<Ctx<'a>> {
        let core = body.part_index(body.core)?;
        let n = body.parts.len();
        let mut index = HashMap::new();
        for (i, p) in body.parts.iter().enumerate() {
            index.entry(p.id).or_insert(i);
        }
        let morph = Morph::new(body, &analysis_tuning(config.mirror));
        let comps = &morph.comps;
        let comp_of = morph.comp_of.clone();
        let joint_parts = |k: usize| -> Option<(usize, usize)> {
            let j = &body.joints[k];
            match (index.get(&j.a), index.get(&j.b)) {
                (Some(&a), Some(&b)) if a != b => Some((a, b)),
                _ => None,
            }
        };

        let mut parent_joint = vec![None; n];
        let mut parent_part = vec![None; n];
        let mut in_loop = vec![false; n];
        let mut comp_hinge = vec![None; comps.len()];
        let mut children: Vec<Vec<usize>> = vec![Vec::new(); comps.len()];
        for (ci, c) in comps.iter().enumerate() {
            if c.parts.len() > 1 {
                for &p in &c.parts {
                    in_loop[p] = true;
                }
            }
            if let Some(k) = c.parent_joint
                && let Some((a, b)) = joint_parts(k)
            {
                let (inside, outside) = if comp_of[a] == ci { (a, b) } else { (b, a) };
                comp_hinge[ci] = Some((k, inside, outside));
                children[comp_of[outside]].push(ci);
                if c.parts.len() == 1 {
                    parent_joint[inside] = Some(k);
                    parent_part[inside] = Some(outside);
                }
            }
        }
        // Subtrees, deepest first (components are in breadth-first order).
        let mut subtree: Vec<Vec<usize>> = comps.iter().map(|c| c.parts.clone()).collect();
        for ci in (0..comps.len()).rev() {
            let mut all = subtree[ci].clone();
            for &ch in &children[ci] {
                all.extend(subtree[ch].iter().copied());
            }
            subtree[ci] = all;
        }

        let xc = body.parts[core].shape.center().x;
        let mut partner = vec![None; n];
        let mut self_mirror = vec![false; n];
        let (pairs, selfs) = if config.mirror { symmetry(body) } else { (Vec::new(), Vec::new()) };
        if config.mirror {
            for [a, b] in &pairs {
                if let (Some(&ia), Some(&ib)) = (index.get(a), index.get(b)) {
                    partner[ia] = Some(ib);
                    partner[ib] = Some(ia);
                }
            }
            for (i, p) in body.parts.iter().enumerate() {
                self_mirror[i] = selfs.contains(&p.id);
            }
        }
        let mut locked: Vec<bool> = body.parts.iter().map(|p| config.locked_parts.contains(&p.id)).collect();
        for i in 0..n {
            if let Some(q) = partner[i]
                && config.locked_parts.contains(&body.parts[q].id)
            {
                locked[i] = true;
            }
        }

        let radii: Vec<f32> = design.parts.iter().map(|p| p.shape.radius()).collect();
        let r_min = radii.iter().copied().fold(f32::INFINITY, f32::min);
        let r_max = radii.iter().copied().fold(0.0f32, f32::max);
        let design_stats = robot_stats(design);
        let min_radius = if r_min.is_finite() { (0.5 * r_min).max(MIN_RADIUS) } else { MIN_RADIUS };
        let max_radius = (1.5 * r_max).clamp(min_radius, MAX_RADIUS);
        let min_len_abs = 0.04 * design.scale();
        let max_len = design_stats.width.max(design_stats.height);

        // New motors are sized from the body's own.
        let mut ratios = Vec::new();
        let mut speeds = Vec::new();
        for (ci, h) in comp_hinge.iter().enumerate() {
            let Some((k, _, _)) = *h else { continue };
            let j = &body.joints[k];
            let MotorSpec::Servo { max_torque, .. } = j.motor else {
                continue;
            };
            let (m, com) = mass_center(body, &subtree[ci]);
            let r = com.distance(j.anchor);
            if m * r > 1e-9 {
                ratios.push(max_torque / (m * GRAVITY * r));
            }
        }
        for j in &body.joints {
            if let MotorSpec::Servo { max_speed, .. } = j.motor {
                speeds.push(max_speed);
            }
        }
        let mut spin_t = Vec::new();
        let mut spin_s = Vec::new();
        let mut wheel_r = Vec::new();
        for j in &body.joints {
            if let MotorSpec::Spin { max_torque, max_speed } = j.motor {
                let wheel = [j.a, j.b]
                    .iter()
                    .filter_map(|id| body.part(*id))
                    .find(|p| matches!(p.shape, PartShape::Circle { .. }));
                if let Some(w) = wheel {
                    spin_t.push(max_torque / w.shape.radius());
                    spin_s.push(max_speed);
                    wheel_r.push(w.shape.radius());
                }
            }
        }
        let spin_ref = median(spin_t).zip(median(spin_s));

        Some(Ctx {
            design,
            body,
            config,
            design_stats,
            mirror: config.mirror,
            xc,
            core,
            parent_joint,
            parent_part,
            in_loop,
            subtree,
            comp_of,
            comp_hinge,
            partner,
            self_mirror,
            locked,
            pairs,
            selfs,
            min_radius,
            max_radius,
            min_len_abs,
            max_len,
            servo_ratio: median(ratios).unwrap_or(6.0),
            servo_speed: median(speeds).unwrap_or(8.0),
            spin_ref,
            wheel_radius: median(wheel_r),
            next_part: body.parts.iter().chain(&design.parts).map(|p| p.id).max().map_or(1, |m| m + 1),
            next_joint: body.joints.iter().chain(&design.joints).map(|j| j.id).max().map_or(1, |m| m + 1),
            next_sensor: body.sensors.iter().chain(&design.sensors).map(|s| s.id()).max().map_or(1, |m| m + 1),
            index,
        })
    }

    fn draft(&self) -> Draft {
        Draft {
            robot: self.body.clone(),
            changes: Vec::new(),
            touched: Vec::new(),
            sym: Vec::new(),
            next_part: self.next_part,
            next_joint: self.next_joint,
            next_sensor: self.next_sensor,
        }
    }

    fn id(&self, i: usize) -> PartId {
        self.body.parts[i].id
    }

    /// The part a mirror maps `i` to: its partner, itself, or none.
    fn mirror_of(&self, i: usize) -> Option<usize> {
        if !self.mirror {
            None
        } else if self.self_mirror[i] {
            Some(i)
        } else {
            self.partner[i]
        }
    }

    fn min_len(&self, radius: f32) -> f32 {
        radius.max(self.min_len_abs)
    }

    /// Whether a part may receive a new bone or wheel.
    fn can_attach(&self, i: usize, wheel: bool) -> bool {
        if self.locked[i] {
            return false;
        }
        match self.body.parts[i].shape {
            PartShape::Capsule { .. } => true,
            PartShape::Circle { .. } => {
                !wheel
                    && (i == self.core
                        || self.parent_joint[i].is_some_and(|k| self.body.joints[k].limits.is_some()))
            }
        }
    }

    fn grow_targets(&self, wheel: bool) -> Vec<usize> {
        (0..self.body.parts.len()).filter(|&i| self.can_attach(i, wheel)).collect()
    }

    fn joints_on(&self, i: usize) -> Vec<usize> {
        let id = self.id(i);
        (0..self.body.joints.len())
            .filter(|&k| self.body.joints[k].a == id || self.body.joints[k].b == id)
            .collect()
    }

    fn removable(&self, i: usize) -> bool {
        i != self.core
            && !self.locked[i]
            && self.joints_on(i).len() == 1
            && self.parent_part[i].is_some_and(|p| !self.locked[p])
    }

    fn remove_targets(&self) -> Vec<usize> {
        (0..self.body.parts.len())
            .filter(|&i| self.removable(i) && self.partner_ok(i, |q| self.removable(q)))
            .collect()
    }

    /// With mirroring, the partner (if any) satisfies `ok` too.
    fn partner_ok(&self, i: usize, ok: impl Fn(usize) -> bool) -> bool {
        match self.mirror.then_some(()).and(self.partner[i]) {
            Some(q) => ok(q),
            None => true,
        }
    }

    fn splittable(&self, i: usize) -> bool {
        let p = &self.body.parts[i];
        i != self.core
            && !self.locked[i]
            && !self.in_loop[i]
            && self.parent_joint[i].is_some()
            && capsule_len(&p.shape).is_some_and(|l| l >= 2.0 * self.min_len(p.shape.radius()))
    }

    fn split_targets(&self) -> Vec<usize> {
        (0..self.body.parts.len())
            .filter(|&i| self.splittable(i) && self.partner_ok(i, |q| self.splittable(q)))
            .collect()
    }

    /// Components that can be copied as limbs: (component, root part,
    /// parent part).
    fn limb_ok(&self, ci: usize) -> Option<(usize, usize)> {
        let (_, root, parent) = self.comp_hinge[ci]?;
        let ok = !self.locked[parent] && self.subtree[ci].iter().all(|&p| !self.locked[p]);
        ok.then_some((root, parent))
    }

    fn copy_targets(&self) -> Vec<usize> {
        (0..self.comp_hinge.len())
            .filter(|&ci| {
                let Some((root, parent)) = self.limb_ok(ci) else {
                    return false;
                };
                match self.mirror.then_some(()).and(self.partner[root]) {
                    Some(q) => {
                        let qc = self.comp_of[q];
                        self.limb_ok(qc).is_some_and(|(qr, qp)| qr == q && Some(qp) == self.mirror_of(parent))
                    }
                    None => true,
                }
            })
            .collect()
    }

    fn resize_targets(&self) -> Vec<usize> {
        (0..self.body.parts.len()).filter(|&i| !self.locked[i]).collect()
    }

    fn sensor_options(&self) -> Vec<u8> {
        let mut v = Vec::new();
        if !self.contact_targets().is_empty() {
            v.push(0);
        }
        if !self.locked[self.core] && self.body.sensors.len() < MAX_SENSORS {
            v.push(1);
        }
        if !self.sensor_removals().is_empty() {
            v.push(2);
        }
        v
    }

    fn contact_targets(&self) -> Vec<usize> {
        let has_contact = |i: usize| {
            let id = self.id(i);
            self.body.sensors.iter().any(|s| matches!(s, SensorSpec::Contact { part, .. } if *part == id))
        };
        (0..self.body.parts.len())
            .filter(|&i| !self.locked[i] && !has_contact(i) && self.partner_ok(i, |q| !self.locked[q] && !has_contact(q)))
            .collect()
    }

    /// The mirror image (sensor index) of sensor `k`, when there is one.
    fn sensor_twin(&self, k: usize) -> Option<usize> {
        if !self.mirror {
            return None;
        }
        let s = &self.body.sensors[k];
        let pi = *self.index.get(&s.part())?;
        let mp = self.mirror_of(pi)?;
        let mid = self.id(mp);
        (0..self.body.sensors.len()).find(|&m| {
            m != k
                && match (*s, self.body.sensors[m]) {
                    (SensorSpec::Contact { .. }, SensorSpec::Contact { part, .. }) => part == mid && mp != pi,
                    (
                        SensorSpec::Rangefinder { origin, angle, range, .. },
                        SensorSpec::Rangefinder { part, origin: o2, angle: a2, range: r2, .. },
                    ) => {
                        part == mid
                            && crate::near(reflect(origin, self.xc), o2)
                            && wrap(PI - angle - a2).abs() <= crate::MIRROR_TOLERANCE
                            && range == r2
                    }
                    _ => false,
                }
        })
    }

    /// Sensors that may be removed: (sensor index, its twin).
    fn sensor_removals(&self) -> Vec<(usize, Option<usize>)> {
        let n_rf = self.body.sensors.iter().filter(|s| matches!(s, SensorSpec::Rangefinder { .. })).count();
        let part_locked =
            |s: &SensorSpec| self.index.get(&s.part()).is_none_or(|&i| self.locked[i]);
        (0..self.body.sensors.len())
            .filter_map(|k| {
                let s = &self.body.sensors[k];
                if part_locked(s) {
                    return None;
                }
                let twin = self.sensor_twin(k);
                if let Some(t) = twin
                    && part_locked(&self.body.sensors[t])
                {
                    return None;
                }
                if matches!(s, SensorSpec::Rangefinder { .. }) {
                    let gone = 1 + usize::from(twin.is_some());
                    if n_rf <= gone {
                        return None;
                    }
                }
                Some((k, twin))
            })
            .collect()
    }

    /// Whether a kind has somewhere to apply.
    fn applies(&self, kind: Kind) -> bool {
        match kind {
            Kind::Grow => !self.grow_targets(false).is_empty(),
            Kind::Wheel => !self.grow_targets(true).is_empty(),
            Kind::Remove => !self.remove_targets().is_empty(),
            Kind::Split => !self.split_targets().is_empty(),
            Kind::CopyLimb => !self.copy_targets().is_empty(),
            Kind::Sensor => !self.sensor_options().is_empty(),
            Kind::Resize => !self.resize_targets().is_empty(),
        }
    }

    fn attempt(&self, kind: Kind, rng: &mut Rng) -> Option<Draft> {
        match kind {
            Kind::Grow => self.grow(rng, false),
            Kind::Wheel => self.grow(rng, true),
            Kind::Remove => self.remove(rng),
            Kind::Split => self.split(rng),
            Kind::CopyLimb => self.copy_limb(rng),
            Kind::Sensor => self.sensor(rng),
            Kind::Resize => self.resize(rng),
        }
    }

    // -- grow and wheels ------------------------------------------------------

    /// A place on part `i` to attach something: the point and, at an end of
    /// a bone, the direction that continues it.
    fn pick_site(&self, i: usize, rng: &mut Rng) -> (Vec2, Option<Vec2>) {
        match self.body.parts[i].shape {
            PartShape::Circle { center, .. } => (center, None),
            PartShape::Capsule { a, b, .. } => {
                let l = a.distance(b);
                let dir = |from: Vec2, to: Vec2| if l > 1e-6 { Some((to - from) * (1.0 / l)) } else { None };
                match self.parent_joint[i] {
                    Some(k) if i != self.core => {
                        let anchor = self.body.joints[k].anchor;
                        // The tip: the end away from the parent hinge.
                        if project(a, b, anchor) <= 0.5 { (b, dir(a, b)) } else { (a, dir(b, a)) }
                    }
                    _ => {
                        // Where the axis crosses the mirror line, if this
                        // part is self-mirrored and does.
                        let on_line = (self.mirror && self.self_mirror[i] && (a.x - b.x).abs() > 1e-6)
                            .then(|| (self.xc - a.x) / (b.x - a.x))
                            .filter(|t| (0.0..=1.0).contains(t));
                        match rng.below(if on_line.is_some() { 4 } else { 3 }) {
                            0 => (a, dir(b, a)),
                            1 => (b, dir(a, b)),
                            2 => (a + (b - a) * rng.range(0.1, 0.9), None),
                            _ => (a + (b - a) * on_line.unwrap_or(0.5), None),
                        }
                    }
                }
            }
        }
    }

    fn grow(&self, rng: &mut Rng, wheel: bool) -> Option<Draft> {
        let targets = self.grow_targets(wheel);
        let i = rng.pick(&targets);
        let onto = &self.body.parts[i];
        let (point, cont) = self.pick_site(i, rng);
        let mut d = self.draft();
        let (new_shape, joint_limits, motor);
        if wheel {
            let r = match self.wheel_radius {
                Some(w) => w * rng.range(0.7, 1.1),
                None => onto.shape.radius() * rng.range(1.3, 2.5),
            };
            new_shape = PartShape::Circle { center: point, radius: r };
            joint_limits = None;
            let (tq, sp) = match self.spin_ref {
                Some((per_m, sp)) => (per_m * r, sp),
                None => (0.3 * self.body.mass() * GRAVITY * r, 10.0),
            };
            motor = MotorSpec::Spin { max_torque: tq.clamp(1e-3, MAX_TORQUE), max_speed: sp };
        } else {
            let down = Vec2::new(0.0, -1.0);
            let mut dir = match cont {
                Some(c) if rng.chance(0.5) => c,
                _ => down,
            };
            if rng.chance(0.5) {
                dir = rot(dir, rng.range(-0.4, 0.4));
            }
            let base = match onto.shape {
                PartShape::Capsule { a, b, .. } => a.distance(b),
                PartShape::Circle { radius, .. } => 2.0 * radius,
            };
            let len = base * rng.range(0.4, 0.85);
            let r = (onto.shape.radius() * rng.range(0.5, 1.0)).min(0.4 * len);
            new_shape = PartShape::Capsule { a: point, b: point + dir * len, radius: r };
            joint_limits = Some(AngleLimits {
                min: -rng.range(0.5, 1.2),
                max: rng.range(0.5, 1.2),
            });
            let m = onto.density * new_shape.area();
            let tq = self.servo_ratio * m * GRAVITY * 0.5 * len;
            motor = MotorSpec::Servo { max_torque: tq.clamp(1e-3, MAX_TORQUE), max_speed: self.servo_speed };
        }
        let new_part = PartSpec {
            id: 0,
            shape: new_shape,
            density: onto.density,
            friction: if wheel { onto.friction.max(1.0) } else { onto.friction },
            fragile: false,
        };
        let joint = JointSpec { id: 0, a: onto.id, b: 0, anchor: point, limits: joint_limits, motor };
        let on_line = shape_mirrors(&new_part.shape, &new_part.shape, self.xc);
        self.add_one(&mut d, &new_part, &joint, wheel);
        if let Some(mi) = self.mirror_of(i) {
            d.sym.push(*d.touched.last().unwrap());
            if mi != i || !on_line {
                let mp = PartSpec { shape: reflect_shape(&new_part.shape, self.xc), ..new_part.clone() };
                let mj = JointSpec {
                    a: self.id(mi),
                    anchor: reflect(point, self.xc),
                    limits: reflect_limits(joint_limits),
                    ..joint.clone()
                };
                self.add_one(&mut d, &mp, &mj, wheel);
                d.sym.push(*d.touched.last().unwrap());
            }
        }
        Some(d)
    }

    /// Adds a new part hinged by a new joint (`joint.a` is the part it is
    /// added to), with fresh ids.
    fn add_one(&self, d: &mut Draft, part: &PartSpec, joint: &JointSpec, wheel: bool) {
        let pid = d.part_id();
        let jid = d.joint_id();
        d.robot.parts.push(PartSpec { id: pid, ..part.clone() });
        d.robot.joints.push(JointSpec { id: jid, b: pid, ..joint.clone() });
        d.touched.push(pid);
        d.changes.push(if wheel {
            BodyChange::Wheel { part: pid, onto: joint.a, joint: jid }
        } else {
            BodyChange::Grow { part: pid, onto: joint.a, joint: jid }
        });
    }

    // -- remove -----------------------------------------------------------------

    fn remove(&self, rng: &mut Rng) -> Option<Draft> {
        let targets = self.remove_targets();
        let i = rng.pick(&targets);
        let mut gone = vec![self.id(i)];
        if let Some(q) = self.mirror.then_some(()).and(self.partner[i]) {
            gone.push(self.id(q));
        }
        let mut d = self.draft();
        d.robot.parts.retain(|p| !gone.contains(&p.id));
        d.robot.joints.retain(|j| !gone.contains(&j.a) && !gone.contains(&j.b));
        d.robot.sensors.retain(|s| !gone.contains(&s.part()));
        d.changes = gone.iter().map(|&part| BodyChange::Remove { part }).collect();
        Some(d)
    }

    // -- split -------------------------------------------------------------------

    fn split(&self, rng: &mut Rng) -> Option<Draft> {
        let targets = self.split_targets();
        let i = rng.pick(&targets);
        let PartShape::Capsule { a, b, .. } = self.body.parts[i].shape else {
            return None;
        };
        let horizontal_self = self.mirror && self.self_mirror[i] && (a.x - b.x).abs() > crate::MIRROR_TOLERANCE;
        let frac = if horizontal_self { 0.5 } else { rng.range(0.4, 0.6) };
        let limits = AngleLimits {
            min: -rng.range(0.5, 1.1),
            max: rng.range(0.5, 1.1),
        };
        let mut d = self.draft();
        let motor = self.split_one(&mut d, i, frac, limits, None)?;
        if let Some(q) = self.mirror.then_some(()).and(self.partner[i]) {
            self.split_one(&mut d, q, frac, reflect_limits(Some(limits)).unwrap(), Some(motor))?;
        }
        Some(d)
    }

    /// Splits part `i` (body index) of the draft; returns the new motor.
    fn split_one(
        &self,
        d: &mut Draft,
        i: usize,
        frac: f32,
        limits: AngleLimits,
        motor: Option<MotorSpec>,
    ) -> Option<MotorSpec> {
        let id = self.id(i);
        let k_parent = self.parent_joint[i]?;
        let parent_id = self.body.joints[k_parent].id;
        let part = d.part(id).clone();
        let PartShape::Capsule { a, b, radius } = part.shape else {
            return None;
        };
        let anchor = d.robot.joint(parent_id)?.anchor;
        let near_a = project(a, b, anchor) <= 0.5;
        let (near, far) = if near_a { (a, b) } else { (b, a) };
        if project(near, far, anchor) > frac {
            return None;
        }
        let cut = near + (far - near) * frac;
        let near_shape = if near_a {
            PartShape::Capsule { a, b: cut, radius }
        } else {
            PartShape::Capsule { a: cut, b, radius }
        };
        let far_shape = PartShape::Capsule { a: cut, b: far, radius };
        let new_id = d.part_id();
        let jid = d.joint_id();

        // Hinges and sensors beyond the cut move to the far half.
        let mut carried: Vec<usize> = Vec::new();
        for j in d.robot.joints.iter_mut() {
            if j.id == parent_id || (j.a != id && j.b != id) {
                continue;
            }
            if project(near, far, j.anchor) > frac {
                if j.a == id {
                    j.a = new_id;
                } else {
                    j.b = new_id;
                }
                if let Some(ci) = self.body.joints.iter().position(|bj| bj.id == j.id).and_then(|k| {
                    (0..self.comp_hinge.len()).find(|&c| self.comp_hinge[c].is_some_and(|h| h.0 == k))
                }) {
                    carried.extend(self.subtree[ci].iter().copied());
                }
            }
        }
        let low = |s: &PartShape| match *s {
            PartShape::Capsule { a, b, .. } => a.y.min(b.y),
            PartShape::Circle { center, .. } => center.y,
        };
        let far_lower = low(&far_shape) <= low(&near_shape);
        for s in d.robot.sensors.iter_mut() {
            match s {
                SensorSpec::Rangefinder { part, origin, .. } if *part == id => {
                    if project(near, far, *origin) > frac {
                        *part = new_id;
                    }
                }
                SensorSpec::Contact { part, .. } if *part == id && far_lower => {
                    *part = new_id;
                }
                _ => {}
            }
        }
        let far_part = PartSpec { id: new_id, shape: far_shape, ..part.clone() };
        let motor = motor.unwrap_or_else(|| {
            let mut m = part_mass(&far_part);
            let mut c = far_shape.center() * m;
            for &p in &carried {
                let pm = part_mass(&self.body.parts[p]);
                m += pm;
                c = c + self.body.parts[p].shape.center() * pm;
            }
            let com = if m > 0.0 { c * (1.0 / m) } else { cut };
            let r = com.distance(cut).max(1e-3);
            let tq = (self.servo_ratio * m * GRAVITY * r).clamp(1e-3, MAX_TORQUE);
            MotorSpec::Servo { max_torque: tq, max_speed: self.servo_speed }
        });
        {
            let p = d.robot.parts.iter_mut().find(|p| p.id == id)?;
            p.shape = near_shape;
        }
        d.robot.parts.push(far_part);
        d.robot.joints.push(JointSpec {
            id: jid,
            a: id,
            b: new_id,
            anchor: cut,
            limits: Some(limits),
            motor,
        });
        d.touched.push(id);
        d.touched.push(new_id);
        if self.mirror_of(i).is_some() {
            d.sym.push(id);
            d.sym.push(new_id);
        }
        d.changes.push(BodyChange::Split { part: id, new_part: new_id, joint: jid });
        Some(motor)
    }

    // -- copy_limb ---------------------------------------------------------------

    fn copy_limb(&self, rng: &mut Rng) -> Option<Draft> {
        let targets = self.copy_targets();
        let ci = rng.pick(&targets);
        let (k, root, parent) = self.comp_hinge[ci]?;
        let anchor = self.body.joints[k].anchor;
        let pshape = self.body.parts[parent].shape;
        let mut moved = 0.0;
        let plen;
        let (to, mut theta) = match pshape {
            PartShape::Capsule { a, b, .. } => {
                plen = a.distance(b);
                let t_old = project(a, b, anchor).clamp(0.0, 1.0);
                let offset = anchor - (a + (b - a) * t_old);
                let t = rng.unit();
                let to = a + (b - a) * t + offset;
                moved = to.distance(anchor);
                let theta = if rng.chance(0.4) { rng.sign() * rng.range(0.3, 0.8) } else { 0.0 };
                (to, theta)
            }
            PartShape::Circle { center, .. } => {
                plen = 0.0;
                let phi = rng.sign() * rng.range(0.5, 2.5);
                if anchor.distance(center) < 1e-6 {
                    (anchor, phi)
                } else {
                    (center + rot(anchor - center, phi), phi)
                }
            }
        };
        if moved < 0.15 * plen && theta.abs() < 0.3 {
            theta = rng.sign() * rng.range(0.3, 0.8);
        }
        let xf = Rigid { from: anchor, to, theta };
        let mut d = self.draft();
        let new_root = self.copy_one(&mut d, ci, xf);
        // The twin: the mirror image's limb, placed by the reflected motion.
        if let Some(mp) = self.mirror_of(parent) {
            let twin_root = if self.self_mirror[root] { Some(root) } else { self.partner[root] };
            if let Some(tr) = twin_root {
                d.sym.push(new_root);
                let on_line = {
                    let s = d.part(new_root).shape;
                    shape_mirrors(&s, &s, self.xc)
                };
                if tr != root || !on_line {
                    let tc = self.comp_of[tr];
                    let (tk, _, tp) = self.comp_hinge[tc]?;
                    if tp != mp {
                        return None;
                    }
                    let txf = Rigid {
                        from: self.body.joints[tk].anchor,
                        to: reflect(to, self.xc),
                        theta: -theta,
                    };
                    let twin = self.copy_one(&mut d, tc, txf);
                    d.sym.push(twin);
                }
            }
        }
        Some(d)
    }

    /// Copies the limb of component `ci` moved by `xf`; returns the copy's
    /// root part id.
    fn copy_one(&self, d: &mut Draft, ci: usize, xf: Rigid) -> PartId {
        let (k, root, _) = self.comp_hinge[ci].expect("limb has a hinge");
        let limb = &self.subtree[ci];
        let mut map: HashMap<PartId, PartId> = HashMap::new();
        for (i, p) in self.body.parts.iter().enumerate() {
            if limb.contains(&i) {
                let nid = d.part_id();
                map.insert(p.id, nid);
                d.robot.parts.push(PartSpec { id: nid, shape: xf.shape(&p.shape), ..p.clone() });
                d.touched.push(nid);
            }
        }
        for (kk, j) in self.body.joints.iter().enumerate() {
            let inside = map.contains_key(&j.a) && map.contains_key(&j.b);
            if inside || kk == k {
                let jid = d.joint_id();
                d.robot.joints.push(JointSpec {
                    id: jid,
                    a: *map.get(&j.a).unwrap_or(&j.a),
                    b: *map.get(&j.b).unwrap_or(&j.b),
                    anchor: xf.point(j.anchor),
                    ..j.clone()
                });
            }
        }
        for s in &self.body.sensors {
            if let Some(&np) = map.get(&s.part()) {
                let sid = d.sensor_id();
                d.robot.sensors.push(match *s {
                    SensorSpec::Contact { .. } => SensorSpec::Contact { id: sid, part: np },
                    SensorSpec::Rangefinder { origin, angle, range, .. } => SensorSpec::Rangefinder {
                        id: sid,
                        part: np,
                        origin: xf.point(origin),
                        angle: wrap(angle + xf.theta),
                        range,
                    },
                });
            }
        }
        let new_root = map[&self.id(root)];
        d.changes.push(BodyChange::CopyLimb { from: self.id(root), part: new_root });
        new_root
    }

    // -- sensors -------------------------------------------------------------------

    fn sensor(&self, rng: &mut Rng) -> Option<Draft> {
        let options = self.sensor_options();
        let mut d = self.draft();
        match rng.pick(&options) {
            0 => {
                let targets = self.contact_targets();
                let i = rng.pick(&targets);
                let mut parts = vec![i];
                if let Some(q) = self.mirror.then_some(()).and(self.partner[i]) {
                    parts.push(q);
                }
                for p in parts {
                    let sid = d.sensor_id();
                    d.robot.sensors.push(SensorSpec::Contact { id: sid, part: self.id(p) });
                    d.changes.push(BodyChange::AddSensor { sensor: sid, part: self.id(p) });
                }
            }
            1 => {
                let core = &self.body.parts[self.core];
                let on_core: Vec<(Vec2, f32)> = self
                    .body
                    .sensors
                    .iter()
                    .filter_map(|s| match *s {
                        SensorSpec::Rangefinder { part, origin, angle, .. } if part == core.id => Some((origin, angle)),
                        _ => None,
                    })
                    .collect();
                let origin = if on_core.is_empty() {
                    let r = core.shape.radius();
                    let front = match core.shape {
                        PartShape::Capsule { a, b, .. } => {
                            if (a.x - b.x).abs() < 1e-6 {
                                (a + b) * 0.5
                            } else if a.x > b.x {
                                a
                            } else {
                                b
                            }
                        }
                        PartShape::Circle { center, .. } => center,
                    };
                    front + Vec2::new(0.9 * r, 0.0)
                } else {
                    rng.pick(&on_core).0
                };
                let mut angles: Vec<f32> = on_core.iter().map(|x| x.1.clamp(-1.5, 0.2)).collect();
                angles.push(-1.5);
                angles.push(0.2);
                angles.sort_by(|a, b| a.total_cmp(b));
                let (mut lo, mut gap) = (angles[0], 0.0f32);
                for w in angles.windows(2) {
                    if w[1] - w[0] > gap {
                        gap = w[1] - w[0];
                        lo = w[0];
                    }
                }
                if gap < 0.02 {
                    return None;
                }
                let angle = lo + gap * rng.range(0.4, 0.6);
                let ranges: Vec<f32> = self
                    .body
                    .sensors
                    .iter()
                    .filter_map(|s| match *s {
                        SensorSpec::Rangefinder { range, .. } => Some(range),
                        _ => None,
                    })
                    .collect();
                let range = median(ranges).unwrap_or(2.5 * self.design.scale()).clamp(0.05, MAX_RANGE);
                let sid = d.sensor_id();
                d.robot.sensors.push(SensorSpec::Rangefinder { id: sid, part: core.id, origin, angle, range });
                d.changes.push(BodyChange::AddSensor { sensor: sid, part: core.id });
            }
            _ => {
                let removals = self.sensor_removals();
                let (k, twin) = rng.pick(&removals);
                let mut gone = vec![self.body.sensors[k].id()];
                if let Some(t) = twin {
                    gone.push(self.body.sensors[t].id());
                }
                d.robot.sensors.retain(|s| !gone.contains(&s.id()));
                d.changes = gone.iter().map(|&sensor| BodyChange::RemoveSensor { sensor }).collect();
            }
        }
        Some(d)
    }

    // -- resize --------------------------------------------------------------------

    fn resize(&self, rng: &mut Rng) -> Option<Draft> {
        let targets = self.resize_targets();
        let i = rng.pick(&targets);
        let shape = self.body.parts[i].shape;
        let can_len = !self.in_loop[i] && capsule_len(&shape).is_some_and(|l| l >= crate::MIN_TUNABLE_LENGTH);
        let length = can_len && rng.chance(0.5);
        let f = rng.range(RESIZE_FACTOR.0, RESIZE_FACTOR.1);
        let grow = rng.chance(0.5);
        let tuning = BodyTuning {
            range: f - 1.0,
            lengths: length,
            radii: !length,
            ..analysis_tuning(self.mirror)
        };
        let morph = Morph::new(self.body, &tuning);
        let kind = if length { crate::ValueKind::Length } else { crate::ValueKind::Radius };
        let k = morph.values().iter().position(|v| v.kind == kind && v.members.iter().any(|m| m.0 == i))?;
        let mut values = vec![0.0f32; morph.n_values()];
        values[k] = if grow { 20.0 } else { -20.0 };
        let robot = morph.body(&values);
        let mut d = self.draft();
        for &(m, _) in &morph.values()[k].members {
            let (old, new) = (&self.body.parts[m].shape, &robot.parts[m].shape);
            let lf = match (capsule_len(old), capsule_len(new)) {
                (Some(o), Some(n)) if o > 0.0 => n / o,
                _ => 1.0,
            };
            let rf = new.radius() / old.radius();
            if lf == 1.0 && rf == 1.0 {
                return None;
            }
            d.touched.push(self.id(m));
            d.changes.push(BodyChange::Resize { part: self.id(m), length: lf, radius: rf });
        }
        d.robot = robot;
        Some(d)
    }

    // -- budgets and checks -------------------------------------------------------

    /// Whether joint `j` of a robot touches a locked part.
    fn touches_locked(&self, j: &JointSpec) -> bool {
        [j.a, j.b].iter().any(|id| self.index.get(id).is_some_and(|&i| self.locked[i]))
    }

    /// Rebalances the motor power (see the module docs); false if it cannot
    /// be brought within the budget.
    fn rebalance(&self, robot: &mut RobotSpec) -> bool {
        let cap = self.design_stats.power * self.config.budget.power;
        let p0 = motor_power(self.body);
        let p = motor_power(robot);
        if !p.is_finite() {
            return false;
        }
        let target = if p > cap {
            cap
        } else if p < p0.min(cap) {
            p0.min(cap)
        } else {
            return true;
        };
        let power = |j: &JointSpec| torque_speed(&j.motor).map_or(0.0, |(t, s)| t * s);
        let free_of = |j: &JointSpec| j.motor.is_driven() && !self.touches_locked(j);
        let fixed: f32 = robot.joints.iter().filter(|j| !free_of(j)).map(power).sum();
        let free = p - fixed;
        if free <= 0.0 {
            return p <= cap;
        }
        let k = (target - fixed).max(0.0) / free * (1.0 - 1e-5);
        if !(k > 0.0 && k.is_finite()) {
            return false;
        }
        for j in robot.joints.iter_mut() {
            if !free_of(j) {
                continue;
            }
            if let MotorSpec::Servo { max_torque, .. } | MotorSpec::Spin { max_torque, .. } = &mut j.motor {
                *max_torque = (*max_torque * k).min(MAX_TORQUE);
                if max_torque.is_nan() || *max_torque <= 0.0 {
                    return false;
                }
            }
        }
        true
    }

    fn finish(&self, mut d: Draft) -> Option<Mutation> {
        if d.changes.is_empty() || !self.rebalance(&mut d.robot) {
            return None;
        }
        if self.check(&d) { Some(Mutation { robot: d.robot, changes: d.changes }) } else { None }
    }

    fn check(&self, d: &Draft) -> bool {
        let r = &d.robot;
        let body = self.body;
        if r == body || r.id != body.id || r.name != body.name || r.core != body.core {
            return false;
        }
        if has_errors(&validate_robot(r)) {
            return false;
        }
        let max_parts = (self.design.parts.len() + self.config.max_new_parts as usize).min(MAX_PARTS);
        if r.parts.len() > max_parts && r.parts.len() > body.parts.len() {
            return false;
        }
        if body.driven_joint_count() > 0 && r.driven_joint_count() == 0 {
            return false;
        }
        let rangefinders = |x: &RobotSpec| x.sensors.iter().filter(|s| matches!(s, SensorSpec::Rangefinder { .. })).count();
        if rangefinders(body) > 0 && rangefinders(r) == 0 {
            return false;
        }

        // Budgets against the design.
        let b = self.config.budget;
        let ds = self.design_stats;
        let s = robot_stats(r);
        if s.width > b.size * ds.width * (1.0 + 1e-6) || s.height > b.size * ds.height * (1.0 + 1e-6) {
            return false;
        }
        if s.mass > ds.mass * b.mass * (1.0 + 1e-6) || s.mass < ds.mass / b.mass * (1.0 - 1e-6) {
            return false;
        }
        if s.power > ds.power * b.power * (1.0 + 1e-6) {
            return false;
        }

        // Hinges stay on their parts.
        for j in &r.joints {
            let was = body.joint(j.id).map(|bj| attached(body, bj));
            if was != Some(false) && !attached(r, j) {
                return false;
            }
        }

        // New and reshaped parts are of sensible size.
        for id in &d.touched {
            let Some(p) = r.part(*id) else { continue };
            let rad = p.shape.radius();
            let tol = 1e-5;
            if rad < self.min_radius - tol || rad > self.max_radius + tol {
                return false;
            }
            if let Some(l) = capsule_len(&p.shape)
                && (l < self.min_len(rad) - tol || l > self.max_len + tol)
            {
                return false;
            }
        }

        // Locks.
        for id in &self.config.locked_parts {
            let Some(old) = body.part(*id) else { continue };
            let Some(new) = r.part(*id) else { return false };
            let same_size = (old.shape.radius() - new.shape.radius()).abs() <= 1e-6
                && match (capsule_len(&old.shape), capsule_len(&new.shape)) {
                    (Some(a), Some(b)) => (a - b).abs() <= 1e-5 * a.max(1.0),
                    (None, None) => true,
                    _ => false,
                };
            if !same_size || old.density != new.density || old.friction != new.friction || old.fragile != new.fragile {
                return false;
            }
            let joints = |x: &RobotSpec| -> Vec<(u32, Option<AngleLimits>, MotorSpec)> {
                x.joints
                    .iter()
                    .filter(|j| j.a == *id || j.b == *id)
                    .map(|j| (j.id, j.limits, j.motor))
                    .collect()
            };
            let sensors = |x: &RobotSpec| -> Vec<u32> {
                x.sensors.iter().filter(|s| s.part() == *id).map(|s| s.id()).collect()
            };
            if joints(body) != joints(r) || sensors(body) != sensors(r) {
                return false;
            }
        }

        // Mirror pairs.
        if self.mirror {
            let (pairs, selfs) = symmetry(r);
            let paired = |a: PartId, b: PartId| pairs.iter().any(|p| *p == [a, b] || *p == [b, a]);
            let symmetric = |a: PartId| selfs.contains(&a) || pairs.iter().any(|p| p[0] == a || p[1] == a);
            for &[a, b] in &self.pairs {
                if r.part(a).is_some() && r.part(b).is_some() && !paired(a, b) {
                    return false;
                }
            }
            for &a in &self.selfs {
                if r.part(a).is_some() && !symmetric(a) {
                    return false;
                }
            }
            if d.sym.iter().any(|&a| !symmetric(a)) {
                return false;
            }
        }
        true
    }
}

/// Total mass and centre of mass of some parts (indices).
fn mass_center(robot: &RobotSpec, parts: &[usize]) -> (f32, Vec2) {
    let mut m = 0.0;
    let mut c = Vec2::ZERO;
    for &i in parts {
        let p = &robot.parts[i];
        let pm = part_mass(p);
        m += pm;
        c = c + p.shape.center() * pm;
    }
    (m, if m > 0.0 { c * (1.0 / m) } else { c })
}

/// Plain-words description of a change, for logs and pages.
pub fn describe(change: &BodyChange) -> String {
    match *change {
        BodyChange::Grow { part, onto, joint } => format!("grew bone {part} on part {onto} (servo {joint})"),
        BodyChange::Remove { part } => format!("removed part {part}"),
        BodyChange::Split { part, new_part, joint } => {
            format!("split part {part}: far half is {new_part} (servo {joint})")
        }
        BodyChange::CopyLimb { from, part } => format!("copied the limb at part {from}: copy starts at {part}"),
        BodyChange::Wheel { part, onto, joint } => format!("added wheel {part} on part {onto} (motor {joint})"),
        BodyChange::AddSensor { sensor, part } => format!("added sensor {sensor} on part {part}"),
        BodyChange::RemoveSensor { sensor } => format!("removed sensor {sensor}"),
        BodyChange::Resize { part, length, radius } => {
            if length != 1.0 {
                format!("part {part} length x{length:.2}")
            } else {
                format!("part {part} thickness x{radius:.2}")
            }
        }
    }
}
