//! Body tuning (evolving bodies, stage 1): turns a robot design, a
//! [`tobor_model::BodyTuning`] and a vector of body values into a
//! [`tobor_model::RobotSpec`]. The contract is the doc comment of
//! `BodyTuning` in `crates/model/src/train.rs`; this crate fixes the details
//! the contract leaves open. **Checkpoints store body values, so everything
//! below (which values exist, their order and the mapping) must stay
//! stable.**
//!
//! # Structure, found once on the design ([`Morph::new`])
//!
//! - **Closed loops.** The joints form a multigraph over the parts. A part is
//!   in a closed loop when it belongs to a 2-edge-connected component of more
//!   than one part (two joints between the same two parts count as a loop).
//!   Such a component is rigid as far as lengths go: its bones keep their
//!   length and it only moves as a whole. Contracting the components gives a
//!   tree (the bridge tree), rooted at the core's component; every other
//!   component hangs from its parent by exactly one joint, its *parent hinge*.
//! - **Mirror pairs** (only with `tuning.mirror`). The mirror line is the
//!   vertical line through the centre of the core part's shape. Two different
//!   parts are a pair when reflecting one gives the other (same shape kind,
//!   end points or centre within 1e-4 m, same radius within 1e-4 m) with
//!   exactly the same density and friction. Parts are matched in bridge-tree
//!   order (core first, then by distance from it, then by `parts` order);
//!   among several candidates the one whose parent component holds the
//!   partner of this part's parent is preferred, then the first in `parts`
//!   order. A part that is its own reflection (for example a vertical torso
//!   on the mirror line) is *self-mirrored*. Two different joints are a
//!   pair when their parts are pairwise partners (a self-mirrored part is
//!   its own partner) in the same `a`/`b` order, their anchors reflect onto
//!   each other, their motors are identical and their limits are either
//!   both absent, equal (`min` with `min`: used whenever it holds), or
//!   reflected (`min'` = −`max`, `max'` = −`min`). Two rangefinders are a pair
//!   when their parts are partners, their origins reflect, their directions
//!   reflect (`angle'` = π − `angle`) and their ranges are equal. Locking
//!   either half of a pair (a part, or one of a pair's joints or sensors)
//!   locks both halves: the pair keeps its design values and has no body
//!   values (it is still listed in [`Morph::pairs`]).
//!
//! # Which values exist, in this order
//!
//! A *group* is a pair or a single part, joint or sensor, listed by its
//! first member in `parts` / `joints` / `sensors` order. One value per group
//! and quantity, kinds in this order:
//!
//! 1. `lengths`: every unlocked group of capsules (length ≥ 1e-6 m) none of
//!    which is in a closed loop.
//! 2. `radii`: every unlocked part group.
//! 3. `densities`: every unlocked part group.
//! 4. `motors`: every unlocked group of driven joints: `max_torque`, then
//!    `max_speed`.
//! 5. `joint_limits`: every unlocked group of limited joints: `min` (only if
//!    the first member's `min` < 0), then `max` (only if its `max` > 0).
//! 6. `sensors`: every unlocked group of rangefinders: direction, then range.
//!
//! A kind that is switched off contributes nothing.
//!
//! # Mapping of a value `v`
//!
//! A non-finite `v` counts as 0, and a missing one (a short vector) too. Let
//! `t = tanh(v)` (so any real `v` lands strictly inside the range, and
//! `v = 0` gives `t = 0` exactly). A factor is `(1 + range)^t`; a
//! rangefinder direction turns by `range · t` radians. A reflected member of
//! a pair takes the mirror image: its turn is `−range · t`, and the factor
//! of a reflected joint's `min` applies to its partner's `max`. Then:
//!
//! - **Lengths.** A bone is stretched along its own axis about its *pivot*:
//!   the point of its axis (clamped to the segment) nearest to its parent
//!   hinge. The core part, which has no parent hinge, is stretched about the
//!   point of its axis nearest to the mean of the anchors of all its joints
//!   (its centre if it has none). Points along the segment move in
//!   proportion, points beyond an end move with that end, and a point's
//!   distance from the axis never changes; so a hinge or rangefinder origin
//!   keeps its distance from the bone. Every component beyond a hinge on the
//!   bone moves rigidly with that hinge. Components are processed from the
//!   core outward.
//! - **Radii**, **densities**, **motor torque and speed**, **ranges**: the
//!   design's value times the factor, clamped to the limits of `limits.rs`.
//!   A radius that shrinks never shrinks below the distance from the bone's
//!   axis (or the wheel's centre) of any hinge on the part, so every hinge
//!   that was inside a part stays inside it.
//! - **Joint limits**: `min · f_min` and `max · f_max`; the span is then
//!   kept within what validation accepts (0.0101 ..= 4π radians) by scaling
//!   both together.
//! - **Budgets**, in the contract's order. They act only on what is being
//!   tuned, so locked parts, joints and sensors, bones in closed loops and
//!   switched-off kinds stay exactly as designed (the contract's "scaled
//!   down as a whole" would shrink those too):
//!   1. Size: if the rest pose's bounding box is wider or taller than
//!      `budget.size ×` the design's, every tuned length factor and tuned
//!      radius factor is multiplied by one common `λ < 1`, the largest that
//!      fits (24 bisection steps on `λ ∈ [1 / (1 + range), 1]`; at the lower
//!      end no tuned length or radius exceeds the design's). With neither
//!      lengths nor radii tuned nothing is shrunk.
//!   2. Mass: if the total mass is outside `design / mass ..= design ×
//!      mass`, every tuned density is multiplied by one factor that brings
//!      it to the nearest bound. If the body is still too heavy (densities
//!      switched off, locked or at `MIN_DENSITY`), the common factor `λ` on
//!      the tuned lengths and radii is lowered further (bisection, same
//!      floor), to the largest value at which the mass fits; at the floor
//!      the mass is at most the design's, so the upper bound always holds.
//!      The lower bound holds whenever a density is tuned and no density
//!      limit is in the way.
//!   3. Power: if `Σ max_torque × max_speed` exceeds `budget.power ×` the
//!      design's, every tuned torque is multiplied by one factor that brings
//!      it just under the cap (always reachable: locked motors are at their
//!      design values).
//! - Finally, if a coordinate is out of `MAX_ROBOT_EXTENT` (only possible
//!   for designs near that limit) the body is moved, and if necessary shrunk,
//!   to fit.
//!
//! Steps whose factor is exactly 1 (or turn exactly 0) are skipped, so the
//! all-zero vector gives back the design exactly.

pub mod structure;

use std::collections::{HashMap, VecDeque};
use std::f32::consts::{PI, TAU};
use tobor_model::limits::{
    MAX_DENSITY, MAX_MOTOR_SPEED, MAX_RADIUS, MAX_RANGE, MAX_ROBOT_EXTENT, MAX_TORQUE, MIN_DENSITY, MIN_RADIUS,
};
use tobor_model::{
    BodyPlan, BodyPlanRequest, BodyStats, BodyTuning, MotorSpec, PartId, PartShape, RobotSpec, SensorSpec, Vec2,
};

/// Tolerance for recognising mirror images, metres (and radians for
/// rangefinder directions).
pub const MIRROR_TOLERANCE: f32 = 1e-4;
/// A capsule shorter than this has no length value.
pub const MIN_TUNABLE_LENGTH: f32 = 1e-6;
/// Smallest joint-limit span a tuned body gets (validation needs ≥ 0.01).
const MIN_LIMIT_SPAN: f32 = 0.0101;
/// Largest joint-limit span (validation allows up to 2·τ).
const MAX_LIMIT_SPAN: f32 = 2.0 * TAU;

/// What one body value controls.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ValueKind {
    Length,
    Radius,
    Density,
    Torque,
    Speed,
    LimitMin,
    LimitMax,
    Direction,
    Range,
}

impl ValueKind {
    pub fn name(self) -> &'static str {
        match self {
            ValueKind::Length => "length",
            ValueKind::Radius => "radius",
            ValueKind::Density => "density",
            ValueKind::Torque => "torque",
            ValueKind::Speed => "speed",
            ValueKind::LimitMin => "limit min",
            ValueKind::LimitMax => "limit max",
            ValueKind::Direction => "direction",
            ValueKind::Range => "range",
        }
    }

    fn is_part(self) -> bool {
        matches!(self, ValueKind::Length | ValueKind::Radius | ValueKind::Density)
    }

    fn is_joint(self) -> bool {
        matches!(self, ValueKind::Torque | ValueKind::Speed | ValueKind::LimitMin | ValueKind::LimitMax)
    }
}

/// One body value: what it controls and on which parts, joints or sensors.
#[derive(Debug, Clone, PartialEq)]
pub struct ValueDef {
    pub kind: ValueKind,
    /// Indices into `parts`, `joints` or `sensors` (by `kind`), first member
    /// first, each with whether it takes the mirror image of the value.
    pub members: Vec<(usize, bool)>,
}

/// How far one value has moved in a tuned body (see [`Morph::changes`]).
#[derive(Debug, Clone, PartialEq)]
pub struct ValueChange {
    /// Index into [`Morph::values`].
    pub index: usize,
    /// For example `"part 2+4 length"` or `"joint 1 torque"`.
    pub label: String,
    /// The first member's value in the design and in the body (metres,
    /// kg/m², N·m, rad/s or radians).
    pub design: f32,
    pub tuned: f32,
    /// `|ln(tuned / design)| / ln(1 + range)` (a direction: `|turn| /
    /// range`), capped at 1.
    pub change: f32,
}

/// The structure of a design under a tuning, ready to turn value vectors
/// into bodies. Cheap to clone.
#[derive(Debug, Clone)]
pub struct Morph {
    design: RobotSpec,
    tuning: BodyTuning,
    values: Vec<ValueDef>,
    pairs: Vec<[PartId; 2]>,
    loop_parts: Vec<PartId>,
    /// Bridge-tree components in processing order (core's first).
    pub(crate) comps: Vec<Comp>,
    /// Per part: its component (index into `comps`).
    pub(crate) comp_of: Vec<usize>,
    /// Per part: the design-space pivot of its length stretch (single-part
    /// components only).
    pivot: Vec<Option<Vec2>>,
    /// Per part: the largest distance of a hinge on it from its axis/centre.
    hinge_reach: Vec<f32>,
    design_stats: BodyStats,
}

#[derive(Debug, Clone)]
pub(crate) struct Comp {
    pub(crate) parts: Vec<usize>,
    /// Index of the joint joining it to its parent component (`None` for
    /// roots).
    pub(crate) parent_joint: Option<usize>,
}

pub(crate) fn reflect(p: Vec2, xc: f32) -> Vec2 {
    Vec2::new(2.0 * xc - p.x, p.y)
}

pub(crate) fn near(a: Vec2, b: Vec2) -> bool {
    (a.x - b.x).abs() <= MIRROR_TOLERANCE && (a.y - b.y).abs() <= MIRROR_TOLERANCE
}

fn close(a: f32, b: f32) -> bool {
    (a - b).abs() <= MIRROR_TOLERANCE
}

/// Angle difference wrapped to (−π, π].
pub(crate) fn wrap(a: f32) -> f32 {
    let mut d = a % TAU;
    if d > PI {
        d -= TAU;
    } else if d <= -PI {
        d += TAU;
    }
    d
}

pub(crate) fn shape_mirrors(a: &PartShape, b: &PartShape, xc: f32) -> bool {
    match (*a, *b) {
        (
            PartShape::Capsule { a: a1, b: b1, radius: r1 },
            PartShape::Capsule { a: a2, b: b2, radius: r2 },
        ) => {
            let (ra, rb) = (reflect(a1, xc), reflect(b1, xc));
            close(r1, r2) && ((near(ra, a2) && near(rb, b2)) || (near(ra, b2) && near(rb, a2)))
        }
        (PartShape::Circle { center: c1, radius: r1 }, PartShape::Circle { center: c2, radius: r2 }) => {
            close(r1, r2) && near(reflect(c1, xc), c2)
        }
        _ => false,
    }
}

/// Distance from `p` to a part's axis segment (capsule) or centre (circle).
pub(crate) fn axis_distance(shape: &PartShape, p: Vec2) -> f32 {
    match *shape {
        PartShape::Capsule { a, b, .. } => {
            let ab = b - a;
            let l2 = ab.dot(ab);
            let t = if l2 > 0.0 { ((p - a).dot(ab) / l2).clamp(0.0, 1.0) } else { 0.0 };
            p.distance(a + ab * t)
        }
        PartShape::Circle { center, .. } => p.distance(center),
    }
}

fn capsule_length(shape: &PartShape) -> Option<f32> {
    match *shape {
        PartShape::Capsule { a, b, .. } => Some(a.distance(b)),
        PartShape::Circle { .. } => None,
    }
}

/// Mass, rest-pose width and height, and motor power of a robot (`change`
/// is 0).
pub fn robot_stats(robot: &RobotSpec) -> BodyStats {
    let bb = robot.bounds();
    BodyStats {
        mass: robot.mass(),
        width: if bb.is_empty() { 0.0 } else { bb.width() },
        height: if bb.is_empty() { 0.0 } else { bb.height() },
        power: motor_power(robot),
        change: 0.0,
    }
}

/// `Σ max_torque × max_speed` over driven joints.
pub fn motor_power(robot: &RobotSpec) -> f32 {
    robot
        .joints
        .iter()
        .map(|j| match j.motor {
            MotorSpec::Servo { max_torque, max_speed } | MotorSpec::Spin { max_torque, max_speed } => {
                max_torque * max_speed
            }
            MotorSpec::Passive { .. } => 0.0,
        })
        .sum()
}

/// `POST /api/body-plan`.
pub fn plan(req: &BodyPlanRequest) -> BodyPlan {
    Morph::new(&req.robot, &req.tuning).plan()
}

/// Bridges of the joint multigraph (by joint index), given only joints whose
/// parts both exist.
fn bridges(n_parts: usize, edges: &[(usize, usize, usize)]) -> Vec<bool> {
    let n_joints = edges.iter().map(|e| e.2 + 1).max().unwrap_or(0);
    let mut is_bridge = vec![false; n_joints];
    let mut adj: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n_parts];
    for &(a, b, j) in edges {
        adj[a].push((b, j));
        adj[b].push((a, j));
    }
    let mut disc = vec![usize::MAX; n_parts];
    let mut low = vec![0usize; n_parts];
    let mut time = 0;
    for root in 0..n_parts {
        if disc[root] != usize::MAX {
            continue;
        }
        // Iterative DFS: (node, edge used to enter, next adjacency index).
        let mut stack: Vec<(usize, Option<usize>, usize)> = vec![(root, None, 0)];
        disc[root] = time;
        low[root] = time;
        time += 1;
        while let Some(&mut (u, in_edge, ref mut next)) = stack.last_mut() {
            if *next < adj[u].len() {
                let (v, j) = adj[u][*next];
                *next += 1;
                if Some(j) == in_edge {
                    continue;
                }
                if disc[v] == usize::MAX {
                    disc[v] = time;
                    low[v] = time;
                    time += 1;
                    stack.push((v, Some(j), 0));
                } else {
                    low[u] = low[u].min(disc[v]);
                }
            } else {
                stack.pop();
                if let Some(&(p, _, _)) = stack.last() {
                    low[p] = low[p].min(low[u]);
                    if low[u] > disc[p]
                        && let Some(j) = in_edge
                    {
                        is_bridge[j] = true;
                    }
                }
            }
        }
    }
    is_bridge
}

impl Morph {
    /// Analyses `design` under `tuning`. Works on any robot (ids that do not
    /// resolve are ignored), but only a valid design is guaranteed to give
    /// valid bodies.
    pub fn new(design: &RobotSpec, tuning: &BodyTuning) -> Morph {
        let n_parts = design.parts.len();
        let index: HashMap<PartId, usize> = {
            let mut m = HashMap::new();
            for (i, p) in design.parts.iter().enumerate() {
                m.entry(p.id).or_insert(i);
            }
            m
        };
        let edges: Vec<(usize, usize, usize)> = design
            .joints
            .iter()
            .enumerate()
            .filter_map(|(k, j)| match (index.get(&j.a), index.get(&j.b)) {
                (Some(&a), Some(&b)) if a != b => Some((a, b, k)),
                _ => None,
            })
            .collect();
        let is_bridge = bridges(n_parts, &edges);

        // 2-edge-connected components: connected components without bridges.
        let mut raw_comp = vec![usize::MAX; n_parts];
        let mut raw_members: Vec<Vec<usize>> = Vec::new();
        for start in 0..n_parts {
            if raw_comp[start] != usize::MAX {
                continue;
            }
            let c = raw_members.len();
            raw_members.push(Vec::new());
            let mut stack = vec![start];
            raw_comp[start] = c;
            while let Some(u) = stack.pop() {
                raw_members[c].push(u);
                for &(a, b, j) in &edges {
                    if is_bridge[j] {
                        continue;
                    }
                    let v = if a == u {
                        b
                    } else if b == u {
                        a
                    } else {
                        continue;
                    };
                    if raw_comp[v] == usize::MAX {
                        raw_comp[v] = c;
                        stack.push(v);
                    }
                }
            }
            raw_members[c].sort_unstable();
        }

        // Bridge tree, breadth first from the core's component, then any
        // component not reached (only in invalid robots) as its own root.
        let core = index.get(&design.core).copied();
        let mut comp_order: Vec<usize> = Vec::new();
        let mut new_index = vec![usize::MAX; raw_members.len()];
        let mut comps: Vec<Comp> = Vec::new();
        let roots: Vec<usize> = core
            .map(|c| raw_comp[c])
            .into_iter()
            .chain(0..raw_members.len())
            .collect();
        for root in roots {
            if new_index[root] != usize::MAX {
                continue;
            }
            let mut queue = VecDeque::from([(root, None::<usize>, None::<usize>)]);
            new_index[root] = comps.len();
            comps.push(Comp {
                parts: raw_members[root].clone(),
                parent_joint: None,
            });
            comp_order.push(root);
            while let Some((c, _, _)) = queue.pop_front() {
                let ci = new_index[c];
                // Child components through bridges, in joint order.
                for &(a, b, j) in &edges {
                    if !is_bridge[j] {
                        continue;
                    }
                    let other = if raw_comp[a] == c {
                        raw_comp[b]
                    } else if raw_comp[b] == c {
                        raw_comp[a]
                    } else {
                        continue;
                    };
                    if new_index[other] != usize::MAX {
                        continue;
                    }
                    new_index[other] = comps.len();
                    comps.push(Comp {
                        parts: raw_members[other].clone(),
                        parent_joint: Some(j),
                    });
                    comp_order.push(other);
                    queue.push_back((other, Some(j), Some(ci)));
                }
            }
        }
        let mut comp_of = vec![0usize; n_parts];
        for (ci, c) in comps.iter().enumerate() {
            for &p in &c.parts {
                comp_of[p] = ci;
            }
        }
        let loop_set: Vec<bool> = (0..n_parts).map(|p| comps[comp_of[p]].parts.len() > 1).collect();

        // Pivots of single-part components.
        let mut pivot = vec![None; n_parts];
        for c in &comps {
            if c.parts.len() != 1 {
                continue;
            }
            let p = c.parts[0];
            pivot[p] = match c.parent_joint {
                Some(j) => Some(design.joints[j].anchor),
                None => {
                    let anchors: Vec<Vec2> = edges
                        .iter()
                        .filter(|&&(a, b, _)| a == p || b == p)
                        .map(|&(_, _, j)| design.joints[j].anchor)
                        .collect();
                    if anchors.is_empty() {
                        Some(design.parts[p].shape.center())
                    } else {
                        let sum = anchors.iter().fold(Vec2::ZERO, |s, &a| s + a);
                        Some(sum * (1.0 / anchors.len() as f32))
                    }
                }
            };
        }

        // Hinge reach per part.
        let mut hinge_reach = vec![0.0f32; n_parts];
        for &(a, b, j) in &edges {
            let anchor = design.joints[j].anchor;
            for p in [a, b] {
                let d = axis_distance(&design.parts[p].shape, anchor);
                if d.is_finite() {
                    hinge_reach[p] = hinge_reach[p].max(d);
                }
            }
        }

        // Mirror pairs of parts, matched in bridge-tree order.
        let locked_part = |i: usize| tuning.locked_parts.contains(&design.parts[i].id);
        let locked_joint = |k: usize| tuning.locked_joints.contains(&design.joints[k].id);
        let locked_sensor = |k: usize| tuning.locked_sensors.contains(&design.sensors[k].id());
        let xc = core.map(|c| design.parts[c].shape.center().x).unwrap_or(0.0);
        let mut partner: Vec<Option<usize>> = vec![None; n_parts];
        let mut self_mirror = vec![false; n_parts];
        if tuning.mirror {
            for i in 0..n_parts {
                let p = &design.parts[i];
                self_mirror[i] = shape_mirrors(&p.shape, &p.shape, xc);
            }
            let order: Vec<usize> = comps.iter().flat_map(|c| c.parts.iter().copied()).collect();
            let parent_part = |i: usize| -> Option<usize> {
                let c = &comps[comp_of[i]];
                c.parent_joint.map(|j| {
                    let jt = &design.joints[j];
                    let (a, b) = (index[&jt.a], index[&jt.b]);
                    if comp_of[a] == comp_of[i] { b } else { a }
                })
            };
            for &i in &order {
                if partner[i].is_some() || self_mirror[i] {
                    continue;
                }
                let pi = &design.parts[i];
                let candidates: Vec<usize> = (0..n_parts)
                    .filter(|&q| {
                        q != i
                            && partner[q].is_none()
                            && !self_mirror[q]
                            && design.parts[q].density == pi.density
                            && design.parts[q].friction == pi.friction
                            && shape_mirrors(&pi.shape, &design.parts[q].shape, xc)
                    })
                    .collect();
                if candidates.is_empty() {
                    continue;
                }
                let want = parent_part(i).map(|pp| partner[pp].unwrap_or(pp));
                let q = candidates
                    .iter()
                    .copied()
                    .find(|&q| want.is_some() && parent_part(q) == want)
                    .unwrap_or(candidates[0]);
                partner[i] = Some(q);
                partner[q] = Some(i);
            }
        }
        // The partner a mirror maps a part to (itself when self-mirrored),
        // before locks.
        let mirror_of = |i: usize| -> Option<usize> {
            if self_mirror[i] { Some(i) } else { partner[i] }
        };

        // Part groups (pairs dissolved by locks).
        let mut part_groups: Vec<Vec<usize>> = Vec::new();
        let mut pairs: Vec<[PartId; 2]> = Vec::new();
        for i in 0..n_parts {
            match partner[i] {
                Some(q) => {
                    if i < q {
                        part_groups.push(vec![i, q]);
                        pairs.push([design.parts[i].id, design.parts[q].id]);
                    }
                }
                _ => part_groups.push(vec![i]),
            }
        }

        // Joint groups.
        let n_joints = design.joints.len();
        let mut joint_partner: Vec<Option<(usize, bool)>> = vec![None; n_joints];
        if tuning.mirror {
            for k in 0..n_joints {
                if joint_partner[k].is_some() {
                    continue;
                }
                let j = &design.joints[k];
                let (Some(&a), Some(&b)) = (index.get(&j.a), index.get(&j.b)) else {
                    continue;
                };
                let (Some(ma), Some(mb)) = (mirror_of(a), mirror_of(b)) else {
                    continue;
                };
                for m in 0..n_joints {
                    if m == k || joint_partner[m].is_some() {
                        continue;
                    }
                    let o = &design.joints[m];
                    if index.get(&o.a) != Some(&ma) || index.get(&o.b) != Some(&mb) {
                        continue;
                    }
                    if !near(reflect(j.anchor, xc), o.anchor) || j.motor != o.motor {
                        continue;
                    }
                    let relation = match (j.limits, o.limits) {
                        (None, None) => Some(false),
                        (Some(l), Some(r)) if l == r => Some(false),
                        (Some(l), Some(r)) if l.min == -r.max && l.max == -r.min => Some(true),
                        _ => None,
                    };
                    if let Some(reflected) = relation {
                        joint_partner[k] = Some((m, false));
                        joint_partner[m] = Some((k, reflected));
                        break;
                    }
                }
            }
        }
        let mut joint_groups: Vec<Vec<(usize, bool)>> = Vec::new();
        for k in 0..n_joints {
            match joint_partner[k] {
                Some((m, refl)) => {
                    if k < m {
                        // The second member's flag says whether it is reflected.
                        let r = joint_partner[m].map(|x| x.1).unwrap_or(refl);
                        joint_groups.push(vec![(k, false), (m, r)]);
                    }
                }
                _ => joint_groups.push(vec![(k, false)]),
            }
        }

        // Sensor groups (rangefinders only matter).
        let n_sensors = design.sensors.len();
        let mut sensor_partner: Vec<Option<usize>> = vec![None; n_sensors];
        if tuning.mirror {
            for k in 0..n_sensors {
                if sensor_partner[k].is_some() {
                    continue;
                }
                let SensorSpec::Rangefinder { part, origin, angle, range, .. } = design.sensors[k] else {
                    continue;
                };
                let Some(mp) = index.get(&part).and_then(|&p| mirror_of(p)) else {
                    continue;
                };
                for m in 0..n_sensors {
                    if m == k || sensor_partner[m].is_some() {
                        continue;
                    }
                    let SensorSpec::Rangefinder {
                        part: p2,
                        origin: o2,
                        angle: a2,
                        range: r2,
                        ..
                    } = design.sensors[m]
                    else {
                        continue;
                    };
                    if index.get(&p2) == Some(&mp)
                        && near(reflect(origin, xc), o2)
                        && wrap(PI - angle - a2).abs() <= MIRROR_TOLERANCE
                        && range == r2
                    {
                        sensor_partner[k] = Some(m);
                        sensor_partner[m] = Some(k);
                        break;
                    }
                }
            }
        }
        let mut sensor_groups: Vec<Vec<(usize, bool)>> = Vec::new();
        for k in 0..n_sensors {
            match sensor_partner[k] {
                Some(m) => {
                    if k < m {
                        sensor_groups.push(vec![(k, false), (m, true)]);
                    }
                }
                _ => sensor_groups.push(vec![(k, false)]),
            }
        }

        // Values, in the documented order.
        let mut values: Vec<ValueDef> = Vec::new();
        let plain = |g: &[usize]| g.iter().map(|&i| (i, false)).collect::<Vec<_>>();
        let unlocked_parts = |g: &[usize]| g.iter().all(|&i| !locked_part(i));
        if tuning.lengths {
            for g in &part_groups {
                let ok = unlocked_parts(g)
                    && g.iter().all(|&i| {
                        !loop_set[i]
                            && capsule_length(&design.parts[i].shape).is_some_and(|l| l >= MIN_TUNABLE_LENGTH)
                    });
                if ok {
                    values.push(ValueDef { kind: ValueKind::Length, members: plain(g) });
                }
            }
        }
        for (on, kind) in [(tuning.radii, ValueKind::Radius), (tuning.densities, ValueKind::Density)] {
            if on {
                for g in &part_groups {
                    if unlocked_parts(g) {
                        values.push(ValueDef { kind, members: plain(g) });
                    }
                }
            }
        }
        let unlocked_joints = |g: &[(usize, bool)]| g.iter().all(|&(k, _)| !locked_joint(k));
        if tuning.motors {
            for g in &joint_groups {
                if unlocked_joints(g) && design.joints[g[0].0].motor.is_driven() {
                    values.push(ValueDef { kind: ValueKind::Torque, members: g.clone() });
                    values.push(ValueDef { kind: ValueKind::Speed, members: g.clone() });
                }
            }
        }
        if tuning.joint_limits {
            for g in &joint_groups {
                if !unlocked_joints(g) {
                    continue;
                }
                if let Some(l) = design.joints[g[0].0].limits {
                    if l.min < 0.0 {
                        values.push(ValueDef { kind: ValueKind::LimitMin, members: g.clone() });
                    }
                    if l.max > 0.0 {
                        values.push(ValueDef { kind: ValueKind::LimitMax, members: g.clone() });
                    }
                }
            }
        }
        if tuning.sensors {
            for g in &sensor_groups {
                let unlocked = g.iter().all(|&(k, _)| !locked_sensor(k));
                if unlocked && matches!(design.sensors[g[0].0], SensorSpec::Rangefinder { .. }) {
                    values.push(ValueDef { kind: ValueKind::Direction, members: g.clone() });
                    values.push(ValueDef { kind: ValueKind::Range, members: g.clone() });
                }
            }
        }

        let loop_parts = (0..n_parts).filter(|&i| loop_set[i]).map(|i| design.parts[i].id).collect();
        Morph {
            design_stats: robot_stats(design),
            design: design.clone(),
            tuning: tuning.clone(),
            values,
            pairs,
            loop_parts,
            comps,
            comp_of,
            pivot,
            hinge_reach,
        }
    }

    pub fn design(&self) -> &RobotSpec {
        &self.design
    }

    pub fn tuning(&self) -> &BodyTuning {
        &self.tuning
    }

    /// Number of body values (the length of the vector [`Morph::body`]
    /// expects).
    pub fn n_values(&self) -> usize {
        self.values.len()
    }

    /// The values in order (see the crate docs).
    pub fn values(&self) -> &[ValueDef] {
        &self.values
    }

    /// Mirror pairs of parts that share values.
    pub fn pairs(&self) -> &[[PartId; 2]] {
        &self.pairs
    }

    /// Parts in a closed loop of joints (their length is never tuned).
    pub fn loop_parts(&self) -> &[PartId] {
        &self.loop_parts
    }

    /// The design's [`BodyStats`] (`change` 0).
    pub fn design_stats(&self) -> BodyStats {
        self.design_stats
    }

    pub fn plan(&self) -> BodyPlan {
        BodyPlan {
            values: self.values.len() as u32,
            pairs: self.pairs.clone(),
            loop_parts: self.loop_parts.clone(),
            design: self.design_stats,
        }
    }

    /// Label of value `k`, e.g. `"part 2+4 length"`.
    pub fn label(&self, k: usize) -> String {
        let v = &self.values[k];
        let ids: Vec<String> = v
            .members
            .iter()
            .map(|&(i, _)| {
                if v.kind.is_part() {
                    self.design.parts[i].id.to_string()
                } else if v.kind.is_joint() {
                    self.design.joints[i].id.to_string()
                } else {
                    self.design.sensors[i].id().to_string()
                }
            })
            .collect();
        let what = if v.kind.is_part() {
            "part"
        } else if v.kind.is_joint() {
            "joint"
        } else {
            "sensor"
        };
        format!("{what} {} {}", ids.join("+"), v.kind.name())
    }

    /// `t = tanh(v)` of value `k` (0 for missing or non-finite values).
    fn squashed(values: &[f32], k: usize) -> f32 {
        let v = values.get(k).copied().unwrap_or(0.0);
        if v.is_finite() { v.tanh() } else { 0.0 }
    }

    /// The tuned body for `values` (see the crate docs for the mapping).
    pub fn body(&self, values: &[f32]) -> RobotSpec {
        let d = &self.design;
        let mut body = d.clone();
        let n_parts = d.parts.len();
        let ln_range = (1.0 + self.tuning.range.max(0.0)).ln();
        let factor = |t: f32| if t == 0.0 { 1.0 } else { (t * ln_range).exp() };

        let mut f = Factors {
            len: vec![1.0; n_parts],
            rad: vec![1.0; n_parts],
            den: vec![1.0; n_parts],
            torque: vec![1.0; d.joints.len()],
            speed: vec![1.0; d.joints.len()],
            min: vec![1.0; d.joints.len()],
            max: vec![1.0; d.joints.len()],
            turn: vec![0.0; d.sensors.len()],
            range: vec![1.0; d.sensors.len()],
        };
        for (k, v) in self.values.iter().enumerate() {
            let t = Self::squashed(values, k);
            if t == 0.0 {
                continue;
            }
            let x = factor(t);
            for &(i, reflected) in &v.members {
                match v.kind {
                    ValueKind::Length => f.len[i] = x,
                    ValueKind::Radius => f.rad[i] = x,
                    ValueKind::Density => f.den[i] = x,
                    ValueKind::Torque => f.torque[i] = x,
                    ValueKind::Speed => f.speed[i] = x,
                    ValueKind::LimitMin if reflected => f.max[i] = x,
                    ValueKind::LimitMin => f.min[i] = x,
                    ValueKind::LimitMax if reflected => f.min[i] = x,
                    ValueKind::LimitMax => f.max[i] = x,
                    ValueKind::Direction => {
                        let a = self.tuning.range * t;
                        f.turn[i] = if reflected { -a } else { a };
                    }
                    ValueKind::Range => f.range[i] = x,
                }
            }
        }

        // Geometry, then budget 1 (size): every tuned length and radius
        // times one common factor λ ≤ 1, the largest that fits (bisection,
        // never below 1 / (1 + range), where no tuned value exceeds the
        // design's any more).
        self.geometry(&mut body, &f.len, &f.rad);
        let budget = self.tuning.budget;
        let ds = self.design_stats;
        let fits = |b: &RobotSpec| {
            let bb = b.bounds();
            bb.is_empty()
                || (bb.width() <= budget.size * ds.width && bb.height() <= budget.size * ds.height)
        };
        let len_t = self.tuned_parts(ValueKind::Length);
        let rad_t = self.tuned_parts(ValueKind::Radius);
        let shrinkable = len_t.iter().any(|&t| t) || rad_t.iter().any(|&t| t);
        let scaled = |lambda: f32| -> (Vec<f32>, Vec<f32>) {
            let len = (0..n_parts).map(|i| if len_t[i] { f.len[i] * lambda } else { f.len[i] }).collect();
            let rad = (0..n_parts).map(|i| if rad_t[i] { f.rad[i] * lambda } else { f.rad[i] }).collect();
            (len, rad)
        };
        let floor = 1.0 / (1.0 + self.tuning.range.max(0.0));
        let mut lambda = 1.0f32;
        if !fits(&body) && shrinkable {
            let (mut lo, mut hi) = (floor, 1.0f32);
            let mut trial = body.clone();
            for _ in 0..24 {
                let mid = 0.5 * (lo + hi);
                let (len, rad) = scaled(mid);
                self.geometry(&mut trial, &len, &rad);
                if fits(&trial) {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            lambda = lo;
            let (len, rad) = scaled(lo);
            self.geometry(&mut body, &len, &rad);
        }

        for i in 0..n_parts {
            if f.den[i] != 1.0 {
                body.parts[i].density = (d.parts[i].density * f.den[i]).clamp(MIN_DENSITY, MAX_DENSITY);
            }
        }
        for (k, j) in d.joints.iter().enumerate() {
            let bj = &mut body.joints[k];
            if let MotorSpec::Servo { max_torque, max_speed } | MotorSpec::Spin { max_torque, max_speed } = j.motor {
                let tq = if f.torque[k] != 1.0 {
                    (max_torque * f.torque[k]).clamp(f32::MIN_POSITIVE, MAX_TORQUE)
                } else {
                    max_torque
                };
                let sp = if f.speed[k] != 1.0 {
                    (max_speed * f.speed[k]).clamp(f32::MIN_POSITIVE, MAX_MOTOR_SPEED)
                } else {
                    max_speed
                };
                bj.motor = match j.motor {
                    MotorSpec::Servo { .. } => MotorSpec::Servo { max_torque: tq, max_speed: sp },
                    _ => MotorSpec::Spin { max_torque: tq, max_speed: sp },
                };
            }
            if let Some(l) = j.limits
                && (f.min[k] != 1.0 || f.max[k] != 1.0)
            {
                let mut lo = l.min * f.min[k];
                let mut hi = l.max * f.max[k];
                let span = hi - lo;
                if span > MAX_LIMIT_SPAN {
                    let s = MAX_LIMIT_SPAN / span;
                    lo *= s;
                    hi *= s;
                } else if span < MIN_LIMIT_SPAN && span > 0.0 {
                    let s = MIN_LIMIT_SPAN / span;
                    lo *= s;
                    hi *= s;
                }
                bj.limits = Some(tobor_model::AngleLimits { min: lo, max: hi });
            }
        }
        for (k, s) in body.sensors.iter_mut().enumerate() {
            if let SensorSpec::Rangefinder { angle, range, .. } = s {
                if f.turn[k] != 0.0 {
                    *angle += f.turn[k];
                }
                if f.range[k] != 1.0 {
                    *range = (*range * f.range[k]).clamp(f32::MIN_POSITIVE, MAX_RANGE);
                }
            }
        }

        self.mass_budget(&mut body);
        // Still too heavy (densities locked, switched off or at their
        // lower limit): shrink the tuned lengths and radii further, by the
        // largest common factor that brings the mass inside (at the floor
        // no tuned length, radius or density exceeds the design's, so the
        // mass is at most the design's).
        let heavy = |b: &RobotSpec| b.mass() > ds.mass * budget.mass;
        if heavy(&body) && shrinkable {
            let (mut lo, mut hi) = (floor.min(lambda), lambda);
            let mut trial = body.clone();
            for _ in 0..24 {
                let mid = 0.5 * (lo + hi);
                let (len, rad) = scaled(mid);
                self.geometry(&mut trial, &len, &rad);
                if !heavy(&trial) && fits(&trial) {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            let (len, rad) = scaled(lo);
            self.geometry(&mut body, &len, &rad);
        }
        self.power_budget(&mut body);
        fit_extent(&mut body);
        body
    }

    /// Per part: whether a value of `kind` controls it.
    fn tuned_parts(&self, kind: ValueKind) -> Vec<bool> {
        let mut out = vec![false; self.design.parts.len()];
        for v in self.values.iter().filter(|v| v.kind == kind) {
            for &(i, _) in &v.members {
                out[i] = true;
            }
        }
        out
    }

    /// Per joint: whether a torque value controls it.
    fn tuned_torques(&self) -> Vec<bool> {
        let mut out = vec![false; self.design.joints.len()];
        for v in self.values.iter().filter(|v| v.kind == ValueKind::Torque) {
            for &(i, _) in &v.members {
                out[i] = true;
            }
        }
        out
    }

    /// Writes every part shape, joint anchor and rangefinder origin of
    /// `body` from the design under the given length and radius factors.
    fn geometry(&self, body: &mut RobotSpec, len_f: &[f32], rad_f: &[f32]) {
        let d = &self.design;
        let n_parts = d.parts.len();
        // Component by component from the core outward. Each part gets a
        // translation (None = 0) and, if stretched, a map.
        let mut shift: Vec<Option<Vec2>> = vec![None; n_parts];
        let joint_parts: Vec<Option<(usize, usize)>> = d
            .joints
            .iter()
            .map(|j| match (d.part_index(j.a), d.part_index(j.b)) {
                (Some(a), Some(b)) if a != b => Some((a, b)),
                _ => None,
            })
            .collect();
        let stretch = |i: usize| -> Option<Stretch> {
            let f = len_f[i];
            if f == 1.0 {
                return None;
            }
            let PartShape::Capsule { a, b, .. } = d.parts[i].shape else {
                return None;
            };
            let l = a.distance(b);
            if !(l >= MIN_TUNABLE_LENGTH) {
                return None;
            }
            let u = (b - a) * (1.0 / l);
            let pivot = self.pivot[i]?;
            let s0 = (pivot - a).dot(u).clamp(0.0, l);
            Some(Stretch { a, u, l, s0, f })
        };
        // The new position of a design-space point of part `i`.
        let place = |i: usize, p: Vec2, shift: &[Option<Vec2>]| -> Vec2 {
            let q = match stretch(i) {
                Some(s) => s.map(p),
                None => p,
            };
            match shift[i] {
                Some(t) => q + t,
                None => q,
            }
        };
        for c in &self.comps {
            // This component's shift comes from its parent hinge.
            let t = c.parent_joint.and_then(|j| {
                let (a, b) = joint_parts[j]?;
                let parent_side = if self.comp_of[a] == self.comp_of[c.parts[0]] { b } else { a };
                let anchor = d.joints[j].anchor;
                let moved = place(parent_side, anchor, &shift);
                if moved == anchor { None } else { Some(moved - anchor) }
            });
            for &p in &c.parts {
                shift[p] = t;
            }
        }
        for i in 0..n_parts {
            let r_design = d.parts[i].shape.radius();
            let mut r = r_design;
            if rad_f[i] != 1.0 {
                r = (r_design * rad_f[i]).clamp(MIN_RADIUS, MAX_RADIUS);
                if rad_f[i] < 1.0 {
                    r = r.max(self.hinge_reach[i].min(r_design));
                }
            }
            body.parts[i].shape = match d.parts[i].shape {
                PartShape::Capsule { a, b, .. } => PartShape::Capsule {
                    a: place(i, a, &shift),
                    b: place(i, b, &shift),
                    radius: r,
                },
                PartShape::Circle { center, .. } => PartShape::Circle {
                    center: place(i, center, &shift),
                    radius: r,
                },
            };
        }
        for (k, j) in d.joints.iter().enumerate() {
            if let Some((a, b)) = joint_parts[k] {
                // A hinge between two components moves with the parent one
                // (the child is placed so that it stays put relative to the
                // child); a hinge inside a component moves with it.
                let pa = if self.comp_of[a] == self.comp_of[b] {
                    a
                } else if self.comps[self.comp_of[a]].parent_joint == Some(k) {
                    b
                } else {
                    a
                };
                body.joints[k].anchor = place(pa, j.anchor, &shift);
            }
        }
        for (k, s) in d.sensors.iter().enumerate() {
            if let SensorSpec::Rangefinder { part, origin, .. } = *s
                && let Some(i) = d.part_index(part)
                && let SensorSpec::Rangefinder { origin: o, .. } = &mut body.sensors[k]
            {
                *o = place(i, origin, &shift);
            }
        }
    }

    /// Budget 2 (mass) on tuned densities only.
    fn mass_budget(&self, body: &mut RobotSpec) {
        let budget = self.tuning.budget;
        let design = self.design_stats;
        // 2. Mass: one factor on every tuned density.
        let tuned = self.tuned_parts(ValueKind::Density);
        let m = body.mass();
        let (lo, hi) = (design.mass / budget.mass, design.mass * budget.mass);
        if tuned.iter().any(|&t| t) && m.is_finite() && m > 0.0 && (m > hi || m < lo) {
            let target = if m > hi { hi } else { lo };
            let fixed: f32 = body
                .parts
                .iter()
                .zip(&tuned)
                .filter(|(_, t)| !**t)
                .map(|(p, _)| p.density * p.shape.area())
                .sum();
            let free: Vec<(f32, f32)> = body
                .parts
                .iter()
                .zip(&tuned)
                .filter(|(_, t)| **t)
                .map(|(p, _)| (p.density, p.shape.area()))
                .collect();
            let mass_at = |k: f32| -> f32 {
                fixed + free.iter().map(|(d, a)| (d * k).clamp(MIN_DENSITY, MAX_DENSITY) * a).sum::<f32>()
            };
            let free_mass = m - fixed;
            let mut k = if free_mass > 0.0 { (target - fixed).max(0.0) / free_mass } else { 1.0 };
            if (mass_at(k) - target).abs() > 1e-4 * target {
                // Some densities hit a limit (or the bound is out of reach):
                // bisect on the common factor (the mass is non-decreasing in
                // it), keeping the side inside the bound.
                let d_min = free.iter().map(|x| x.0).fold(f32::INFINITY, f32::min).max(MIN_DENSITY);
                let (mut a, mut b) = if m > hi { (0.0, 1.0) } else { (1.0, MAX_DENSITY / d_min) };
                for _ in 0..60 {
                    let mid = 0.5 * (a + b);
                    if mass_at(mid) >= target {
                        b = mid;
                    } else {
                        a = mid;
                    }
                }
                k = if m > hi { a } else { b };
            }
            for (p, t) in body.parts.iter_mut().zip(&tuned) {
                if *t {
                    p.density = (p.density * k).clamp(MIN_DENSITY, MAX_DENSITY);
                }
            }
        }
    }

    /// Budget 3 (power) on tuned torques only.
    fn power_budget(&self, body: &mut RobotSpec) {
        let budget = self.tuning.budget;
        let design = self.design_stats;
        // 3. Power: one factor on every tuned torque.
        let tuned = self.tuned_torques();
        let p = motor_power(body);
        let cap = design.power * budget.power;
        if p.is_finite() && p > cap && p > 0.0 {
            let power = |j: &tobor_model::JointSpec| match j.motor {
                MotorSpec::Servo { max_torque, max_speed } | MotorSpec::Spin { max_torque, max_speed } => {
                    max_torque * max_speed
                }
                MotorSpec::Passive { .. } => 0.0,
            };
            let fixed: f32 = body.joints.iter().zip(&tuned).filter(|(_, t)| !**t).map(|(j, _)| power(j)).sum();
            let free = p - fixed;
            if free > 0.0 {
                // A hair below the cap so that rounding never leaves it above.
                let k = ((cap - fixed).max(0.0) / free * (1.0 - 1e-5)).min(1.0);
                for (j, t) in body.joints.iter_mut().zip(&tuned) {
                    if !*t {
                        continue;
                    }
                    if let MotorSpec::Servo { max_torque, .. } | MotorSpec::Spin { max_torque, .. } = &mut j.motor {
                        *max_torque = (*max_torque * k).max(f32::MIN_POSITIVE);
                    }
                }
            }
        }
    }

    /// [`BodyStats`] of a body of this design (`change` measured against
    /// the design, see [`Morph::changes`]).
    pub fn stats(&self, body: &RobotSpec) -> BodyStats {
        let mut s = robot_stats(body);
        let ch = self.changes(body);
        s.change = if ch.is_empty() {
            0.0
        } else {
            (ch.iter().map(|c| c.change as f64).sum::<f64>() / ch.len() as f64) as f32
        };
        s
    }

    /// How far every value has moved in `body` (a body of this design),
    /// in value order.
    pub fn changes(&self, body: &RobotSpec) -> Vec<ValueChange> {
        let d = &self.design;
        let ln_range = (1.0 + self.tuning.range.max(0.0)).ln();
        let ratio_change = |a: f32, b: f32| -> f32 {
            if !(a != 0.0 && b != 0.0 && ln_range > 0.0) {
                return if a == b { 0.0 } else { 1.0 };
            }
            let r = (b / a).abs().ln().abs() / ln_range;
            if r.is_finite() { r.min(1.0) } else { 1.0 }
        };
        let motor = |m: &MotorSpec| match *m {
            MotorSpec::Servo { max_torque, max_speed } | MotorSpec::Spin { max_torque, max_speed } => {
                (max_torque, max_speed)
            }
            MotorSpec::Passive { .. } => (0.0, 0.0),
        };
        let rf = |s: &SensorSpec| match *s {
            SensorSpec::Rangefinder { angle, range, .. } => (angle, range),
            SensorSpec::Contact { .. } => (0.0, 0.0),
        };
        self.values
            .iter()
            .enumerate()
            .map(|(k, v)| {
                let i = v.members[0].0;
                let (design, tuned) = match v.kind {
                    ValueKind::Length => (
                        capsule_length(&d.parts[i].shape).unwrap_or(0.0),
                        body.parts.get(i).and_then(|p| capsule_length(&p.shape)).unwrap_or(0.0),
                    ),
                    ValueKind::Radius => (
                        d.parts[i].shape.radius(),
                        body.parts.get(i).map(|p| p.shape.radius()).unwrap_or(0.0),
                    ),
                    ValueKind::Density => {
                        (d.parts[i].density, body.parts.get(i).map(|p| p.density).unwrap_or(0.0))
                    }
                    ValueKind::Torque => (
                        motor(&d.joints[i].motor).0,
                        body.joints.get(i).map(|j| motor(&j.motor).0).unwrap_or(0.0),
                    ),
                    ValueKind::Speed => (
                        motor(&d.joints[i].motor).1,
                        body.joints.get(i).map(|j| motor(&j.motor).1).unwrap_or(0.0),
                    ),
                    ValueKind::LimitMin => (
                        d.joints[i].limits.map(|l| l.min).unwrap_or(0.0),
                        body.joints.get(i).and_then(|j| j.limits).map(|l| l.min).unwrap_or(0.0),
                    ),
                    ValueKind::LimitMax => (
                        d.joints[i].limits.map(|l| l.max).unwrap_or(0.0),
                        body.joints.get(i).and_then(|j| j.limits).map(|l| l.max).unwrap_or(0.0),
                    ),
                    ValueKind::Direction => {
                        (rf(&d.sensors[i]).0, body.sensors.get(i).map(|s| rf(s).0).unwrap_or(0.0))
                    }
                    ValueKind::Range => {
                        (rf(&d.sensors[i]).1, body.sensors.get(i).map(|s| rf(s).1).unwrap_or(0.0))
                    }
                };
                let change = match v.kind {
                    ValueKind::Direction => {
                        if self.tuning.range > 0.0 {
                            (wrap(tuned - design).abs() / self.tuning.range).min(1.0)
                        } else {
                            0.0
                        }
                    }
                    _ => ratio_change(design, tuned),
                };
                ValueChange {
                    index: k,
                    label: self.label(k),
                    design,
                    tuned,
                    change,
                }
            })
            .collect()
    }
}

/// Every factor of one body, before the budgets.
struct Factors {
    len: Vec<f32>,
    rad: Vec<f32>,
    den: Vec<f32>,
    torque: Vec<f32>,
    speed: Vec<f32>,
    min: Vec<f32>,
    max: Vec<f32>,
    turn: Vec<f32>,
    range: Vec<f32>,
}

/// The length stretch of one capsule (see the crate docs).
#[derive(Debug, Clone, Copy)]
struct Stretch {
    a: Vec2,
    u: Vec2,
    l: f32,
    s0: f32,
    f: f32,
}

impl Stretch {
    fn map(&self, p: Vec2) -> Vec2 {
        let rel = p - self.a;
        let s = rel.dot(self.u);
        let n = rel - self.u * s;
        let inside = s.clamp(0.0, self.l);
        let g = self.s0 + self.f * (inside - self.s0) + (s - inside);
        self.a + self.u * g + n
    }
}

/// Scales every position and radius of `body` about `c` by `s`.
fn scale_about(body: &mut RobotSpec, c: Vec2, s: f32) {
    let m = |p: Vec2| c + (p - c) * s;
    for p in &mut body.parts {
        p.shape = match p.shape {
            PartShape::Capsule { a, b, radius } => PartShape::Capsule {
                a: m(a),
                b: m(b),
                radius: (radius * s).max(MIN_RADIUS),
            },
            PartShape::Circle { center, radius } => PartShape::Circle {
                center: m(center),
                radius: (radius * s).max(MIN_RADIUS),
            },
        };
    }
    for j in &mut body.joints {
        j.anchor = m(j.anchor);
    }
    for sn in &mut body.sensors {
        if let SensorSpec::Rangefinder { origin, .. } = sn {
            *origin = m(*origin);
        }
    }
}

/// Moves (and if needed shrinks) a body whose coordinates leave
/// `MAX_ROBOT_EXTENT`.
fn fit_extent(body: &mut RobotSpec) {
    let lim = MAX_ROBOT_EXTENT * 0.999;
    let out = |body: &RobotSpec| {
        body.parts.iter().any(|p| {
            let pts: Vec<Vec2> = match p.shape {
                PartShape::Capsule { a, b, .. } => vec![a, b],
                PartShape::Circle { center, .. } => vec![center],
            };
            pts.iter().any(|q| q.x.abs() > lim || q.y.abs() > lim)
        })
    };
    if !out(body) {
        return;
    }
    let bb = body.bounds();
    let c = bb.center();
    let t = Vec2::ZERO - c;
    for p in &mut body.parts {
        p.shape = match p.shape {
            PartShape::Capsule { a, b, radius } => PartShape::Capsule { a: a + t, b: b + t, radius },
            PartShape::Circle { center, radius } => PartShape::Circle { center: center + t, radius },
        };
    }
    for j in &mut body.joints {
        j.anchor = j.anchor + t;
    }
    for sn in &mut body.sensors {
        if let SensorSpec::Rangefinder { origin, .. } = sn {
            *origin = *origin + t;
        }
    }
    if out(body) {
        let half = 0.5 * bb.width().max(bb.height());
        if half > 0.0 {
            scale_about(body, Vec2::ZERO, lim / half * 0.99);
        }
    }
}
