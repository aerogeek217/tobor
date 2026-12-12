//! Rapier2D backend (the reference implementation).

use super::Tick;
use crate::blueprint::{JointInfo, MotorKind, PartGeom, PartInfo, RobotData, V2};
use crate::consts::*;
use crate::blueprint::CourseData;
use rapier2d::prelude::*;
use tobor_model::{CourseSpec, RobotSpec};

/// Backend-specific constants (re-exported at the crate root).
pub mod consts {
    /// Rapier steps per control tick.
    pub const PHYSICS_STEPS_PER_TICK: u32 = 2;
    /// Rapier solver iterations (TGS-soft sub-steps) per physics step.
    pub const SOLVER_ITERATIONS: usize = 6;
    /// Softness of the joints' locked degrees of freedom (natural frequency in
    /// Hz and damping ratio). Rapier's default (10⁶ Hz, ζ = 1) corrects joint
    /// separation in a single step, which turns hard impacts into large
    /// bounces; this keeps joints visually rigid (≈0.1 mm sag under gravity)
    /// while correcting separation without injecting energy.
    pub const JOINT_SOFTNESS_HZ: f32 = 120.0;
    pub const JOINT_SOFTNESS_DAMPING: f32 = 5.0;
    /// Velocity error (fraction of `max_speed`) at which a motor reaches
    /// `max_torque`.
    pub const MOTOR_SLIP: f32 = 0.05;
}
use consts::*;

type RV = Vector;

#[inline]
fn rv(p: V2) -> RV {
    RV::new(p.x, p.y)
}

#[inline]
fn mv(p: RV) -> V2 {
    V2::new(p.x, p.y)
}

/// Collision groups: robot parts touch terrain only, never each other.
const ROBOT_GROUPS: InteractionGroups = InteractionGroups::new(Group::GROUP_1, Group::GROUP_2, InteractionTestMode::And);
const TERRAIN_GROUPS: InteractionGroups =
    InteractionGroups::new(Group::GROUP_2, Group::GROUP_1, InteractionTestMode::And);

/// Damping (N·m·s/rad) of the implicit velocity motor used for servos and
/// spin motors: the motor reaches `max_torque` at a velocity error of
/// `MOTOR_SLIP × max_speed`. Rapier solves it implicitly, so it is stable
/// however stiff it is; `max_torque` caps the impulse.
fn motor_damping(max_torque: f32, max_speed: f32) -> f32 {
    max_torque / (MOTOR_SLIP * max_speed).max(1e-3)
}

pub(crate) struct RobotProto {
    bodies: RigidBodySet,
    colliders: ColliderSet,
    joints: ImpulseJointSet,
    part_bodies: Vec<RigidBodyHandle>,
    part_colliders: Vec<ColliderHandle>,
    joint_handles: Vec<ImpulseJointHandle>,
}

impl RobotProto {
    pub fn new(spec: &RobotSpec, parts: &[PartInfo], joint_infos: &[JointInfo]) -> Self {
        let mut bodies = RigidBodySet::new();
        let mut colliders = ColliderSet::new();
        let mut joints = ImpulseJointSet::new();
        let mut part_bodies = Vec::with_capacity(parts.len());
        let mut part_colliders = Vec::with_capacity(parts.len());

        for (i, (p, info)) in spec.parts.iter().zip(parts).enumerate() {
            let builder = match info.geom {
                PartGeom::Capsule { a, b, r } => ColliderBuilder::capsule_from_endpoints(rv(a), rv(b), r),
                PartGeom::Circle { c, r } => ColliderBuilder::ball(r).translation(rv(c)),
            };
            let body = bodies.insert(RigidBodyBuilder::dynamic().can_sleep(false).translation(RV::ZERO));
            let collider = builder
                .density(p.density)
                .friction(p.friction)
                .friction_combine_rule(CoefficientCombineRule::Multiply)
                .restitution(0.0)
                .restitution_combine_rule(CoefficientCombineRule::Min)
                .collision_groups(ROBOT_GROUPS)
                .user_data(i as u128);
            let ch = colliders.insert_with_parent(collider, body, &mut bodies);
            part_bodies.push(body);
            part_colliders.push(ch);
        }

        let mut joint_handles = Vec::with_capacity(joint_infos.len());
        for j in joint_infos {
            let anchor = rv(j.anchor);
            let mut jb = RevoluteJointBuilder::new()
                .local_anchor1(anchor)
                .local_anchor2(anchor)
                .contacts_enabled(false)
                .softness(SpringCoefficients::new(JOINT_SOFTNESS_HZ, JOINT_SOFTNESS_DAMPING));
            if let Some((lo, hi)) = j.physics_limits {
                jb = jb.limits([lo, hi]);
            }
            match j.motor {
                MotorKind::Passive => {
                    if j.stiffness > 0.0 || j.damping > 0.0 {
                        jb = jb
                            .motor_model(MotorModel::ForceBased)
                            .motor_position(0.0, j.stiffness, j.damping);
                    }
                }
                MotorKind::Servo { max_torque, max_speed } | MotorKind::Spin { max_torque, max_speed } => {
                    jb = jb
                        .motor_model(MotorModel::ForceBased)
                        .motor_velocity(0.0, motor_damping(max_torque, max_speed))
                        .motor_max_force(max_torque);
                }
            }
            joint_handles.push(joints.insert(part_bodies[j.a], part_bodies[j.b], jb.build(), true));
        }

        RobotProto {
            bodies,
            colliders,
            joints,
            part_bodies,
            part_colliders,
            joint_handles,
        }
    }
}

pub(crate) struct CourseProto {
    /// The terrain collider prototype (fixed, no parent). Its shape is an
    /// `Arc`, so cloning it into a world does not copy the geometry.
    terrain: Collider,
    shape: SharedShape,
}

impl CourseProto {
    /// `None` if the terrain has no segment of non-zero length.
    pub fn new(canon: &CourseSpec) -> Option<Self> {
        // Every segment becomes a capsule of radius TERRAIN_RADIUS, all in one
        // compound shape.
        let mut pieces = Vec::new();
        for pl in &canon.terrain {
            for w in pl.points.windows(2) {
                let (a, b) = (rv(w[0]), rv(w[1]));
                if a.distance(b) < 1e-5 {
                    continue;
                }
                let mid = (a + b) * 0.5;
                pieces.push((Pose::from_translation(mid), SharedShape::capsule(a - mid, b - mid, TERRAIN_RADIUS)));
            }
        }
        if pieces.is_empty() {
            return None;
        }
        let shape = SharedShape::compound(pieces);
        let terrain = ColliderBuilder::new(shape.clone())
            .friction(1.0)
            .friction_combine_rule(CoefficientCombineRule::Multiply)
            .restitution(0.0)
            .restitution_combine_rule(CoefficientCombineRule::Min)
            .collision_groups(TERRAIN_GROUPS)
            .user_data(u128::MAX)
            .build();
        Some(CourseProto { terrain, shape })
    }

    #[inline]
    pub fn cast_ray(&self, origin: V2, dir: V2, range: f32) -> Option<f32> {
        let ray = Ray::new(rv(origin), rv(dir));
        self.shape.cast_ray(&Pose::identity(), &ray, range, true)
    }
}

pub(crate) struct World {
    pipeline: PhysicsPipeline,
    params: IntegrationParameters,
    islands: IslandManager,
    broad_phase: BroadPhaseBvh,
    narrow_phase: NarrowPhase,
    bodies: RigidBodySet,
    colliders: ColliderSet,
    joints: ImpulseJointSet,
    multibody_joints: MultibodyJointSet,
    soft_bodies: SoftBodySet,
    ccd: CCDSolver,
    terrain: ColliderHandle,
    part_bodies: Vec<RigidBodyHandle>,
    joint_handles: Vec<ImpulseJointHandle>,

    /// Per joint: |commanded motor speed| ÷ max_speed during the last step.
    drive: Vec<f32>,
    /// Per joint: unwrapped joint angle (rad, 0 = rest).
    angle: Vec<f32>,
    /// Per joint: joint angle wrapped to (−π, π] at the last step.
    wrapped: Vec<f32>,
    /// Per part: touching terrain at the end of the last step.
    touching: Vec<bool>,
    /// Per joint: reference angle of spin motors (the integral of the target
    /// speed, kept within `SPIN_HOLD_WINDOW` of the actual angle).
    spin_ref: Vec<f32>,
}

#[inline]
fn wrap_angle(a: f32) -> f32 {
    let mut a = a % std::f32::consts::TAU;
    if a > std::f32::consts::PI {
        a -= std::f32::consts::TAU;
    } else if a <= -std::f32::consts::PI {
        a += std::f32::consts::TAU;
    }
    a
}

impl World {
    pub fn new(
        r: &RobotData,
        c: &CourseData,
        offset: V2,
        friction: Option<&[f32]>,
        torque_scale: &[f32],
        _target: &[f32],
    ) -> World {
        let p = &r.proto;
        let n_parts = r.parts.len();
        let n_joints = r.joint_infos.len();
        let mut bodies = p.bodies.clone();
        let mut colliders = p.colliders.clone();
        let mut joints = p.joints.clone();
        for &h in &p.part_bodies {
            bodies[h].set_translation(rv(offset), false);
        }
        if let Some(f) = friction {
            for (i, &ch) in p.part_colliders.iter().enumerate() {
                colliders[ch].set_friction(f[i]);
            }
        }
        for (k, j) in r.joint_infos.iter().enumerate() {
            if let MotorKind::Servo { max_torque, .. } | MotorKind::Spin { max_torque, .. } = j.motor {
                let s = torque_scale[k];
                if s != 1.0
                    && let Some(joint) = joints.get_mut(p.joint_handles[k], false)
                {
                    joint.data.set_motor_max_force(JointAxis::AngX, max_torque * s);
                }
            }
        }
        let terrain = colliders.insert(c.terrain.terrain.clone());

        let params = IntegrationParameters {
            dt: 1.0 / (TICK_HZ * PHYSICS_STEPS_PER_TICK as f32),
            num_solver_iterations: SOLVER_ITERATIONS,
            normalized_max_linear_velocity: MAX_LINEAR_SPEED,
            // Contact recycling would leave contact distances stale, breaking
            // contact sensors and fall detection.
            contact_recycling: false,
            // Without friction in the bias (penetration-correction) pass, feet
            // slide during position correction and a standing biped slowly
            // rocks itself over.
            friction_in_bias_pass: true,
            ..IntegrationParameters::default()
        };
        let mut pipeline = PhysicsPipeline::new();
        pipeline.counters.disable();

        World {
            pipeline,
            params,
            islands: IslandManager::new(),
            broad_phase: BroadPhaseBvh::new(),
            narrow_phase: NarrowPhase::new(),
            bodies,
            colliders,
            joints,
            multibody_joints: MultibodyJointSet::new(),
            soft_bodies: SoftBodySet::new(),
            ccd: CCDSolver::new(),
            terrain,
            part_bodies: p.part_bodies.clone(),
            joint_handles: p.joint_handles.clone(),
            drive: vec![0.0; n_joints],
            angle: vec![0.0; n_joints],
            wrapped: vec![0.0; n_joints],
            touching: vec![false; n_parts],
            spin_ref: vec![0.0; n_joints],
        }
    }

    pub fn step(&mut self, r: &RobotData, target: &[f32], _torque_scale: &[f32], _t_end: f32) -> Tick {
        let mut tick = Tick {
            steps: 0,
            fell: false,
            nonfinite: false,
        };
        for _ in 0..PHYSICS_STEPS_PER_TICK {
            self.apply_motors(r, target);
            self.pipeline.step(
                Vector::new(0.0, -tobor_model::GRAVITY),
                &self.params,
                &mut self.islands,
                &mut self.broad_phase,
                &mut self.narrow_phase,
                &mut self.bodies,
                &mut self.colliders,
                &mut self.joints,
                &mut self.multibody_joints,
                &mut self.soft_bodies,
                &mut self.ccd,
                &(),
                &(),
            );
            tick.steps += 1;
            if !self.pipeline.quarantine().is_empty() {
                tick.nonfinite = true;
                break;
            }
            self.update_joint_angles(r);
            if self.update_touching(r) {
                tick.fell = true;
            }
        }
        tick
    }

    fn apply_motors(&mut self, r: &RobotData, target: &[f32]) {
        let dt = self.params.dt;
        for (k, j) in r.joint_infos.iter().enumerate() {
            let (v, max_torque, max_speed) = match j.motor {
                MotorKind::Passive => continue,
                MotorKind::Servo { max_torque, max_speed } => (
                    (SERVO_GAIN * (target[k] - self.angle[k])).clamp(-max_speed, max_speed),
                    max_torque,
                    max_speed,
                ),
                MotorKind::Spin { max_torque, max_speed } => {
                    // Velocity target plus a position term on the integrated
                    // target, so a commanded speed is tracked without slip and
                    // a zero command holds the wheel still (no solver creep).
                    self.spin_ref[k] = (self.spin_ref[k] + target[k] * dt)
                        .clamp(self.angle[k] - SPIN_HOLD_WINDOW, self.angle[k] + SPIN_HOLD_WINDOW);
                    (
                        (target[k] + SERVO_GAIN * (self.spin_ref[k] - self.angle[k])).clamp(-max_speed, max_speed),
                        max_torque,
                        max_speed,
                    )
                }
            };
            self.drive[k] = v.abs() / max_speed;
            if let Some(joint) = self.joints.get_mut(self.joint_handles[k], false) {
                joint
                    .data
                    .set_motor_velocity(JointAxis::AngX, v, motor_damping(max_torque, max_speed));
            }
        }
    }

    fn update_joint_angles(&mut self, r: &RobotData) {
        for (k, j) in r.joint_infos.iter().enumerate() {
            let ra = self.bodies[self.part_bodies[j.a]].rotation().angle();
            let rb = self.bodies[self.part_bodies[j.b]].rotation().angle();
            let w = wrap_angle(rb - ra);
            self.angle[k] += wrap_angle(w - self.wrapped[k]);
            self.wrapped[k] = w;
        }
    }

    /// Refreshes `touching`; returns true if a fragile part touches terrain.
    fn update_touching(&mut self, r: &RobotData) -> bool {
        self.touching.fill(false);
        let mut fell = false;
        for pair in self.narrow_phase.contact_pairs_with(self.terrain) {
            let other = if pair.collider1 == self.terrain {
                pair.collider2
            } else {
                pair.collider1
            };
            let touch = pair
                .manifolds()
                .iter()
                .any(|m| m.points.iter().any(|p| p.dist <= TOUCH_DISTANCE));
            if !touch {
                continue;
            }
            if let Some(c) = self.colliders.get(other) {
                let i = c.user_data as usize;
                if i < self.touching.len() {
                    self.touching[i] = true;
                    fell |= r.parts[i].fragile;
                }
            }
        }
        fell
    }

    #[inline]
    fn body(&self, i: usize) -> &RigidBody {
        &self.bodies[self.part_bodies[i]]
    }

    pub fn is_finite(&self) -> bool {
        self.part_bodies.iter().all(|&h| {
            let b = &self.bodies[h];
            b.is_enabled()
                && b.translation().is_finite()
                && b.rotation().is_finite()
                && b.linvel().is_finite()
                && b.angvel().is_finite()
        })
    }

    #[inline]
    pub fn sin_cos(&self, i: usize) -> (f32, f32) {
        let rot = *self.body(i).rotation();
        (rot.sin(), rot.cos())
    }

    #[inline]
    pub fn angvel(&self, i: usize) -> f32 {
        self.body(i).angvel()
    }

    #[inline]
    pub fn linvel(&self, i: usize) -> V2 {
        mv(self.body(i).linvel())
    }

    #[inline]
    pub fn transform_point(&self, i: usize, p: V2) -> V2 {
        mv(self.body(i).position().transform_point(rv(p)))
    }

    #[inline]
    pub fn rotate_vector(&self, i: usize, v: V2) -> V2 {
        mv(self.body(i).position().rotation.transform_vector(rv(v)))
    }

    #[inline]
    pub fn transform(&self, i: usize) -> (f32, f32, f32) {
        let p = self.body(i).position();
        (p.translation.x, p.translation.y, p.rotation.angle())
    }

    #[inline]
    pub fn joint_angles(&self) -> &[f32] {
        &self.angle
    }

    #[inline]
    pub fn touching(&self) -> &[bool] {
        &self.touching
    }

    #[inline]
    pub fn drive(&self) -> &[f32] {
        &self.drive
    }

    // Moving parts: this backend refuses courses that have any (see
    // `CourseBlueprint::new`), so there is never anything to report.

    #[inline]
    pub fn write_mover_transforms(&self, _out: &mut [f32]) {}

    #[inline]
    pub fn cast_ray_movers(&self, _origin: V2, _dir: V2, _range: f32) -> Option<f32> {
        None
    }

    #[inline]
    pub fn ground_velocity(&self, _i: usize) -> V2 {
        V2::ZERO
    }
}