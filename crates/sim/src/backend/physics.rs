//! `tobor-physics` backend: the purpose-built engine.
//!
//! One physics step = one `World::step` of a whole control tick (a collision
//! pass plus `PHYSICS_SUBSTEPS` soft-step sub-steps). Servo and spin targets
//! are handed to the engine's motors, which re-evaluate the servo law and the
//! spin hold every sub-step.

use super::Tick;
use crate::blueprint::{CourseData, JointInfo, MotorKind, PartGeom, PartInfo, RobotData, V2};
use crate::consts::*;
use std::sync::Arc;
use tobor_model::{CourseSpec, RobotSpec};
use tobor_physics as tp;

/// Backend-specific constants (re-exported at the crate root).
pub mod consts {
    /// Physics steps per control tick: one engine step covers the whole tick.
    pub const PHYSICS_STEPS_PER_TICK: u32 = 1;
    /// Solver sub-steps per physics step (`tobor_physics::Settings::substeps`).
    pub const PHYSICS_SUBSTEPS: u32 = 8;
}
use consts::*;

#[inline]
fn tv(p: V2) -> tp::Vec2 {
    tp::Vec2::new(p.x, p.y)
}

#[inline]
fn mv(p: tp::Vec2) -> V2 {
    V2::new(p.x, p.y)
}

fn settings() -> tp::Settings {
    tp::Settings {
        substeps: PHYSICS_SUBSTEPS,
        max_linear_speed: MAX_LINEAR_SPEED,
        touch_distance: TOUCH_DISTANCE,
        ..tp::Settings::default()
    }
}

pub(crate) struct RobotProto {
    model: Arc<tp::RobotModel>,
}

impl RobotProto {
    pub fn new(spec: &RobotSpec, parts: &[PartInfo], joint_infos: &[JointInfo]) -> Self {
        let bodies: Vec<tp::BodyDef> = spec
            .parts
            .iter()
            .zip(parts)
            .map(|(p, info)| tp::BodyDef {
                shape: match info.geom {
                    PartGeom::Capsule { a, b, r } => tp::Shape::Capsule {
                        a: tv(a),
                        b: tv(b),
                        radius: r,
                    },
                    PartGeom::Circle { c, r } => tp::Shape::Circle { center: tv(c), radius: r },
                },
                density: p.density,
                friction: p.friction,
                fixed: false,
            })
            .collect();
        let joints: Vec<tp::JointDef> = joint_infos
            .iter()
            .map(|j| tp::JointDef {
                a: j.a,
                b: j.b,
                anchor: tv(j.anchor),
                limits: j.physics_limits,
                stiffness: j.stiffness,
                damping: j.damping,
            })
            .collect();
        // The spec is validated, so the model is always constructible.
        let model = tp::RobotModel::new(&bodies, &joints, settings()).expect("validated robot is a valid physics model");
        RobotProto { model: Arc::new(model) }
    }
}

pub(crate) struct CourseProto {
    terrain: Arc<tp::Terrain>,
    /// The canonical course's moving parts (`None` without any).
    movers: Option<Arc<tp::MoverSet>>,
}

impl CourseProto {
    /// `None` if the terrain has no segment of non-zero length (points
    /// closer than the engine's merging distance are one point). `canon`
    /// must be valid (so its moving parts are).
    pub fn new(canon: &CourseSpec) -> Option<Self> {
        let t = tp::spec::terrain(canon, TERRAIN_RADIUS).ok()?;
        let movers = (!canon.movers.is_empty())
            .then(|| Arc::new(tp::spec::movers(canon).expect("validated course has valid moving parts")));
        Some(CourseProto {
            terrain: Arc::new(t),
            movers,
        })
    }

    #[inline]
    pub fn cast_ray(&self, origin: V2, dir: V2, range: f32) -> Option<f32> {
        self.terrain.ray_cast(tv(origin), tv(dir), range)
    }
}

pub(crate) struct World {
    /// Boxed: the engine's world is a ~20 KB fixed-capacity value, and an
    /// `Episode` gets moved around.
    w: Box<tp::World>,
    angle: Vec<f32>,
    touching: Vec<bool>,
    drive: Vec<f32>,
}

fn motor(j: &JointInfo, target: f32, scale: f32) -> tp::Motor {
    match j.motor {
        MotorKind::Passive => tp::Motor::Off,
        MotorKind::Servo { max_torque, max_speed } => tp::Motor::Servo {
            target,
            gain: SERVO_GAIN,
            max_speed,
            max_torque: max_torque * scale,
        },
        MotorKind::Spin { max_torque, max_speed } => tp::Motor::Spin {
            speed: target,
            gain: SERVO_GAIN,
            window: SPIN_HOLD_WINDOW,
            max_speed,
            max_torque: max_torque * scale,
        },
    }
}

impl World {
    pub fn new(
        r: &RobotData,
        c: &CourseData,
        offset: V2,
        friction: Option<&[f32]>,
        torque_scale: &[f32],
        target: &[f32],
    ) -> World {
        let mut w = Box::new(match &c.terrain.movers {
            Some(m) => tp::World::with_movers(&r.proto.model, &c.terrain.terrain, m, tv(offset)),
            None => tp::World::new(&r.proto.model, &c.terrain.terrain, tv(offset)),
        });
        if let Some(f) = friction {
            for (i, &f) in f.iter().enumerate() {
                w.set_body_friction(i, f);
            }
        }
        for (k, j) in r.joint_infos.iter().enumerate() {
            w.set_motor(k, motor(j, target[k], torque_scale[k]));
        }
        World {
            w,
            angle: vec![0.0; r.joint_infos.len()],
            touching: vec![false; r.parts.len()],
            drive: vec![0.0; r.joint_infos.len()],
        }
    }

    /// One tick ending at simulated time `t_end` (scheduled moving parts
    /// end the tick exactly where their schedule puts them at `t_end`).
    pub fn step(&mut self, r: &RobotData, target: &[f32], torque_scale: &[f32], t_end: f32) -> Tick {
        for (k, j) in r.joint_infos.iter().enumerate() {
            if !matches!(j.motor, MotorKind::Passive) {
                self.w.set_motor(k, motor(j, target[k], torque_scale[k]));
            }
        }
        self.w.step_to(1.0 / TICK_HZ, t_end);
        let mut fell = false;
        for (i, p) in r.parts.iter().enumerate() {
            let t = self.w.touching(i);
            self.touching[i] = t;
            fell |= t && p.fragile;
        }
        for (k, j) in r.joint_infos.iter().enumerate() {
            self.angle[k] = self.w.joint_angle(k);
            self.drive[k] = match j.motor {
                MotorKind::Passive => 0.0,
                MotorKind::Servo { max_speed, .. } | MotorKind::Spin { max_speed, .. } => {
                    self.w.motor_speed_command(k).abs() / max_speed
                }
            };
        }
        Tick {
            steps: 1,
            fell,
            nonfinite: false,
        }
    }

    #[inline]
    pub fn is_finite(&self) -> bool {
        self.w.is_finite()
    }

    #[inline]
    pub fn sin_cos(&self, i: usize) -> (f32, f32) {
        let q = self.w.body_rotation(i);
        (q.s, q.c)
    }

    #[inline]
    pub fn angvel(&self, i: usize) -> f32 {
        self.w.angular_velocity(i)
    }

    #[inline]
    pub fn linvel(&self, i: usize) -> V2 {
        mv(self.w.linear_velocity(i))
    }

    #[inline]
    pub fn transform_point(&self, i: usize, p: V2) -> V2 {
        mv(self.w.body_point(i, tv(p)))
    }

    #[inline]
    pub fn rotate_vector(&self, i: usize, v: V2) -> V2 {
        mv(self.w.body_rotation(i).rotate(tv(v)))
    }

    #[inline]
    pub fn transform(&self, i: usize) -> (f32, f32, f32) {
        let (o, a) = self.w.body_transform(i);
        (o.x, o.y, a)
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

    /// Writes `x, y, angle` per moving part (canonical course order).
    #[inline]
    pub fn write_mover_transforms(&self, out: &mut [f32]) {
        self.w.write_mover_transforms(out);
    }

    /// Ray cast against the moving parts (solid: 0 when the origin is
    /// inside).
    #[inline]
    pub fn cast_ray_movers(&self, origin: V2, dir: V2, range: f32) -> Option<f32> {
        self.w.ray_cast_movers(tv(origin), tv(dir), range)
    }

    /// Velocity of the moving part that part `i` stands on (zero on
    /// terrain).
    #[inline]
    pub fn ground_velocity(&self, i: usize) -> V2 {
        mv(self.w.ground_velocity(i))
    }
}
