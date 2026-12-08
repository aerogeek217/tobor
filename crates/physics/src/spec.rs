//! Bridges from Tobor's shared model types (`tobor_model`) to the engine:
//! robot and course conversion, spawn placement and the motor commands the
//! simulator derives from brain actions. Constants mirror `tobor_sim`'s so
//! that the port onto this engine keeps the same semantics.

use crate::{
    BodyDef, JointDef, ModelError, Motor, MoverDef, MoverMotion, MoverSet, MoverShape, RobotModel, Settings, Shape,
    Terrain, TerrainError, Vec2,
};
use tobor_model::{CourseSpec, JointSpec, Motion, MotorSpec, MovingPart, PartShape, RobotSpec};

/// Servo position gain, 1/s (= `tobor_sim::SERVO_GAIN`).
pub const SERVO_GAIN: f32 = 20.0;
/// Spin motor hold window, rad (= `tobor_sim::SPIN_HOLD_WINDOW`).
pub const SPIN_HOLD_WINDOW: f32 = 0.2;
/// Terrain half-thickness, metres (= `tobor_sim::TERRAIN_RADIUS`).
pub const TERRAIN_RADIUS: f32 = 0.02;
/// Spawn gap above `start.y`, metres (= `tobor_sim::SPAWN_CLEARANCE`).
pub const SPAWN_CLEARANCE: f32 = TERRAIN_RADIUS + 0.01;

#[inline]
pub fn vec2(p: tobor_model::Vec2) -> Vec2 {
    Vec2::new(p.x, p.y)
}

/// Body `i` = `spec.parts[i]`, joint `j` = `spec.joints[j]`. Passive joints
/// get their spring/damper; driven joints get their motor per step through
/// [`World::set_motor`](crate::World::set_motor) (see [`motor_for_action`]).
/// Does not run `tobor_model::validate_robot`; the caller should.
pub fn robot_model(spec: &RobotSpec, settings: Settings) -> Result<RobotModel, ModelError> {
    let bodies: Vec<BodyDef> = spec
        .parts
        .iter()
        .map(|p| BodyDef {
            shape: match p.shape {
                PartShape::Capsule { a, b, radius } => Shape::Capsule {
                    a: vec2(a),
                    b: vec2(b),
                    radius,
                },
                PartShape::Circle { center, radius } => Shape::Circle {
                    center: vec2(center),
                    radius,
                },
            },
            density: p.density,
            friction: p.friction,
            fixed: false,
        })
        .collect();
    let mut joints = Vec::with_capacity(spec.joints.len());
    for (k, j) in spec.joints.iter().enumerate() {
        let (Some(a), Some(b)) = (spec.part_index(j.a), spec.part_index(j.b)) else {
            return Err(ModelError::BadJoint(k));
        };
        let (stiffness, damping) = match j.motor {
            MotorSpec::Passive { stiffness, damping } => (stiffness, damping),
            _ => (0.0, 0.0),
        };
        joints.push(JointDef {
            a,
            b,
            anchor: vec2(j.anchor),
            limits: j.limits.map(|l| (l.min, l.max)),
            stiffness,
            damping,
        });
    }
    RobotModel::new(&bodies, &joints, settings)
}

/// The course's terrain as authored (mirror the spec first for leftward
/// courses, as the simulator does).
pub fn terrain(course: &CourseSpec, radius: f32) -> Result<Terrain, TerrainError> {
    let pls: Vec<Vec<Vec2>> = course
        .terrain
        .iter()
        .map(|pl| pl.points.iter().map(|&p| vec2(p)).collect())
        .collect();
    Terrain::new(&pls, radius)
}

/// The course's moving parts as authored (mirror the spec first for
/// leftward courses, as the simulator does), in `CourseSpec::movers` order.
pub fn movers(course: &CourseSpec) -> Result<MoverSet, ModelError> {
    let defs: Vec<MoverDef> = course.movers.iter().map(mover_def).collect();
    MoverSet::new(&defs)
}

/// One moving part.
pub fn mover_def(m: &MovingPart) -> MoverDef {
    MoverDef {
        shape: match m.shape {
            tobor_model::MoverShape::Capsule { a, b, radius } => MoverShape::Capsule {
                a: vec2(a),
                b: vec2(b),
                radius,
            },
            tobor_model::MoverShape::Circle { center, radius } => MoverShape::Circle {
                center: vec2(center),
                radius,
            },
            tobor_model::MoverShape::Box {
                center,
                half,
                angle,
                radius,
            } => MoverShape::Box {
                center: vec2(center),
                half: vec2(half),
                angle,
                radius,
            },
        },
        friction: m.friction,
        motion: match m.motion {
            Motion::Slide { travel, period } => MoverMotion::Slide {
                travel: vec2(travel),
                period,
            },
            Motion::Turn { pivot, speed } => MoverMotion::Turn {
                pivot: vec2(pivot),
                speed,
            },
            Motion::Hinge {
                pivot,
                density,
                limits,
                damping,
            } => MoverMotion::Hinge {
                pivot: vec2(pivot),
                density,
                limits: limits.map(|l| (l.min, l.max)),
                damping,
            },
            Motion::Loose { density } => MoverMotion::Loose { density },
        },
    }
}

/// Body-origin offset that places the robot's rest-pose bounding box
/// centred on `start.x` with its bottom `clearance` above `start.y` (the
/// simulator's spawn rule).
pub fn spawn_offset(spec: &RobotSpec, start: Vec2, clearance: f32) -> Vec2 {
    let bb = spec.bounds();
    Vec2::new(start.x - 0.5 * (bb.min.x + bb.max.x), start.y + clearance - bb.min.y)
}

/// The motor command for a driven joint given a brain action in [−1, 1]
/// (non-finite → 0) and a torque multiplier: servos map the action onto
/// the limits with `AngleLimits::target` (0 = rest pose) and track it with
/// [`SERVO_GAIN`]; spin motors track `action × max_speed` with a
/// [`SPIN_HOLD_WINDOW`] hold. Passive joints → [`Motor::Off`].
pub fn motor_for_action(joint: &JointSpec, action: f32, torque_scale: f32) -> Motor {
    let a = if action.is_finite() { action.clamp(-1.0, 1.0) } else { 0.0 };
    match joint.motor {
        MotorSpec::Passive { .. } => Motor::Off,
        MotorSpec::Servo { max_torque, max_speed } => {
            let lim = joint.limits.unwrap_or(tobor_model::AngleLimits { min: -1.0, max: 1.0 });
            Motor::Servo {
                target: lim.target(a),
                gain: SERVO_GAIN,
                max_speed,
                max_torque: max_torque * torque_scale,
            }
        }
        MotorSpec::Spin { max_torque, max_speed } => Motor::Spin {
            speed: a * max_speed,
            gain: SERVO_GAIN,
            window: SPIN_HOLD_WINDOW,
            max_speed,
            max_torque: max_torque * torque_scale,
        },
    }
}
