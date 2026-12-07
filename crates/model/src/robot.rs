use crate::geom::{Aabb, Vec2};
use serde::{Deserialize, Serialize};
use ts_rs::TS;

pub type PartId = u32;
pub type JointId = u32;
pub type SensorId = u32;

/// A user-designed robot, described in its rest pose in its own design space.
///
/// The design space origin is arbitrary; the simulator places the robot on a
/// course by its bounding box (see `CourseSpec::start`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, TS)]
#[ts(export)]
pub struct RobotSpec {
    pub id: String,
    pub name: String,
    pub parts: Vec<PartSpec>,
    pub joints: Vec<JointSpec>,
    pub sensors: Vec<SensorSpec>,
    /// The reference part: progress, tilt, velocity and the camera follow it.
    pub core: PartId,
}

/// A rigid body. Parts collide with terrain only, never with each other.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, TS)]
#[ts(export)]
pub struct PartSpec {
    pub id: PartId,
    pub shape: PartShape,
    /// Areal density, kg/m². Mass = density × shape area.
    pub density: f32,
    /// Coulomb friction coefficient against terrain.
    pub friction: f32,
    /// If true, this part touching terrain ends the episode as a fall.
    pub fragile: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, TS)]
#[serde(tag = "type", rename_all = "snake_case")]
#[ts(export)]
pub enum PartShape {
    /// A bone: the segment `a`→`b` thickened by `radius` (rounded ends).
    Capsule { a: Vec2, b: Vec2, radius: f32 },
    /// A wheel or ball.
    Circle { center: Vec2, radius: f32 },
}

impl PartShape {
    pub fn bounds(&self) -> Aabb {
        let mut bb = Aabb::EMPTY;
        match *self {
            PartShape::Capsule { a, b, radius } => {
                for p in [a, b] {
                    bb.include(Vec2::new(p.x - radius, p.y - radius));
                    bb.include(Vec2::new(p.x + radius, p.y + radius));
                }
            }
            PartShape::Circle { center, radius } => {
                bb.include(Vec2::new(center.x - radius, center.y - radius));
                bb.include(Vec2::new(center.x + radius, center.y + radius));
            }
        }
        bb
    }

    /// Geometric centre in design space (also the centre of mass, since
    /// density is uniform).
    pub fn center(&self) -> Vec2 {
        match *self {
            PartShape::Capsule { a, b, .. } => (a + b) * 0.5,
            PartShape::Circle { center, .. } => center,
        }
    }

    pub fn radius(&self) -> f32 {
        match *self {
            PartShape::Capsule { radius, .. } | PartShape::Circle { radius, .. } => radius,
        }
    }

    /// This shape reflected across the vertical axis x = 0.
    pub fn mirrored_x(&self) -> PartShape {
        match *self {
            PartShape::Capsule { a, b, radius } => PartShape::Capsule {
                a: a.mirrored_x(),
                b: b.mirrored_x(),
                radius,
            },
            PartShape::Circle { center, radius } => PartShape::Circle {
                center: center.mirrored_x(),
                radius,
            },
        }
    }

    pub fn area(&self) -> f32 {
        match *self {
            PartShape::Capsule { a, b, radius } => {
                a.distance(b) * 2.0 * radius + std::f32::consts::PI * radius * radius
            }
            PartShape::Circle { radius, .. } => std::f32::consts::PI * radius * radius,
        }
    }
}

/// A revolute hinge between two parts.
///
/// The joint angle is the rotation of part `b` relative to part `a`, measured
/// from the rest pose: 0 is "as designed", counter-clockwise is positive.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, TS)]
#[ts(export)]
pub struct JointSpec {
    pub id: JointId,
    pub a: PartId,
    pub b: PartId,
    /// Hinge position in design space.
    pub anchor: Vec2,
    /// `None` means the joint rotates freely (required for wheels).
    pub limits: Option<AngleLimits>,
    pub motor: MotorSpec,
}

/// Joint angle limits in radians, relative to the rest pose: `min ≤ 0 ≤ max`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, TS)]
#[ts(export)]
pub struct AngleLimits {
    pub min: f32,
    pub max: f32,
}

impl AngleLimits {
    /// Servo target angle for a brain output in [−1, 1]. Piecewise linear so
    /// that **0 is the rest pose**: −1 → `min`, 0 → 0, +1 → `max`. A brain
    /// that outputs zeros therefore holds the robot as it was designed.
    pub fn target(&self, action: f32) -> f32 {
        let a = if action.is_finite() {
            action.clamp(-1.0, 1.0)
        } else {
            0.0
        };
        if a >= 0.0 { a * self.max } else { -a * self.min }
    }

    /// Inverse of [`AngleLimits::target`]: the joint angle as observed by the
    /// brain. `min` → −1, rest pose → 0, `max` → +1; not clamped (a joint
    /// pushed slightly past a limit reads slightly beyond ±1).
    pub fn normalize(&self, angle: f32) -> f32 {
        if angle >= 0.0 {
            if self.max > 0.0 { angle / self.max } else { 0.0 }
        } else if self.min < 0.0 {
            -angle / self.min
        } else {
            0.0
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, TS)]
#[serde(tag = "type", rename_all = "snake_case")]
#[ts(export)]
pub enum MotorSpec {
    /// Unpowered. A spring pulls toward the rest angle with `stiffness`
    /// (N·m/rad); `damping` (N·m·s/rad) resists motion. Both may be 0.
    Passive { stiffness: f32, damping: f32 },
    /// Position-controlled. Requires `limits`. A brain output in [−1, 1] sets
    /// the target angle through [`AngleLimits::target`]: −1 → `min`, 0 → the
    /// rest pose, +1 → `max`. The joint moves toward it at up to `max_speed`
    /// rad/s with up to `max_torque` N·m.
    Servo { max_torque: f32, max_speed: f32 },
    /// Velocity-controlled (wheels). A brain output in [−1, 1] is the target
    /// angular velocity as a fraction of `max_speed` rad/s, driven with up to
    /// `max_torque` N·m, with the same response lag as a servo.
    Spin { max_torque: f32, max_speed: f32 },
}

impl MotorSpec {
    /// True if the brain drives this joint (it gets one brain output).
    pub fn is_driven(&self) -> bool {
        !matches!(self, MotorSpec::Passive { .. })
    }
}

/// A user-placed sensor. Each contributes exactly one brain input.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, TS)]
#[serde(tag = "type", rename_all = "snake_case")]
#[ts(export)]
pub enum SensorSpec {
    /// Casts a ray against terrain from `origin` (design space, moves rigidly
    /// with `part`) in direction `angle` (design space, rest pose) up to
    /// `range` metres. Reads proximity: `1 − hit_distance / range`, or 0 when
    /// nothing is in range.
    Rangefinder {
        id: SensorId,
        part: PartId,
        origin: Vec2,
        angle: f32,
        range: f32,
    },
    /// Reads 1 while `part` touches terrain, else 0.
    Contact { id: SensorId, part: PartId },
}

impl SensorSpec {
    pub fn id(&self) -> SensorId {
        match *self {
            SensorSpec::Rangefinder { id, .. } | SensorSpec::Contact { id, .. } => id,
        }
    }

    pub fn part(&self) -> PartId {
        match *self {
            SensorSpec::Rangefinder { part, .. } | SensorSpec::Contact { part, .. } => part,
        }
    }
}

impl RobotSpec {
    pub fn part(&self, id: PartId) -> Option<&PartSpec> {
        self.parts.iter().find(|p| p.id == id)
    }

    pub fn part_index(&self, id: PartId) -> Option<usize> {
        self.parts.iter().position(|p| p.id == id)
    }

    pub fn joint(&self, id: JointId) -> Option<&JointSpec> {
        self.joints.iter().find(|j| j.id == id)
    }

    /// Bounding box of the rest pose in design space.
    pub fn bounds(&self) -> Aabb {
        let mut bb = Aabb::EMPTY;
        for p in &self.parts {
            bb.union(&p.shape.bounds());
        }
        bb
    }

    /// Characteristic size in metres: the height of the rest pose, clamped to
    /// [0.1, 10]. Terrain obstacles and several observation scales are
    /// expressed relative to this, so "difficulty" means the same thing for a
    /// small rover and a tall walker.
    pub fn scale(&self) -> f32 {
        let bb = self.bounds();
        if bb.is_empty() {
            return 1.0;
        }
        bb.height().clamp(0.1, 10.0)
    }

    /// Total mass in kg.
    pub fn mass(&self) -> f32 {
        self.parts.iter().map(|p| p.density * p.shape.area()).sum()
    }

    /// Number of joints the brain drives (= number of brain outputs).
    pub fn driven_joint_count(&self) -> usize {
        self.joints.iter().filter(|j| j.motor.is_driven()).count()
    }
}
