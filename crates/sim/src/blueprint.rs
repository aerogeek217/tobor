//! Per-robot and per-course prototypes, built once and shared (read-only)
//! by every episode that uses them. Validation and everything semantic is
//! shared; the physics prototype comes from the active backend.

use crate::{SimError, backend};
use std::sync::Arc;
use tobor_model::{
    Aabb, BrainSpec, CourseSpec, IoLayout, MotorSpec, PartShape, RobotSpec, SensorSpec, has_errors, io_layout,
    validate_course, validate_robot,
};

pub(crate) type V2 = tobor_model::Vec2;

/// Part geometry in design space (= body-local space, since each body's
/// origin is the design-space origin and its rest rotation is 0).
#[derive(Clone, Copy, Debug)]
pub(crate) enum PartGeom {
    Capsule { a: V2, b: V2, r: f32 },
    Circle { c: V2, r: f32 },
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct PartInfo {
    pub geom: PartGeom,
    pub fragile: bool,
    pub friction: f32,
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum MotorKind {
    Passive,
    Servo { max_torque: f32, max_speed: f32 },
    Spin { max_torque: f32, max_speed: f32 },
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct JointInfo {
    /// Part indices (into `RobotSpec::parts`).
    pub a: usize,
    pub b: usize,
    pub anchor: V2,
    /// Limits as specified (used for observations and servo targets).
    pub limits: Option<(f32, f32)>,
    /// Limits the physics enforces: `limits`, unless they span a full turn
    /// or more (Rapier measures angles modulo a full turn, so such joints
    /// are left free; both backends follow the same rule).
    pub physics_limits: Option<(f32, f32)>,
    /// The joint has limits that are not enforced and nothing else ties it
    /// to its rest angle (a spin motor, or no spring): it can turn any
    /// number of times, and how many means nothing.
    pub turns_freely: bool,
    pub motor: MotorKind,
    /// Passive spring stiffness and damping (0 for driven joints).
    pub stiffness: f32,
    pub damping: f32,
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum SensorInfo {
    Range { part: usize, origin: V2, dir: V2, range: f32 },
    Contact { part: usize },
}

pub(crate) struct RobotData {
    pub spec: RobotSpec,
    pub layout: IoLayout,
    pub scale: f32,
    pub bounds: Aabb,
    pub clock_hz: f32,
    pub parts: Vec<PartInfo>,
    pub core: usize,
    pub joint_infos: Vec<JointInfo>,
    pub sensors: Vec<SensorInfo>,
    /// Σ max_torque · max_speed over driven joints (W), for `effort`.
    pub max_power: f32,
    pub n_inputs: usize,
    pub n_outputs: usize,
    /// The backend's physics prototype.
    pub proto: backend::RobotProto,
}

/// A validated robot, with its physics prototype built once. Cheap to share
/// across threads (`Send + Sync`); every [`crate::Episode`] clones its
/// prototype.
#[derive(Clone)]
pub struct RobotBlueprint {
    pub(crate) data: Arc<RobotData>,
}

impl std::fmt::Debug for RobotBlueprint {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RobotBlueprint")
            .field("id", &self.data.spec.id)
            .field("n_parts", &self.data.parts.len())
            .finish()
    }
}

impl RobotBlueprint {
    /// Validates `spec` (rejecting any `Severity::Error` issue) and builds the
    /// physics prototype.
    pub fn new(spec: &RobotSpec, brain: &BrainSpec) -> Result<Self, SimError> {
        Self::with_reference_scale(spec, brain, spec.scale())
    }

    /// Like [`RobotBlueprint::new`], but the episode's reference scale (the
    /// robot-size unit of observation scales, out-of-bounds margins, stall
    /// detection and slip normalisation; see [`RobotBlueprint::scale`]) is
    /// `scale` instead of `spec.scale()`. Body tuning uses the design's
    /// scale for every tuned body, so a longer leg really is longer against
    /// the same obstacles. Everything else (spawn placement, the posture
    /// reference height) still comes from `spec` itself. `scale` must be
    /// finite and positive.
    pub fn with_reference_scale(spec: &RobotSpec, brain: &BrainSpec, scale: f32) -> Result<Self, SimError> {
        if !(scale.is_finite() && scale > 0.0) {
            return Err(SimError::InvalidBrain(format!("reference scale must be a finite number > 0, got {scale}")));
        }
        let issues = validate_robot(spec);
        if has_errors(&issues) {
            return Err(SimError::InvalidRobot(issues));
        }
        if !(brain.clock_hz.is_finite() && brain.clock_hz >= 0.0) {
            return Err(SimError::InvalidBrain(format!(
                "clock_hz must be a finite number ≥ 0, got {}",
                brain.clock_hz
            )));
        }
        let layout = io_layout(spec, brain);

        let parts: Vec<PartInfo> = spec
            .parts
            .iter()
            .map(|p| PartInfo {
                geom: match p.shape {
                    PartShape::Capsule { a, b, radius } => PartGeom::Capsule { a, b, r: radius },
                    PartShape::Circle { center, radius } => PartGeom::Circle { c: center, r: radius },
                },
                fragile: p.fragile,
                friction: p.friction,
            })
            .collect();

        let mut joint_infos = Vec::with_capacity(spec.joints.len());
        let mut max_power = 0.0;
        for j in &spec.joints {
            // Validation guarantees these exist.
            let a = spec.part_index(j.a).expect("validated");
            let b = spec.part_index(j.b).expect("validated");
            let limits = j.limits.map(|l| (l.min, l.max));
            let physics_limits = limits.filter(|&(lo, hi)| hi - lo < std::f32::consts::TAU - 1e-3);
            let (motor, stiffness, damping) = match j.motor {
                MotorSpec::Passive { stiffness, damping } => (MotorKind::Passive, stiffness, damping),
                MotorSpec::Servo { max_torque, max_speed } => {
                    max_power += max_torque * max_speed;
                    (MotorKind::Servo { max_torque, max_speed }, 0.0, 0.0)
                }
                MotorSpec::Spin { max_torque, max_speed } => {
                    max_power += max_torque * max_speed;
                    (MotorKind::Spin { max_torque, max_speed }, 0.0, 0.0)
                }
            };
            joint_infos.push(JointInfo {
                a,
                b,
                anchor: j.anchor,
                limits,
                physics_limits,
                turns_freely: limits.is_some()
                    && physics_limits.is_none()
                    && match motor {
                        MotorKind::Servo { .. } => false,
                        MotorKind::Spin { .. } => true,
                        MotorKind::Passive => stiffness == 0.0,
                    },
                motor,
                stiffness,
                damping,
            });
        }

        let sensors = spec
            .sensors
            .iter()
            .map(|s| match *s {
                SensorSpec::Rangefinder {
                    part,
                    origin,
                    angle,
                    range,
                    ..
                } => SensorInfo::Range {
                    part: spec.part_index(part).expect("validated"),
                    origin,
                    dir: V2::new(angle.cos(), angle.sin()),
                    range,
                },
                SensorSpec::Contact { part, .. } => SensorInfo::Contact {
                    part: spec.part_index(part).expect("validated"),
                },
            })
            .collect();

        let core = spec.part_index(spec.core).expect("validated");
        let proto = backend::RobotProto::new(spec, &parts, &joint_infos);
        let n_inputs = layout.n_inputs();
        let n_outputs = layout.n_outputs();
        Ok(Self {
            data: Arc::new(RobotData {
                spec: spec.clone(),
                layout,
                scale,
                bounds: spec.bounds(),
                clock_hz: brain.clock_hz,
                parts,
                core,
                joint_infos,
                sensors,
                max_power,
                n_inputs,
                n_outputs,
                proto,
            }),
        })
    }

    pub fn spec(&self) -> &RobotSpec {
        &self.data.spec
    }

    /// `tobor_model::io_layout(spec, brain)`.
    pub fn layout(&self) -> &IoLayout {
        &self.data.layout
    }

    pub fn n_parts(&self) -> usize {
        self.data.parts.len()
    }

    /// The reference scale: `RobotSpec::scale` of the spec, unless built with
    /// [`RobotBlueprint::with_reference_scale`].
    pub fn scale(&self) -> f32 {
        self.data.scale
    }

    pub fn n_inputs(&self) -> usize {
        self.data.n_inputs
    }

    pub fn n_outputs(&self) -> usize {
        self.data.n_outputs
    }
}

pub(crate) struct CourseData {
    pub spec: CourseSpec,
    pub mirrored: bool,
    /// The backend's terrain (shared geometry behind an `Arc` inside).
    pub terrain: backend::CourseProto,
    /// Canonical-frame bounds of terrain, start, goal and everywhere the
    /// moving parts can reach (`CourseSpec::bounds_with_movers`).
    pub bounds: Aabb,
    /// Number of moving parts (`CourseSpec::movers.len()`).
    pub n_movers: usize,
    pub start: V2,
    pub goal: V2,
    pub goal_radius: f32,
}

/// A validated course with its terrain collision shape built once. Shared by
/// every episode on this course (`Send + Sync`).
///
/// Internally canonical: if the authored course runs leftward
/// (`CourseSpec::is_leftward`) the simulation uses `CourseSpec::mirrored`, so
/// robots always travel toward +x.
#[derive(Clone)]
pub struct CourseBlueprint {
    pub(crate) data: Arc<CourseData>,
}

impl std::fmt::Debug for CourseBlueprint {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CourseBlueprint")
            .field("id", &self.data.spec.id)
            .field("mirrored", &self.data.mirrored)
            .finish()
    }
}

impl CourseBlueprint {
    pub fn new(spec: &CourseSpec) -> Result<Self, SimError> {
        let issues = validate_course(spec);
        if has_errors(&issues) {
            return Err(SimError::InvalidCourse(issues));
        }
        #[cfg(feature = "backend-rapier")]
        if !spec.movers.is_empty() {
            return Err(SimError::InvalidCourse(vec![tobor_model::Issue {
                severity: tobor_model::Severity::Error,
                target: tobor_model::IssueTarget::Course,
                message: "The Rapier backend does not simulate moving parts; use the default physics backend.".into(),
            }]));
        }
        let mirrored = spec.is_leftward();
        let canon = if mirrored { spec.mirrored() } else { spec.clone() };

        // Every segment of non-zero length becomes a thick capsule (see the
        // crate docs); a course needs at least one.
        let any_segment = canon
            .terrain
            .iter()
            .any(|pl| pl.points.windows(2).any(|w| w[0].distance(w[1]) >= 1e-5));
        if !any_segment {
            return Err(SimError::InvalidCourse(vec![tobor_model::Issue {
                severity: tobor_model::Severity::Error,
                target: tobor_model::IssueTarget::Course,
                message: "The terrain has no segment of non-zero length.".into(),
            }]));
        }
        let terrain = backend::CourseProto::new(&canon);

        Ok(Self {
            data: Arc::new(CourseData {
                bounds: canon.bounds_with_movers(),
                n_movers: canon.movers.len(),
                start: canon.start,
                goal: canon.goal,
                goal_radius: canon.goal_radius,
                spec: spec.clone(),
                mirrored,
                terrain,
            }),
        })
    }

    /// The course as authored (not mirrored).
    pub fn spec(&self) -> &CourseSpec {
        &self.data.spec
    }

    /// True if the simulation runs on the mirrored course.
    pub fn mirrored(&self) -> bool {
        self.data.mirrored
    }

    /// Number of moving parts (`CourseSpec::movers.len()`): every
    /// episode reports a transform for each (see
    /// [`crate::Episode::write_mover_transforms`]).
    pub fn n_movers(&self) -> usize {
        self.data.n_movers
    }

    /// Start point in the canonical frame.
    pub fn canonical_start(&self) -> tobor_model::Vec2 {
        self.data.start
    }

    /// Goal point in the canonical frame.
    pub fn canonical_goal(&self) -> tobor_model::Vec2 {
        self.data.goal
    }
}
