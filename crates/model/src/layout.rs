//! The brain's input and output layout: which number means what, in what order.
//!
//! This is the single definition used by the simulator (to fill observations
//! and apply actions), the trainer (to size the network) and the UI (to label
//! the brain view).
//!
//! # Inputs, in order
//!
//! Everything is expressed in the simulator's canonical frame (robot travelling
//! toward +x; see `CourseSpec::is_leftward`). No input is an absolute position.
//! Every value is clamped to ±[`OBS_CLAMP`].
//!
//! | group | name | value |
//! |---|---|---|
//! | core | `tilt_sin`, `tilt_cos` | sin / cos of the core part's rotation from its rest pose |
//! | core | `spin` | core angular velocity ÷ [`ANGULAR_SPEED_REF`] |
//! | core | `vel_x`, `vel_y` | core linear velocity ÷ [`speed_ref`]`(robot.scale())` |
//! | goal | `goal_dx`, `goal_dy` | unit vector from the core to the goal |
//! | goal | `goal_dist` | `min(1, distance ÷ (GOAL_DIST_SCALES × robot.scale()))` |
//! | clock | `clock_sin`, `clock_cos` | sin / cos of `2π · clock_hz · t`; omitted when `clock_hz == 0` |
//! | joint | `angle`, `speed` | per joint **with limits**: `AngleLimits::normalize(angle)` (min → −1, rest pose → 0, max → +1; for a spin or springless joint whose limits span a full turn or more, which turns freely, the angle less whole turns); angular velocity ÷ [`ANGULAR_SPEED_REF`] |
//! | joint | `sin`, `cos`, `speed` | per joint **without limits**: sin / cos of the joint angle; angular velocity ÷ [`ANGULAR_SPEED_REF`] |
//! | rangefinder | `proximity` | `1 − hit_distance ÷ range`, or 0 when nothing is in range |
//! | contact | `touch` | 1 while the part touches terrain, else 0 |
//!
//! Joint inputs follow `RobotSpec::joints` order (passive joints included);
//! sensor inputs follow `RobotSpec::sensors` order.
//!
//! # Outputs, in order
//!
//! One per driven joint (`servo` or `spin`), in `RobotSpec::joints` order, each
//! in [−1, 1]. See `MotorSpec` for how each is applied.

use crate::robot::{MotorSpec, RobotSpec, SensorSpec};
use crate::train::BrainSpec;
use serde::{Deserialize, Serialize};
use ts_rs::TS;

/// Angular velocities are divided by this (rad/s) before being observed.
pub const ANGULAR_SPEED_REF: f32 = 10.0;
/// The goal-distance input saturates at this many robot scales.
pub const GOAL_DIST_SCALES: f32 = 20.0;
/// Every observation is clamped to ±this.
pub const OBS_CLAMP: f32 = 3.0;
/// Magnitude of gravity, m/s².
pub const GRAVITY: f32 = 9.81;

/// Reference linear speed for a robot of the given scale, m/s. Froude-style:
/// proportional to √(g·L), so robots of different sizes moving in a
/// dynamically similar way observe similar values.
pub fn speed_ref(scale: f32) -> f32 {
    2.0 * (GRAVITY * scale).sqrt()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, TS)]
#[serde(rename_all = "snake_case")]
#[ts(export)]
pub enum IoGroup {
    Core,
    Goal,
    Clock,
    Joint,
    Rangefinder,
    Contact,
    Motor,
}

/// One brain input or output.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, TS)]
#[ts(export)]
pub struct IoLabel {
    pub group: IoGroup,
    pub name: String,
    /// The `JointId` (groups `joint`, `motor`) or `SensorId` (groups
    /// `rangefinder`, `contact`) this refers to; `None` otherwise.
    pub target: Option<u32>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, TS)]
#[ts(export)]
pub struct IoLayout {
    pub inputs: Vec<IoLabel>,
    pub outputs: Vec<IoLabel>,
}

impl IoLayout {
    pub fn n_inputs(&self) -> usize {
        self.inputs.len()
    }

    pub fn n_outputs(&self) -> usize {
        self.outputs.len()
    }
}

fn label(group: IoGroup, name: &str, target: Option<u32>) -> IoLabel {
    IoLabel {
        group,
        name: name.to_string(),
        target,
    }
}

/// The input/output layout for `robot` driven by a brain with `brain`'s
/// settings. See the module documentation for the meaning of every entry.
pub fn io_layout(robot: &RobotSpec, brain: &BrainSpec) -> IoLayout {
    let mut inputs = Vec::new();

    for name in ["tilt_sin", "tilt_cos", "spin", "vel_x", "vel_y"] {
        inputs.push(label(IoGroup::Core, name, None));
    }
    for name in ["goal_dx", "goal_dy", "goal_dist"] {
        inputs.push(label(IoGroup::Goal, name, None));
    }
    if brain.clock_hz > 0.0 {
        inputs.push(label(IoGroup::Clock, "clock_sin", None));
        inputs.push(label(IoGroup::Clock, "clock_cos", None));
    }
    for j in &robot.joints {
        let names: &[&str] = if j.limits.is_some() {
            &["angle", "speed"]
        } else {
            &["sin", "cos", "speed"]
        };
        for name in names {
            inputs.push(label(IoGroup::Joint, name, Some(j.id)));
        }
    }
    for s in &robot.sensors {
        match s {
            SensorSpec::Rangefinder { id, .. } => {
                inputs.push(label(IoGroup::Rangefinder, "proximity", Some(*id)));
            }
            SensorSpec::Contact { id, .. } => {
                inputs.push(label(IoGroup::Contact, "touch", Some(*id)));
            }
        }
    }

    let mut outputs = Vec::new();
    for j in &robot.joints {
        match j.motor {
            MotorSpec::Passive { .. } => {}
            MotorSpec::Servo { .. } => {
                outputs.push(label(IoGroup::Motor, "target_angle", Some(j.id)));
            }
            MotorSpec::Spin { .. } => {
                outputs.push(label(IoGroup::Motor, "target_speed", Some(j.id)));
            }
        }
    }

    IoLayout { inputs, outputs }
}
