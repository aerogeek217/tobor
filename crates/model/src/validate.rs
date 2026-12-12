//! Validation shared by the server (which rejects invalid specs) and, through
//! the API's error responses, the editor.

use crate::course::{CourseSpec, Motion, MoverShape};
use crate::limits::*;
use crate::robot::{MotorSpec, PartShape, RobotSpec, SensorSpec};
use crate::search::{BodySearchConfig, MAX_SEARCH_GRACE, MAX_SEARCH_VARIANTS, MAX_STAGE_GENERATIONS};
use crate::train::{Learner, MAX_ATTEMPTS, MAX_BODY_BUDGET, MAX_BODY_RANGE, MAX_EVAL_TRIES, MIN_ATTEMPTS, TrainConfig};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use ts_rs::TS;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, TS)]
#[serde(rename_all = "snake_case")]
#[ts(export)]
pub enum Severity {
    /// The spec cannot be simulated.
    Error,
    /// The spec works but probably not as intended.
    Warning,
}

/// What an issue is about, so the editor can highlight it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, TS)]
#[serde(tag = "type", rename_all = "snake_case")]
#[ts(export)]
pub enum IssueTarget {
    Robot,
    Part { id: u32 },
    Joint { id: u32 },
    Sensor { id: u32 },
    Course,
    /// A moving part of a course (`MovingPart::id`).
    Mover { id: u32 },
    Config,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, TS)]
#[ts(export)]
pub struct Issue {
    pub severity: Severity,
    pub target: IssueTarget,
    pub message: String,
}

pub fn has_errors(issues: &[Issue]) -> bool {
    issues.iter().any(|i| i.severity == Severity::Error)
}

struct Report(Vec<Issue>);

impl Report {
    fn error(&mut self, target: IssueTarget, message: impl Into<String>) {
        self.0.push(Issue {
            severity: Severity::Error,
            target,
            message: message.into(),
        });
    }

    fn warn(&mut self, target: IssueTarget, message: impl Into<String>) {
        self.0.push(Issue {
            severity: Severity::Warning,
            target,
            message: message.into(),
        });
    }
}

fn in_range(v: f32, lo: f32, hi: f32) -> bool {
    v.is_finite() && v >= lo && v <= hi
}

/// A position in robot design space: a part's, a hinge's or a rangefinder's.
fn in_robot_extent(p: crate::geom::Vec2) -> bool {
    p.is_finite() && p.x.abs() <= MAX_ROBOT_EXTENT && p.y.abs() <= MAX_ROBOT_EXTENT
}

pub fn validate_robot(robot: &RobotSpec) -> Vec<Issue> {
    let mut r = Report(Vec::new());
    let whole = IssueTarget::Robot;

    if robot.parts.is_empty() {
        r.error(whole, "The robot has no parts.");
        return r.0;
    }
    if robot.parts.len() > MAX_PARTS {
        r.error(whole, format!("Too many parts (max {MAX_PARTS})."));
    }
    if robot.joints.len() > MAX_JOINTS {
        r.error(whole, format!("Too many joints (max {MAX_JOINTS})."));
    }
    if robot.sensors.len() > MAX_SENSORS {
        r.error(whole, format!("Too many sensors (max {MAX_SENSORS})."));
    }

    // Parts.
    let mut part_ids = HashSet::new();
    for p in &robot.parts {
        let t = IssueTarget::Part { id: p.id };
        if !part_ids.insert(p.id) {
            r.error(t, format!("Duplicate part id {}.", p.id));
        }
        let (points, radius): (Vec<_>, f32) = match p.shape {
            PartShape::Capsule { a, b, radius } => (vec![a, b], radius),
            PartShape::Circle { center, radius } => (vec![center], radius),
        };
        if points.iter().any(|&q| !in_robot_extent(q)) {
            r.error(t, "Part position is out of range.");
        }
        if !in_range(radius, MIN_RADIUS, MAX_RADIUS) {
            r.error(
                t,
                format!("Radius must be between {MIN_RADIUS} and {MAX_RADIUS} m."),
            );
        }
        if !in_range(p.density, MIN_DENSITY, MAX_DENSITY) {
            r.error(
                t,
                format!("Density must be between {MIN_DENSITY} and {MAX_DENSITY} kg/m²."),
            );
        }
        if !in_range(p.friction, 0.0, MAX_FRICTION) {
            r.error(t, format!("Friction must be between 0 and {MAX_FRICTION}."));
        }
    }
    if !part_ids.contains(&robot.core) {
        r.error(whole, "The core part does not exist.");
    }

    // Joints.
    let mut joint_ids = HashSet::new();
    for j in &robot.joints {
        let t = IssueTarget::Joint { id: j.id };
        if !joint_ids.insert(j.id) {
            r.error(t, format!("Duplicate joint id {}.", j.id));
        }
        if j.a == j.b {
            r.error(t, "A joint must connect two different parts.");
        }
        if !part_ids.contains(&j.a) || !part_ids.contains(&j.b) {
            r.error(t, "The joint refers to a part that does not exist.");
        }
        if !in_robot_extent(j.anchor) {
            r.error(t, "Joint anchor is not a valid position.");
        }
        if let Some(lim) = j.limits {
            let span = lim.max - lim.min;
            let ok = lim.min.is_finite()
                && lim.max.is_finite()
                && lim.min <= 0.0
                && lim.max >= 0.0
                && (0.01..=2.0 * std::f32::consts::TAU).contains(&span);
            if !ok {
                r.error(
                    t,
                    "Angle limits must satisfy min ≤ 0 ≤ max and span a non-zero range.",
                );
            }
        }
        match j.motor {
            MotorSpec::Passive { stiffness, damping } => {
                if !in_range(stiffness, 0.0, MAX_TORQUE) || !in_range(damping, 0.0, MAX_TORQUE) {
                    r.error(t, "Spring stiffness and damping must be 0 or more.");
                }
            }
            MotorSpec::Servo {
                max_torque,
                max_speed,
            }
            | MotorSpec::Spin {
                max_torque,
                max_speed,
            } => {
                if !(max_torque > 0.0 && in_range(max_torque, 0.0, MAX_TORQUE)) {
                    r.error(
                        t,
                        format!("Motor torque must be above 0 and at most {MAX_TORQUE} N·m."),
                    );
                }
                if !(max_speed > 0.0 && in_range(max_speed, 0.0, MAX_MOTOR_SPEED)) {
                    r.error(
                        t,
                        format!("Motor speed must be above 0 and at most {MAX_MOTOR_SPEED} rad/s."),
                    );
                }
                if matches!(j.motor, MotorSpec::Servo { .. }) && j.limits.is_none() {
                    r.error(t, "A servo needs angle limits.");
                }
            }
        }
    }

    // Sensors.
    let mut sensor_ids = HashSet::new();
    for s in &robot.sensors {
        let t = IssueTarget::Sensor { id: s.id() };
        if !sensor_ids.insert(s.id()) {
            r.error(t, format!("Duplicate sensor id {}.", s.id()));
        }
        if !part_ids.contains(&s.part()) {
            r.error(t, "The sensor is attached to a part that does not exist.");
        }
        if let SensorSpec::Rangefinder {
            origin,
            angle,
            range,
            ..
        } = *s
        {
            if !in_robot_extent(origin) || !angle.is_finite() {
                r.error(t, "Rangefinder position or direction is not valid.");
            }
            if !(range > 0.0 && in_range(range, 0.0, MAX_RANGE)) {
                r.error(
                    t,
                    format!("Rangefinder range must be above 0 and at most {MAX_RANGE} m."),
                );
            }
        }
    }

    // Connectivity: every part must be reachable from the core through joints.
    if part_ids.contains(&robot.core) {
        let mut reached: HashSet<u32> = HashSet::from([robot.core]);
        let mut frontier = vec![robot.core];
        while let Some(id) = frontier.pop() {
            for j in &robot.joints {
                let other = if j.a == id {
                    j.b
                } else if j.b == id {
                    j.a
                } else {
                    continue;
                };
                if part_ids.contains(&other) && reached.insert(other) {
                    frontier.push(other);
                }
            }
        }
        for p in &robot.parts {
            if !reached.contains(&p.id) {
                r.error(
                    IssueTarget::Part { id: p.id },
                    "This part is not connected to the core by joints.",
                );
            }
        }
    }

    if robot.driven_joint_count() == 0 {
        r.warn(whole, "No motors: the brain has nothing to control.");
    }
    if !robot
        .sensors
        .iter()
        .any(|s| matches!(s, SensorSpec::Rangefinder { .. }))
    {
        r.warn(
            whole,
            "No rangefinders: the robot cannot see the terrain ahead.",
        );
    }

    r.0
}

pub fn validate_course(course: &CourseSpec) -> Vec<Issue> {
    let mut r = Report(Vec::new());
    let t = IssueTarget::Course;

    if course.terrain.is_empty() {
        r.error(t, "The course has no terrain.");
    }
    if course.terrain.len() > MAX_POLYLINES {
        r.error(t, format!("Too many terrain lines (max {MAX_POLYLINES})."));
    }
    if course.point_count() > MAX_COURSE_POINTS {
        r.error(
            t,
            format!("Too many terrain points (max {MAX_COURSE_POINTS})."),
        );
    }
    let in_extent =
        |p: crate::geom::Vec2| p.is_finite() && p.x.abs() <= MAX_COURSE_EXTENT && p.y.abs() <= MAX_COURSE_EXTENT;
    for pl in &course.terrain {
        if pl.points.len() < 2 {
            r.error(t, "A terrain line needs at least two points.");
        }
        if pl.points.iter().any(|&p| !in_extent(p)) {
            r.error(t, "A terrain point is out of range.");
        }
    }
    if !in_extent(course.start) || !in_extent(course.goal) {
        r.error(t, "The start or goal is out of range.");
    } else if course.start.distance(course.goal) < 0.5 {
        r.error(t, "The start and goal are too close together.");
    } else if course.start.distance(course.goal) - course.goal_radius < 0.5 {
        // The goal is a disc: a robot that starts in it has arrived.
        r.error(t, "The start is inside the goal or within 0.5 m of it.");
    }
    if !in_range(course.goal_radius, 0.05, 10.0) {
        r.error(t, "Goal radius must be between 0.05 and 10 m.");
    }

    // Moving parts.
    if course.movers.len() > MAX_MOVING_PARTS {
        r.error(t, format!("Too many moving parts (max {MAX_MOVING_PARTS})."));
    }
    let mut mover_ids = HashSet::new();
    for m in &course.movers {
        let what = format!("Moving part {}", m.id);
        // From here on `t` is this moving part, so the editor can select it.
        let t = IssueTarget::Mover { id: m.id };
        if !mover_ids.insert(m.id) {
            r.error(t, format!("Duplicate moving part id {}.", m.id));
        }
        let (points, radius): (Vec<_>, f32) = match m.shape {
            MoverShape::Capsule { a, b, radius } => (vec![a, b], radius),
            MoverShape::Circle { center, radius } => (vec![center], radius),
            // The centre first (a slide is checked from it), then the corners.
            MoverShape::Box {
                center, radius, angle, ..
            } => {
                let mut pts = vec![center];
                // A bad angle is reported on its own below.
                if angle.is_finite() {
                    pts.extend(m.shape.corners().unwrap_or_default());
                }
                (pts, radius)
            }
        };
        if points.iter().any(|&q| !in_extent(q)) {
            r.error(t, format!("{what}: its position is out of range."));
        }
        if matches!(m.shape, MoverShape::Box { .. }) {
            // The upper limit of a box's rounding is checked against its size below.
            if !(radius.is_finite() && radius >= MIN_RADIUS) {
                r.error(
                    t,
                    format!("{what}: the corner rounding must be at least {MIN_RADIUS} m."),
                );
            }
        } else if !in_range(radius, MIN_RADIUS, MAX_RADIUS) {
            r.error(
                t,
                format!("{what}: radius must be between {MIN_RADIUS} and {MAX_RADIUS} m."),
            );
        }
        if let MoverShape::Box {
            half, angle, radius, ..
        } = m.shape
        {
            if !in_range(half.x, MIN_RADIUS, MAX_RADIUS) || !in_range(half.y, MIN_RADIUS, MAX_RADIUS) {
                r.error(
                    t,
                    format!(
                        "{what}: a box must be between {} and {} m wide and tall.",
                        2.0 * MIN_RADIUS,
                        2.0 * MAX_RADIUS
                    ),
                );
            } else if radius > half.x.min(half.y) {
                r.error(
                    t,
                    format!("{what}: the corner rounding cannot be more than half the box's smaller side."),
                );
            }
            if !angle.is_finite() {
                r.error(t, format!("{what}: its angle is not a valid number."));
            }
        }
        if !in_range(m.friction, 0.0, MAX_FRICTION) {
            r.error(t, format!("{what}: friction must be between 0 and {MAX_FRICTION}."));
        }
        let density_ok = |d: f32| in_range(d, MIN_DENSITY, MAX_DENSITY);
        // A part on a pivot goes all the way round it (a hinge with limits
        // is held to the same): the circle its farthest point draws has to
        // be in range.
        let sweeps_in_extent = |pivot: crate::geom::Vec2| {
            let reach = points.iter().map(|&q| q.distance(pivot)).fold(0.0, f32::max);
            !(reach.is_finite() && in_extent(pivot))
                || (pivot.x.abs() + reach <= MAX_COURSE_EXTENT && pivot.y.abs() + reach <= MAX_COURSE_EXTENT)
        };
        match m.motion {
            Motion::Slide { travel, period } => {
                if !travel.is_finite() || points.iter().any(|&q| q.is_finite() && !in_extent(q + travel)) {
                    r.error(t, format!("{what}: where it travels to is out of range."));
                }
                if !in_range(period, MIN_SLIDE_PERIOD, MAX_SLIDE_PERIOD) {
                    r.error(
                        t,
                        format!(
                            "{what}: the time there and back must be between {MIN_SLIDE_PERIOD} and {MAX_SLIDE_PERIOD} s."
                        ),
                    );
                } else if travel.is_finite()
                    && std::f32::consts::PI * travel.length() / period > MAX_SLIDE_SPEED
                {
                    r.error(
                        t,
                        format!("{what}: it travels too fast (at most {MAX_SLIDE_SPEED} m/s)."),
                    );
                }
            }
            Motion::Turn { pivot, speed } => {
                if !in_extent(pivot) {
                    r.error(t, format!("{what}: its pivot is out of range."));
                } else if !sweeps_in_extent(pivot) {
                    r.error(t, format!("{what}: where it turns to is out of range."));
                }
                if !in_range(speed, -MAX_TURN_SPEED, MAX_TURN_SPEED) {
                    r.error(
                        t,
                        format!("{what}: it may turn at most {MAX_TURN_SPEED} rad/s either way."),
                    );
                }
            }
            Motion::Hinge {
                pivot,
                density,
                limits,
                damping,
            } => {
                if !in_extent(pivot) {
                    r.error(t, format!("{what}: its pivot is out of range."));
                } else if !sweeps_in_extent(pivot) {
                    r.error(t, format!("{what}: where it swings to is out of range."));
                }
                if !density_ok(density) {
                    r.error(
                        t,
                        format!("{what}: density must be between {MIN_DENSITY} and {MAX_DENSITY} kg/m²."),
                    );
                }
                if let Some(lim) = limits {
                    let span = lim.max - lim.min;
                    let ok = lim.min.is_finite()
                        && lim.max.is_finite()
                        && lim.min <= 0.0
                        && lim.max >= 0.0
                        && (0.01..=2.0 * std::f32::consts::TAU).contains(&span);
                    if !ok {
                        r.error(
                            t,
                            format!("{what}: angle limits must satisfy min ≤ 0 ≤ max and span a non-zero range."),
                        );
                    }
                }
                if !in_range(damping, 0.0, MAX_HINGE_DAMPING) {
                    r.error(t, format!("{what}: damping must be 0 or more."));
                }
            }
            Motion::Loose { density } => {
                if !density_ok(density) {
                    r.error(
                        t,
                        format!("{what}: density must be between {MIN_DENSITY} and {MAX_DENSITY} kg/m²."),
                    );
                }
            }
        }
    }

    r.0
}

pub fn validate_train_config(c: &TrainConfig) -> Vec<Issue> {
    let mut r = Report(Vec::new());
    let t = IssueTarget::Config;

    if c.population < 8 || c.population > MAX_POPULATION || !c.population.is_multiple_of(2) {
        r.error(
            t,
            format!("Population must be an even number from 8 to {MAX_POPULATION}."),
        );
    }
    if c.brain.hidden.len() > MAX_HIDDEN_LAYERS {
        r.error(
            t,
            format!("At most {MAX_HIDDEN_LAYERS} hidden layers are supported."),
        );
    }
    if c.brain.hidden.iter().any(|&h| h == 0 || h > MAX_HIDDEN_UNITS) {
        r.error(
            t,
            format!("Hidden layers must have 1 to {MAX_HIDDEN_UNITS} units."),
        );
    }
    if !in_range(c.brain.clock_hz, 0.0, 20.0) {
        r.error(t, "Clock frequency must be between 0 and 20 Hz.");
    }
    if !(c.sigma > 0.0 && in_range(c.sigma, 0.0, 10.0)) {
        r.error(t, "Sigma must be above 0.");
    }
    if !(c.learning_rate > 0.0 && in_range(c.learning_rate, 0.0, 10.0)) {
        r.error(t, "Learning rate must be above 0.");
    }
    if !in_range(c.weight_decay, 0.0, 1.0) {
        r.error(t, "Weight decay must be between 0 and 1.");
    }
    let practises = c.practice_courses.as_ref().is_some_and(|ids| !ids.is_empty());
    if c.courses_per_gen > 64 {
        r.error(t, "Generated courses per generation must be at most 64.");
    } else if c.courses_per_gen == 0 && !practises {
        r.error(
            t,
            "Nothing to practise on: choose at least one saved course, or use at least one generated course per generation.",
        );
    }
    if let Some(ids) = &c.practice_courses {
        if ids.len() > MAX_PRACTICE_COURSES {
            r.error(
                t,
                format!("At most {MAX_PRACTICE_COURSES} saved courses can be practised on."),
            );
        }
        if ids.iter().any(|id| id.is_empty()) {
            r.error(t, "A practice course has an empty id.");
        }
    }
    if let Some(ids) = &c.test_courses {
        if ids.len() > MAX_TEST_COURSES {
            r.error(
                t,
                format!("At most {MAX_TEST_COURSES} saved courses can be chosen for testing."),
            );
        }
        if ids.iter().any(|id| id.is_empty()) {
            r.error(t, "A test course has an empty id.");
        }
    }
    if !in_range(c.max_episode_secs, 1.0, 600.0) {
        r.error(t, "Episode time limit must be between 1 and 600 seconds.");
    }
    if !in_range(c.min_avg_speed, 0.0, 10.0) {
        r.error(t, "Minimum average speed must be between 0 and 10.");
    }
    if !in_range(c.terrain.course_length_scales, 3.0, 500.0) {
        r.error(t, "Course length must be between 3 and 500 robot scales.");
    }
    if !in_range(c.terrain.start_difficulty, 0.0, 1.0)
        || !in_range(c.terrain.max_difficulty, 0.0, 1.0)
        || c.terrain.start_difficulty > c.terrain.max_difficulty
    {
        r.error(
            t,
            "Difficulty must be within 0..1 and start at or below the maximum.",
        );
    }
    let rz = c.randomization;
    if !in_range(rz.motor_strength, 0.0, 0.9)
        || !in_range(rz.friction, 0.0, 0.9)
        || !in_range(rz.sensor_noise, 0.0, 1.0)
    {
        r.error(t, "Randomisation amounts are out of range.");
    }
    let f = c.fitness;
    if ![
        f.finish_bonus,
        f.speed_bonus,
        f.effort_penalty,
        f.fall_penalty,
        f.posture_penalty,
        f.slip_penalty,
        f.smoothness_penalty,
    ]
        .iter()
        .all(|v| in_range(*v, 0.0, 100.0))
    {
        r.error(t, "Fitness weights must be between 0 and 100.");
    }
    if c.eval_every == 0 || c.checkpoint_every == 0 {
        r.error(t, "Evaluation and checkpoint intervals must be at least 1.");
    }
    if c.eval_tries == 0 || c.eval_tries > MAX_EVAL_TRIES {
        r.error(t, format!("Tries per test course must be between 1 and {MAX_EVAL_TRIES}."));
    }
    if let Some(b) = &c.body {
        if !(b.range > 0.0 && in_range(b.range, 0.0, MAX_BODY_RANGE)) {
            r.error(
                t,
                format!("Body tuning range must be above 0 and at most {MAX_BODY_RANGE}."),
            );
        }
        let g = b.budget;
        if ![g.size, g.mass, g.power]
            .iter()
            .all(|v| in_range(*v, 1.0, MAX_BODY_BUDGET))
        {
            r.error(
                t,
                format!("Body budgets must be between 1 and {MAX_BODY_BUDGET} times the design."),
            );
        }
        if !(b.lengths || b.radii || b.densities || b.motors || b.joint_limits || b.sensors) {
            r.error(t, "Body tuning is on but nothing is allowed to change.");
        }
    }
    if let Learner::Reinforcement { settings: s } = &c.learner {
        if c.body.is_some() {
            r.error(t, "Body tuning needs evolution: switch it off, or train by evolution.");
        }
        if s.attempts < MIN_ATTEMPTS || s.attempts > MAX_ATTEMPTS {
            r.error(
                t,
                format!("Attempts per round must be from {MIN_ATTEMPTS} to {MAX_ATTEMPTS}."),
            );
        }
        if !(s.learning_rate > 0.0 && in_range(s.learning_rate, 0.0, 1.0)) {
            r.error(t, "Learning rate must be above 0 and at most 1.");
        }
        if !(s.action_noise > 0.0 && in_range(s.action_noise, 0.0, 2.0)) {
            r.error(t, "The size of the random nudges must be above 0 and at most 2.");
        }
        if !in_range(s.horizon_secs, 0.1, 60.0) {
            r.error(t, "How far ahead feedback counts must be between 0.1 and 60 seconds.");
        }
        if !in_range(s.gae_lambda, 0.0, 1.0) {
            r.error(t, "The advantage weighting must be between 0 and 1.");
        }
        if !(s.clip > 0.0 && in_range(s.clip, 0.0, 1.0)) {
            r.error(t, "The update limit must be above 0 and at most 1.");
        }
        if s.epochs == 0 || s.epochs > 64 {
            r.error(t, "Passes per update must be from 1 to 64.");
        }
        if s.minibatch < 16 || s.minibatch > 1 << 20 {
            r.error(t, "Ticks per gradient step must be from 16 to 1048576.");
        }
        if s.value_hidden.len() > MAX_HIDDEN_LAYERS || s.value_hidden.iter().any(|&h| h == 0 || h > MAX_HIDDEN_UNITS) {
            r.error(
                t,
                format!(
                    "The value estimator may have at most {MAX_HIDDEN_LAYERS} hidden layers of 1 to {MAX_HIDDEN_UNITS} units."
                ),
            );
        }
    }

    r.0
}

/// Checks new settings for a run that exists (`PUT /runs/{id}/config`,
/// `PUT /searches/{id}/config`): everything [`validate_train_config`]
/// reports for `new`, plus an error for every fixed setting that differs
/// from `old`, the run's settings. Fixed, because they say what the brain
/// or its learner is, or only where training starts:
///
/// - `seed`
/// - `brain` (layers and clock: the brain's shape and inputs)
/// - `body` (body tuning, on or off and every setting of it)
/// - `fixed_test_courses`
/// - the kind of `learner`, and for [`Learner::Reinforcement`] its
///   `value_hidden`, `learning_rate` and `action_noise` (the last two are
///   starting values of things that adjust by themselves)
///
/// Everything else may differ.
pub fn validate_train_config_change(old: &TrainConfig, new: &TrainConfig) -> Vec<Issue> {
    let mut r = Report(validate_train_config(new));
    let t = IssueTarget::Config;
    const WHY: &str = "cannot be changed once training has started. Reset the brain to train with another.";
    if new.seed != old.seed {
        r.error(t, format!("The seed {WHY}"));
    }
    if new.brain != old.brain {
        r.error(t, format!("The brain's layers and clock {WHY}"));
    }
    if new.body != old.body {
        r.error(t, format!("Body tuning {WHY}"));
    }
    if new.fixed_test_courses != old.fixed_test_courses {
        r.error(t, format!("Which test courses are used {WHY}"));
    }
    match (&old.learner, &new.learner) {
        (Learner::Evolution, Learner::Evolution) => {}
        (Learner::Reinforcement { settings: a }, Learner::Reinforcement { settings: b }) => {
            if a.value_hidden != b.value_hidden {
                r.error(t, format!("The layers of the learner's second network {WHY}"));
            }
            if a.learning_rate != b.learning_rate {
                r.error(
                    t,
                    "The starting step size only says where training starts: the step has adjusted by itself since, so it cannot be changed now.",
                );
            }
            if a.action_noise != b.action_noise {
                r.error(
                    t,
                    "The size of the random nudges only says where training starts: the brain has learned its own since, so it cannot be changed now.",
                );
            }
        }
        _ => r.error(t, format!("The way the brain learns {WHY}")),
    }
    r.0
}

/// Checks the settings of a body search (`BodySearchConfig`). The run's
/// `TrainConfig` is checked separately by [`validate_train_config`]; a
/// search cannot be combined with body tuning (`TrainConfig::body`).
pub fn validate_body_search(c: &BodySearchConfig, train: &TrainConfig) -> Vec<Issue> {
    let mut r = Report(Vec::new());
    let t = IssueTarget::Config;
    if c.variants < 2 || c.variants > MAX_SEARCH_VARIANTS {
        r.error(t, format!("A body search keeps from 2 to {MAX_SEARCH_VARIANTS} bodies."));
    }
    if c.stage_generations == 0 || c.stage_generations > MAX_STAGE_GENERATIONS {
        r.error(
            t,
            format!("Generations per round must be between 1 and {MAX_STAGE_GENERATIONS}."),
        );
    }
    if c.grace > MAX_SEARCH_GRACE {
        r.error(t, format!("A new body can be protected for at most {MAX_SEARCH_GRACE} comparisons."));
    }
    if c.tries == 0 || c.tries > MAX_EVAL_TRIES {
        r.error(t, format!("Tries per test course must be between 1 and {MAX_EVAL_TRIES}."));
    }
    if !c.changes.any() {
        r.error(t, "A body search needs at least one kind of change switched on.");
    }
    let b = c.budget;
    if ![b.size, b.mass, b.power].iter().all(|v| in_range(*v, 1.0, MAX_BODY_BUDGET)) {
        r.error(t, format!("Body budgets must be between 1 and {MAX_BODY_BUDGET} times the design."));
    }
    if c.max_new_parts as usize > MAX_PARTS {
        r.error(t, format!("A body can gain at most {MAX_PARTS} parts."));
    }
    if train.body.is_some() {
        r.error(t, "A body search cannot also tune the body: switch body tuning off.");
    }
    r.0
}
