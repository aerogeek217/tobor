//! Hard clamps on what a robot or course may contain. Validation rejects
//! anything outside these; the editor should prevent it in the first place.

pub const MAX_PARTS: usize = 32;
pub const MAX_JOINTS: usize = 48;
pub const MAX_SENSORS: usize = 24;

pub const MIN_RADIUS: f32 = 0.01;
pub const MAX_RADIUS: f32 = 5.0;
/// Largest allowed coordinate magnitude in robot design space, metres.
pub const MAX_ROBOT_EXTENT: f32 = 20.0;

pub const MIN_DENSITY: f32 = 1.0;
pub const MAX_DENSITY: f32 = 2000.0;
pub const MAX_FRICTION: f32 = 4.0;

pub const MAX_TORQUE: f32 = 20_000.0;
pub const MAX_MOTOR_SPEED: f32 = 60.0;
pub const MAX_RANGE: f32 = 30.0;

pub const MAX_POLYLINES: usize = 256;
pub const MAX_COURSE_POINTS: usize = 20_000;
/// Largest allowed coordinate magnitude in a course, metres.
pub const MAX_COURSE_EXTENT: f32 = 2_000.0;

/// Most moving parts in one course.
pub const MAX_MOVING_PARTS: usize = 16;
/// Shortest and longest `Motion::Slide::period`, seconds.
pub const MIN_SLIDE_PERIOD: f32 = 0.5;
pub const MAX_SLIDE_PERIOD: f32 = 120.0;
/// Fastest a sliding part may travel at the middle of its run, m/s
/// (`π × |travel| / period`).
pub const MAX_SLIDE_SPEED: f32 = 20.0;
/// Fastest `Motion::Turn::speed`, rad/s, either way.
pub const MAX_TURN_SPEED: f32 = 10.0;
/// Largest `Motion::Hinge::damping`, N·m·s/rad. Far above a motor's torque
/// limit: damping that feels the same at every size grows with about the
/// 3.5th power of the size, and courses may be built for 10 m robots.
pub const MAX_HINGE_DAMPING: f32 = 1.0e8;

pub const MAX_HIDDEN_LAYERS: usize = 4;
pub const MAX_HIDDEN_UNITS: u32 = 256;
pub const MAX_POPULATION: u32 = 8192;

/// Most saved courses one run may practise on (`TrainConfig::practice_courses`).
pub const MAX_PRACTICE_COURSES: usize = 64;
/// Most saved courses one run may name for testing (`TrainConfig::test_courses`).
pub const MAX_TEST_COURSES: usize = 256;
