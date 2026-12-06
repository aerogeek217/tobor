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

pub const MAX_HIDDEN_LAYERS: usize = 4;
pub const MAX_HIDDEN_UNITS: u32 = 256;
pub const MAX_POPULATION: u32 = 8192;

/// Most saved courses one run may practise on (`TrainConfig::practice_courses`).
pub const MAX_PRACTICE_COURSES: usize = 64;
