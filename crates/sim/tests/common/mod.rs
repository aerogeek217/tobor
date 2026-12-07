#![allow(dead_code)]

use std::path::PathBuf;
use tobor_model::*;
use tobor_sim::*;

pub fn presets_dir(kind: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../presets")
        .join(kind)
}

pub fn robot(name: &str) -> RobotSpec {
    let p = presets_dir("robots").join(format!("{name}.json"));
    serde_json::from_str(&std::fs::read_to_string(&p).unwrap()).unwrap()
}

pub fn course(name: &str) -> CourseSpec {
    let p = presets_dir("courses").join(format!("{name}.json"));
    serde_json::from_str(&std::fs::read_to_string(&p).unwrap()).unwrap()
}

pub fn all_robot_names() -> Vec<String> {
    let mut v: Vec<String> = std::fs::read_dir(presets_dir("robots"))
        .unwrap()
        .filter_map(|e| {
            let p = e.unwrap().path();
            (p.extension()? == "json").then(|| p.file_stem().unwrap().to_string_lossy().into_owned())
        })
        .collect();
    v.sort();
    v
}

pub fn rb(spec: &RobotSpec) -> RobotBlueprint {
    RobotBlueprint::new(spec, &BrainSpec::default()).unwrap()
}

pub fn cb(spec: &CourseSpec) -> CourseBlueprint {
    CourseBlueprint::new(spec).unwrap()
}

pub fn opts(max_secs: f32) -> EpisodeOptions {
    EpisodeOptions {
        seed: 7,
        randomization: Randomization::NONE,
        max_secs,
        terminate: true,
    }
}

pub fn playground(max_secs: f32) -> EpisodeOptions {
    EpisodeOptions {
        terminate: false,
        ..opts(max_secs)
    }
}

/// A flat course from `x0` to `x1` at height `y`, start at 0, goal far right.
pub fn flat_course(x0: f32, x1: f32, y: f32, start_y: f32, goal_x: f32) -> CourseSpec {
    CourseSpec {
        movers: Vec::new(),
        id: "test-flat".into(),
        name: "test flat".into(),
        terrain: vec![Polyline {
            points: vec![Vec2::new(x0, y), Vec2::new(x1, y)],
        }],
        start: Vec2::new(0.0, start_y),
        goal: Vec2::new(goal_x, y),
        goal_radius: 0.5,
        role: CourseRole::Train,
    }
}

/// Actions that make every servo hold its rest angle (spin motors: 0).
pub fn rest_actions(spec: &RobotSpec) -> Vec<f32> {
    spec.joints
        .iter()
        .filter(|j| j.motor.is_driven())
        // Action 0 is the rest pose for servos (`AngleLimits::target`).
        .map(|_| 0.0)
        .collect()
}

/// Deterministic pseudo-random actions, re-drawn every `hold` ticks.
pub struct RandomPolicy {
    pub seed: u64,
    pub hold: u64,
    state: u64,
    tick: u64,
    cur: Vec<f32>,
}

impl RandomPolicy {
    pub fn new(seed: u64, hold: u64) -> Self {
        Self {
            seed,
            hold,
            state: 0,
            tick: 0,
            cur: Vec::new(),
        }
    }
}

impl Policy for RandomPolicy {
    fn reset(&mut self) {
        self.state = self.seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        self.tick = 0;
    }
    fn act(&mut self, _obs: &[f32], actions: &mut [f32]) {
        if self.tick.is_multiple_of(self.hold) {
            self.cur.resize(actions.len(), 0.0);
            for a in self.cur.iter_mut() {
                self.state ^= self.state << 13;
                self.state ^= self.state >> 7;
                self.state ^= self.state << 17;
                *a = (self.state >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0;
            }
        }
        self.tick += 1;
        actions.copy_from_slice(&self.cur);
    }
}

pub struct Constant(pub Vec<f32>);

impl Policy for Constant {
    fn act(&mut self, _obs: &[f32], actions: &mut [f32]) {
        actions.copy_from_slice(&self.0);
    }
}

/// World-space lowest point of a part given its transform.
pub fn part_lowest_y(shape: &PartShape, x: f32, y: f32, angle: f32) -> f32 {
    let (s, c) = angle.sin_cos();
    let tf = |p: Vec2| Vec2::new(x + c * p.x - s * p.y, y + s * p.x + c * p.y);
    match *shape {
        PartShape::Capsule { a, b, radius } => tf(a).y.min(tf(b).y) - radius,
        PartShape::Circle { center, radius } => tf(center).y - radius,
    }
}

/// Transform a design-space point of part `i` with `tf` (3 floats per part).
pub fn to_world(tf: &[f32], i: usize, p: Vec2) -> Vec2 {
    let (x, y, a) = (tf[3 * i], tf[3 * i + 1], tf[3 * i + 2]);
    let (s, c) = a.sin_cos();
    Vec2::new(x + c * p.x - s * p.y, y + s * p.x + c * p.y)
}

/// A bitwise fingerprint of an episode's full trajectory.
pub fn trajectory_hash(
    robot: &RobotBlueprint,
    course: &CourseBlueprint,
    opts: &EpisodeOptions,
    policy: &mut dyn Policy,
) -> (EpisodeResult, u64) {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let mut tf = vec![0.0f32; 3 * robot.n_parts()];
    let mut eat = |v: f32| {
        h ^= v.to_bits() as u64;
        h = h.wrapping_mul(0x100_0000_01b3);
    };
    struct Dyn<'a>(&'a mut dyn Policy);
    impl Policy for Dyn<'_> {
        fn reset(&mut self) {
            self.0.reset()
        }
        fn act(&mut self, o: &[f32], a: &mut [f32]) {
            self.0.act(o, a)
        }
    }
    let r = run_episode_with(robot, course, opts, &mut Dyn(policy), &mut |ep, obs, act| {
        ep.write_transforms(&mut tf);
        for &v in tf.iter().chain(obs).chain(act) {
            eat(v);
        }
    });
    (r, h)
}
