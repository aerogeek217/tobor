//! Shared helpers for tests and examples: presets, a minimal episode-like
//! driver around `World` mirroring `tobor_sim`'s semantics, random policies.
#![allow(dead_code)]

use std::path::PathBuf;
use std::sync::Arc;
use tobor_model::*;
use tobor_physics::spec::{self, SPAWN_CLEARANCE, TERRAIN_RADIUS};
use tobor_physics::{RobotModel, Settings, Terrain, World};

pub type V = tobor_physics::Vec2;

/// One control tick, seconds.
pub const DT: f32 = 1.0 / 60.0;

pub fn v(x: f32, y: f32) -> V {
    V::new(x, y)
}

pub fn presets_dir(kind: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../presets").join(kind)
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

pub fn course_from(points: Vec<Vec<(f32, f32)>>, start: (f32, f32), goal: (f32, f32)) -> CourseSpec {
    CourseSpec {
        movers: Vec::new(),
        id: "t".into(),
        name: "t".into(),
        terrain: points
            .into_iter()
            .map(|pl| Polyline {
                points: pl.into_iter().map(|(x, y)| Vec2::new(x, y)).collect(),
            })
            .collect(),
        start: Vec2::new(start.0, start.1),
        goal: Vec2::new(goal.0, goal.1),
        goal_radius: 0.5,
        role: CourseRole::Train,
    }
}

/// A robot on a course, ready to spawn worlds (canonical frame: leftward
/// courses are mirrored, as in `tobor_sim`).
#[derive(Clone)]
pub struct Rig {
    pub spec: RobotSpec,
    pub course: CourseSpec,
    pub model: Arc<RobotModel>,
    pub terrain: Arc<Terrain>,
    pub offset: V,
}

impl Rig {
    pub fn new(spec: &RobotSpec, course: &CourseSpec) -> Rig {
        Self::with_settings(spec, course, Settings::default())
    }

    pub fn with_settings(spec: &RobotSpec, course: &CourseSpec, settings: Settings) -> Rig {
        let canon = if course.is_leftward() { course.mirrored() } else { course.clone() };
        let model = Arc::new(spec::robot_model(spec, settings).unwrap());
        let terrain = Arc::new(spec::terrain(&canon, TERRAIN_RADIUS).unwrap());
        let offset = spec::spawn_offset(spec, spec::vec2(canon.start), SPAWN_CLEARANCE);
        Rig {
            spec: spec.clone(),
            course: canon,
            model,
            terrain,
            offset,
        }
    }

    pub fn world(&self) -> World {
        let mut w = World::new(&self.model, &self.terrain, self.offset);
        // Servos hold the rest pose before the first action, like the sim.
        set_actions(&mut w, &self.spec, &vec![0.0; self.spec.driven_joint_count()], None);
        w
    }

    pub fn core(&self) -> usize {
        self.spec.part_index(self.spec.core).unwrap()
    }

    pub fn core_pos(&self, w: &World) -> V {
        w.body_center(self.core())
    }

    pub fn n_out(&self) -> usize {
        self.spec.driven_joint_count()
    }

    /// Lowest point of the whole robot.
    pub fn lowest_y(&self, w: &World) -> f32 {
        let mut low = f32::INFINITY;
        for (i, p) in self.spec.parts.iter().enumerate() {
            let y = match p.shape {
                PartShape::Capsule { a, b, radius } => {
                    w.body_point(i, spec::vec2(a)).y.min(w.body_point(i, spec::vec2(b)).y) - radius
                }
                PartShape::Circle { center, radius } => w.body_point(i, spec::vec2(center)).y - radius,
            };
            low = low.min(y);
        }
        low
    }

    /// Rangefinder readings (`1 − hit / range`, or 0), sim semantics.
    pub fn rangefinders(&self, w: &World, out: &mut Vec<f32>) {
        out.clear();
        for s in &self.spec.sensors {
            if let SensorSpec::Rangefinder {
                part,
                origin,
                angle,
                range,
                ..
            } = *s
            {
                let i = self.spec.part_index(part).unwrap();
                let o = w.body_point(i, spec::vec2(origin));
                let d = w.body_rotation(i).rotate(V::new(angle.cos(), angle.sin()));
                out.push(match w.ray_cast(o, d, range) {
                    Some(t) => 1.0 - t / range,
                    None => 0.0,
                });
            }
        }
    }
}

/// Applies brain actions to the motors (sim semantics).
pub fn set_actions(w: &mut World, spec: &RobotSpec, actions: &[f32], torque_scale: Option<&[f32]>) {
    let mut k = 0;
    for (j, js) in spec.joints.iter().enumerate() {
        if js.motor.is_driven() {
            let s = torque_scale.map_or(1.0, |t| t[j]);
            w.set_motor(j, spec::motor_for_action(js, actions[k], s));
            k += 1;
        }
    }
}

/// One control tick: actions, then one step.
pub fn tick(w: &mut World, spec: &RobotSpec, actions: &[f32]) {
    set_actions(w, spec, actions, None);
    w.step(DT);
}

/// Deterministic pseudo-random actions, re-drawn every `hold` ticks (same
/// generator as `tobor_sim`'s tests).
pub struct RandomPolicy {
    state: u64,
    hold: u64,
    tick: u64,
    cur: Vec<f32>,
}

impl RandomPolicy {
    pub fn new(seed: u64, hold: u64) -> Self {
        Self {
            state: seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1,
            hold,
            tick: 0,
            cur: Vec::new(),
        }
    }

    pub fn act(&mut self, actions: &mut [f32]) {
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

/// 120 m of bumpy ground (the simulator benchmark's course).
pub fn bumpy_course() -> CourseSpec {
    let mut points = vec![Vec2::new(-10.0, 0.0), Vec2::new(1.0, 0.0)];
    let mut x = 1.5f32;
    let mut s = 1u32;
    while x < 120.0 {
        s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let bump = ((s >> 8) as f32 / (1u32 << 24) as f32 - 0.5) * 0.16;
        points.push(Vec2::new(x, 0.3 * (x * 0.15).sin() + bump));
        x += 0.5;
    }
    CourseSpec {
        movers: Vec::new(),
        id: "bench-bumpy".into(),
        name: "Bench bumpy".into(),
        terrain: vec![Polyline { points }],
        start: Vec2::new(0.0, 0.0),
        goal: Vec2::new(115.0, 0.0),
        goal_radius: 0.6,
        role: CourseRole::Train,
    }
}

/// A procedurally generated course for robot `spec` (all features).
pub fn generated_course(spec: &RobotSpec, seed: u32, difficulty: f32) -> CourseSpec {
    tobor_terrain::generate(&GenParams {
        seed,
        difficulty,
        scale: spec.scale(),
        length: 25.0 * spec.scale().max(0.5),
        features: vec![
            TerrainFeature::Flat,
            TerrainFeature::Slope,
            TerrainFeature::Rough,
            TerrainFeature::Step,
            TerrainFeature::Stairs,
            TerrainFeature::Gap,
            TerrainFeature::Hurdle,
        ],
    })
}

/// A bitwise fingerprint of a world's trajectory under a random policy.
pub fn trajectory_hash(rig: &Rig, seed: u64, ticks: usize) -> u64 {
    let mut w = rig.world();
    let mut pol = RandomPolicy::new(seed, 5);
    let mut act = vec![0.0; rig.n_out()];
    let mut tf = vec![0.0f32; 3 * rig.spec.parts.len()];
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for _ in 0..ticks {
        pol.act(&mut act);
        tick(&mut w, &rig.spec, &act);
        w.write_transforms(&mut tf);
        for &x in tf.iter().chain(std::iter::once(&(w.touching_mask() as f32))) {
            h ^= x.to_bits() as u64;
            h = h.wrapping_mul(0x100_0000_01b3);
        }
        for j in 0..w.joint_count() {
            h ^= w.joint_angle(j).to_bits() as u64;
            h = h.wrapping_mul(0x100_0000_01b3);
        }
    }
    h
}
