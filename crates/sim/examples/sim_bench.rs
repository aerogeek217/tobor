//! Simulator throughput benchmark.
//!
//! `cargo run --release -p tobor-sim --example sim_bench [-- <secs per episode> <episodes> <reps>]`
//! (add `--no-default-features --features backend-physics` for the physics backend)
//!
//! For rover, biped, hopper and dog (or the robots listed in
//! `TOBOR_BENCH_ROBOTS=a,b`), runs fixed-length episodes with random actions
//! on a bumpy course, single-threaded and on all cores (rayon), and prints
//! control ticks/s and physics steps/s, plus the cost of `Episode::new`.

#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

use rayon::prelude::*;
use std::path::PathBuf;
use std::time::Instant;
use tobor_model::{BrainSpec, CourseRole, CourseSpec, Polyline, RobotSpec, Vec2};
use tobor_sim::*;

fn load_robot(name: &str) -> RobotSpec {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../presets/robots")
        .join(format!("{name}.json"));
    serde_json::from_str(&std::fs::read_to_string(&p).unwrap()).unwrap()
}

/// 120 m of bumpy ground: bumps every 0.5 m, up to ±8 cm, plus gentle hills.
fn bumpy_course() -> CourseSpec {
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

/// Random actions, re-drawn every 10 ticks, seeded per episode.
struct RandomPolicy {
    state: u64,
    seed: u64,
    tick: u64,
    cur: Vec<f32>,
}

impl Policy for RandomPolicy {
    fn reset(&mut self) {
        self.state = self.seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        self.tick = 0;
    }
    fn act(&mut self, _obs: &[f32], actions: &mut [f32]) {
        if self.tick.is_multiple_of(10) {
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

fn run_batch(rb: &RobotBlueprint, cb: &CourseBlueprint, secs: f32, seeds: &[u64], parallel: bool) -> (f64, u64, u64) {
    let one = |&seed: &u64| -> (u64, u64) {
        let opts = EpisodeOptions {
            seed,
            randomization: tobor_model::TrainConfig::default().randomization,
            max_secs: secs,
            terminate: false,
        };
        let mut pol = RandomPolicy {
            state: 0,
            seed,
            tick: 0,
            cur: Vec::new(),
        };
        let mut ticks = 0u64;
        let mut steps = 0u64;
        run_episode_with(rb, cb, &opts, &mut pol, &mut |ep, _, _| {
            ticks = ep.ticks();
            steps = ep.physics_steps();
        });
        (ticks, steps)
    };
    let t0 = Instant::now();
    let (ticks, steps) = if parallel {
        seeds
            .par_iter()
            .map(one)
            .reduce(|| (0, 0), |a, b| (a.0 + b.0, a.1 + b.1))
    } else {
        seeds.iter().map(one).fold((0, 0), |a, b| (a.0 + b.0, a.1 + b.1))
    };
    (t0.elapsed().as_secs_f64(), ticks, steps)
}

#[cfg(feature = "backend-rapier")]
fn solver() -> String {
    format!("{PHYSICS_STEPS_PER_TICK} Rapier steps/tick × {SOLVER_ITERATIONS} solver iterations")
}

#[cfg(not(feature = "backend-rapier"))]
fn solver() -> String {
    format!("{PHYSICS_STEPS_PER_TICK} tobor-physics step/tick × {PHYSICS_SUBSTEPS} sub-steps")
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let secs: f32 = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(10.0);
    let n_par: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(256);
    let reps: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(3);
    let n_single = (n_par / 16).max(4);
    let robots: Vec<String> = match std::env::var("TOBOR_BENCH_ROBOTS") {
        Ok(list) => list.split(',').filter(|s| !s.is_empty()).map(String::from).collect(),
        Err(_) => ["rover", "biped", "hopper", "dog"].iter().map(|s| s.to_string()).collect(),
    };

    let course = CourseBlueprint::new(&bumpy_course()).unwrap();
    let threads = rayon::current_num_threads();
    println!(
        "tobor-sim bench [backend: {BACKEND}]: {}, {secs} s episodes through Episode (observe + step + \
         termination), random actions, bumpy course, {threads} rayon threads, {reps} reps (min–max)",
        solver()
    );

    for name in &robots {
        let rb = RobotBlueprint::new(&load_robot(name), &BrainSpec::default()).unwrap();
        let fmt = |v: &[f64]| {
            let lo = v.iter().cloned().fold(f64::INFINITY, f64::min);
            let hi = v.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            format!("{lo:>10.0} – {hi:<10.0}")
        };
        let (mut new_ns, mut t1s, mut tps, mut s1s) = (vec![], vec![], vec![], vec![]);
        for rep in 0..reps {
            // Episode::new cost.
            let opts = EpisodeOptions::default();
            let n_new = 20_000;
            let t0 = Instant::now();
            let mut keep = 0usize;
            for _ in 0..n_new {
                let ep = Episode::new(&rb, &course, &opts);
                keep += ep.n_parts();
                std::hint::black_box(&ep);
            }
            new_ns.push(t0.elapsed().as_nanos() as f64 / n_new as f64);
            std::hint::black_box(keep);

            let base = rep as u64 * 10_000;
            let seeds_single: Vec<u64> = (base..base + n_single as u64).collect();
            let seeds_par: Vec<u64> = (base..base + n_par as u64).collect();
            let (t1, ticks1, steps1) = run_batch(&rb, &course, secs, &seeds_single, false);
            let (tp, ticksp, _) = run_batch(&rb, &course, secs, &seeds_par, true);
            t1s.push(ticks1 as f64 / t1);
            s1s.push(steps1 as f64 / t1);
            tps.push(ticksp as f64 / tp);
        }
        println!("\n{name}: {} parts, {} joints", rb.n_parts(), rb.spec().joints.len());
        println!("  Episode::new          {} ns", fmt(&new_ns));
        println!("  1 thread   ticks/s    {}   (physics steps/s {})", fmt(&t1s), fmt(&s1s));
        println!("  {threads:>2} threads ticks/s    {}", fmt(&tps));
    }
}
