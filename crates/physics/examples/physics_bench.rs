//! Throughput benchmark: tobor-physics vs the Rapier simulator (tobor-sim),
//! measured in the same run.
//!
//! `cargo run --release -p tobor-physics --example physics_bench [-- <secs per episode> <episodes per thread-run> <reps>]`
//!
//! For rover, biped, hopper and dog under random motor commands (re-drawn
//! every 10 ticks, default training randomisation) on a generated bumpy
//! course: control ticks/s single-threaded and on all threads (rayon), and
//! the cost of building a world. One tick = 1/60 s. Both sides do the same
//! per-tick work besides physics: read the observation inputs (core pose and
//! velocities, joint angles and speeds, rangefinder ray casts, contact
//! flags), compute actions, apply them. The physics side runs a minimal
//! episode loop on `World` (spawn, actions → motors, step); the Rapier side
//! runs `tobor_sim::run_episode_with` in playground mode.
//!
//! The machine may be shared, so each measurement is repeated and reported
//! as a range (min–max), plus this thread's CPU cycles per tick for the
//! single-threaded runs (insensitive to preemption, though not to SMT
//! contention).

#[path = "../tests/common/mod.rs"]
mod common;
use common::*;
use rayon::prelude::*;
use std::time::Instant;
use tobor_model::{BrainSpec, Randomization, RobotSpec, SensorSpec, TerrainFeature};
use tobor_physics::World;
use tobor_physics::spec::vec2;

#[cfg(windows)]
fn thread_cycles() -> u64 {
    unsafe extern "system" {
        fn GetCurrentThread() -> isize;
        fn QueryThreadCycleTime(thread: isize, cycles: *mut u64) -> i32;
    }
    let mut c = 0u64;
    unsafe {
        QueryThreadCycleTime(GetCurrentThread(), &mut c);
    }
    c
}
#[cfg(not(windows))]
fn thread_cycles() -> u64 {
    0
}

fn bench_course(spec: &RobotSpec) -> tobor_model::CourseSpec {
    tobor_terrain::generate(&tobor_model::GenParams {
        seed: 12345,
        difficulty: 0.6,
        scale: spec.scale(),
        length: 120.0,
        features: vec![TerrainFeature::Flat, TerrainFeature::Rough, TerrainFeature::Slope],
    })
}

/// Random actions re-drawn every 10 ticks (the simulator benchmark's policy).
struct Rand10 {
    state: u64,
    tick: u64,
    cur: Vec<f32>,
}

impl Rand10 {
    fn new(seed: u64) -> Self {
        Self {
            state: seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1,
            tick: 0,
            cur: Vec::new(),
        }
    }
    fn act(&mut self, obs: &[f32], actions: &mut [f32]) {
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
        std::hint::black_box(obs);
    }
}

impl tobor_sim::Policy for Rand10 {
    fn act(&mut self, obs: &[f32], actions: &mut [f32]) {
        Rand10::act(self, obs, actions)
    }
}

/// Precomputed sensor list for the physics side.
struct Sensors {
    rays: Vec<(usize, tobor_physics::Vec2, tobor_physics::Vec2, f32)>,
    contacts: Vec<usize>,
}

fn sensors(spec: &RobotSpec) -> Sensors {
    let mut s = Sensors {
        rays: vec![],
        contacts: vec![],
    };
    for x in &spec.sensors {
        match *x {
            SensorSpec::Rangefinder {
                part,
                origin,
                angle,
                range,
                ..
            } => s.rays.push((
                spec.part_index(part).unwrap(),
                vec2(origin),
                tobor_physics::Vec2::new(angle.cos(), angle.sin()),
                range,
            )),
            SensorSpec::Contact { part, .. } => s.contacts.push(spec.part_index(part).unwrap()),
        }
    }
    s
}

/// One physics-side episode; returns ticks simulated.
fn physics_episode(rig: &Rig, sens: &Sensors, seed: u64, ticks: u64, obs: &mut Vec<f32>) -> u64 {
    let mut w = World::new(&rig.model, &rig.terrain, rig.offset);
    let spec = &rig.spec;
    let core = rig.core();
    let mut pol = Rand10::new(seed);
    let mut act = vec![0.0; rig.n_out()];
    // Per-episode randomisation like the simulator: friction and torque.
    let mut s = seed.wrapping_mul(0x2545_F491_4F6C_DD1D) | 1;
    let mut rnd = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0
    };
    for i in 0..w.body_count() {
        let f = w.body_friction(i) * (1.0 + 0.2 * rnd());
        w.set_body_friction(i, f);
    }
    let scales: Vec<f32> = (0..spec.joints.len()).map(|_| 1.0 + 0.1 * rnd()).collect();
    for _ in 0..ticks {
        obs.clear();
        let r = w.body_rotation(core);
        obs.extend_from_slice(&[r.s, r.c, w.angular_velocity(core)]);
        let v = w.linear_velocity(core);
        obs.extend_from_slice(&[v.x, v.y]);
        for j in 0..w.joint_count() {
            obs.push(w.joint_angle(j));
            obs.push(w.joint_speed(j));
        }
        for &(i, o, d, range) in &sens.rays {
            let p = w.body_point(i, o);
            let dir = w.body_rotation(i).rotate(d);
            obs.push(w.ray_cast(p, dir, range).map_or(0.0, |t| 1.0 - t / range));
        }
        for &i in &sens.contacts {
            obs.push(if w.touching(i) { 1.0 } else { 0.0 });
        }
        pol.act(obs, &mut act);
        set_actions(&mut w, spec, &act, Some(&scales));
        w.step(DT);
    }
    std::hint::black_box(w.body_center(core));
    ticks
}

fn rapier_episode(rb: &tobor_sim::RobotBlueprint, cb: &tobor_sim::CourseBlueprint, seed: u64, secs: f32) -> u64 {
    let opts = tobor_sim::EpisodeOptions {
        seed,
        randomization: tobor_model::TrainConfig::default().randomization,
        max_secs: secs,
        terminate: false,
    };
    let mut pol = Rand10::new(seed);
    let mut ticks = 0;
    tobor_sim::run_episode_with(rb, cb, &opts, &mut pol, &mut |ep, _, _| ticks = ep.ticks());
    ticks
}

struct Range {
    lo: f64,
    hi: f64,
}

impl Range {
    fn new() -> Self {
        Range {
            lo: f64::INFINITY,
            hi: f64::NEG_INFINITY,
        }
    }
    fn add(&mut self, v: f64) {
        self.lo = self.lo.min(v);
        self.hi = self.hi.max(v);
    }
    fn fmt_k(&self) -> String {
        format!("{:>6.0}–{:<6.0}k", self.lo / 1e3, self.hi / 1e3)
    }
}

fn main() {
    if tobor_sim::BACKEND != "rapier" {
        eprintln!(
            "this example compares against tobor-sim's Rapier backend, but tobor-sim is built with backend `{}`; \n             run it from a checkout whose crates/sim/Cargo.toml has `default = [\"backend-rapier\"]`",
            tobor_sim::BACKEND
        );
        std::process::exit(2);
    }
    let args: Vec<String> = std::env::args().collect();
    let secs: f32 = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(10.0);
    let n_eps: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(256);
    let reps: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(3);
    let n_single = (n_eps / 16).max(4);
    let ticks_per_ep = (secs * 60.0).round() as u64;
    let threads = rayon::current_num_threads();
    let st = tobor_physics::Settings::default();
    println!(
        "bench: {secs} s episodes ({ticks_per_ep} ticks), random actions held 10 ticks, generated bumpy course, \
         {threads} threads, {reps} reps (ranges are min–max)\n\
         tobor-physics: 1 step/tick × {} sub-steps | tobor-sim reference backend ({}): {} steps/tick",
        st.substeps,
        tobor_sim::BACKEND,
        tobor_sim::PHYSICS_STEPS_PER_TICK
    );
    let _ = Randomization::NONE;

    for name in ["rover", "biped", "hopper", "dog"] {
        let spec = robot(name);
        let cs = bench_course(&spec);
        let rig = Rig::new(&spec, &cs);
        let sens = sensors(&spec);
        let rb = tobor_sim::RobotBlueprint::new(&spec, &BrainSpec::default()).unwrap();
        let cb = tobor_sim::CourseBlueprint::new(&cs).unwrap();

        // World construction.
        let mut new_p = Range::new();
        let mut new_r = Range::new();
        for _ in 0..reps {
            let n = 200_000;
            let t0 = Instant::now();
            for _ in 0..n {
                let w = World::new(&rig.model, &rig.terrain, rig.offset);
                std::hint::black_box(&w);
            }
            new_p.add(t0.elapsed().as_nanos() as f64 / n as f64);
            let n = 20_000;
            let opts = tobor_sim::EpisodeOptions::default();
            let t0 = Instant::now();
            for _ in 0..n {
                let ep = tobor_sim::Episode::new(&rb, &cb, &opts);
                std::hint::black_box(&ep);
            }
            new_r.add(t0.elapsed().as_nanos() as f64 / n as f64);
        }

        let mut p1 = Range::new();
        let mut r1 = Range::new();
        let mut pc = Range::new();
        let mut rc = Range::new();
        let mut pn = Range::new();
        let mut rn = Range::new();
        for rep in 0..reps {
            let base = rep as u64 * 1000;
            // Single thread.
            let mut obs = Vec::with_capacity(64);
            let t0 = Instant::now();
            let c0 = thread_cycles();
            let mut ticks = 0;
            for s in 0..n_single as u64 {
                ticks += physics_episode(&rig, &sens, base + s, ticks_per_ep, &mut obs);
            }
            let cyc = (thread_cycles() - c0) as f64 / ticks as f64;
            p1.add(ticks as f64 / t0.elapsed().as_secs_f64());
            pc.add(cyc);

            let t0 = Instant::now();
            let c0 = thread_cycles();
            let mut ticks = 0;
            for s in 0..(n_single as u64 / 4).max(2) {
                ticks += rapier_episode(&rb, &cb, base + s, secs);
            }
            let cyc = (thread_cycles() - c0) as f64 / ticks as f64;
            r1.add(ticks as f64 / t0.elapsed().as_secs_f64());
            rc.add(cyc);

            // All threads.
            let t0 = Instant::now();
            let ticks: u64 = (0..n_eps as u64 * 4)
                .into_par_iter()
                .map_init(|| Vec::with_capacity(64), |obs, s| physics_episode(&rig, &sens, base + s, ticks_per_ep, obs))
                .sum();
            pn.add(ticks as f64 / t0.elapsed().as_secs_f64());
            let t0 = Instant::now();
            let ticks: u64 = (0..n_eps as u64)
                .into_par_iter()
                .map(|s| rapier_episode(&rb, &cb, base + s, secs))
                .sum();
            rn.add(ticks as f64 / t0.elapsed().as_secs_f64());
        }
        println!(
            "\n{name}: {} parts, {} joints, {} sensors",
            spec.parts.len(),
            spec.joints.len(),
            spec.sensors.len()
        );
        println!("                      tobor-physics            tobor-sim (Rapier)       ratio");
        println!(
            "  world construction  {:>6.0}–{:<6.0} ns        {:>6.0}–{:<6.0} ns        {:.0}×",
            new_p.lo,
            new_p.hi,
            new_r.lo,
            new_r.hi,
            new_r.lo / new_p.lo
        );
        println!(
            "  1 thread ticks/s    {}              {}              {:.1}× (best/best)",
            p1.fmt_k(),
            r1.fmt_k(),
            p1.hi / r1.hi
        );
        println!(
            "  1 thread cycles/tick {:>6.0}–{:<6.0}          {:>6.0}–{:<6.0}          {:.1}×",
            pc.lo,
            pc.hi,
            rc.lo,
            rc.hi,
            rc.lo / pc.lo
        );
        println!(
            "  {threads:>2} threads ticks/s  {}              {}              {:.1}× (best/best)",
            pn.fmt_k(),
            rn.fmt_k(),
            pn.hi / rn.hi
        );
    }
}
