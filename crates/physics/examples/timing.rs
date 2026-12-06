//! Micro-timing of `World::step` alone (no observation work), per preset and
//! sub-step count, single thread. Reports wall time and this thread's CPU
//! cycles (robust against other processes competing for the machine).
//! `cargo run --release -p tobor-physics --example timing [substeps...]`
#[path = "../tests/common/mod.rs"]
mod common;
use common::*;
use std::time::Instant;
use tobor_physics::Settings;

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

fn main() {
    if std::env::var("FTZ").is_ok() {
        #[allow(deprecated)]
        unsafe {
            use std::arch::x86_64::*;
            _mm_setcsr(_mm_getcsr() | 0x8040);
        }
        println!("FTZ/DAZ on");
    }
    let subs: Vec<u32> = std::env::args().skip(1).filter_map(|s| s.parse().ok()).collect();
    let subs = if subs.is_empty() { vec![4, 8] } else { subs };
    let course = bumpy_course();
    // Reference: the Rapier simulator's biped in the same run (SMT contention
    // from other processes changes absolute cycle counts between runs).
    {
        let spec = robot("biped");
        let rb = tobor_sim::RobotBlueprint::new(&spec, &tobor_model::BrainSpec::default()).unwrap();
        let cb = tobor_sim::CourseBlueprint::new(&course).unwrap();
        let opts = tobor_sim::EpisodeOptions {
            terminate: false,
            ..Default::default()
        };
        let mut best = f64::INFINITY;
        for _ in 0..3 {
            let c0 = thread_cycles();
            let mut ticks = 0;
            for seed in 0..3 {
                let mut ep = tobor_sim::Episode::new(&rb, &cb, &opts);
                let mut pol = RandomPolicy::new(seed, 10);
                let mut act = vec![0.0; 4];
                for _ in 0..600 {
                    pol.act(&mut act);
                    ep.step(&act);
                    ticks += 1;
                }
            }
            best = best.min((thread_cycles() - c0) as f64 / ticks as f64);
        }
        println!("rapier biped (reference): {best:8.0} cycles/tick");
    }
    for name in ["rover", "biped", "hopper", "dog"] {
        let spec = robot(name);
        for &sub in &subs {
            let settings = Settings {
                substeps: sub,
                ..Settings::default()
            };
            let rig = Rig::with_settings(&spec, &course, settings);
            let mut best = f64::INFINITY;
            let mut best_cyc = f64::INFINITY;
            let mut contacts = 0usize;
            let mut nt = 0usize;
            for _rep in 0..5 {
                let t0 = Instant::now();
                let c0 = thread_cycles();
                let mut ticks = 0;
                for seed in 0..20 {
                    let mut w = rig.world();
                    let mut pol = RandomPolicy::new(seed, 10);
                    let mut act = vec![0.0; rig.n_out()];
                    for _ in 0..600 {
                        pol.act(&mut act);
                        set_actions(&mut w, &spec, &act, None);
                        w.step(DT);
                        contacts += w.contact_count();
                        nt += 1;
                        ticks += 1;
                    }
                    std::hint::black_box(&w);
                }
                best = best.min(t0.elapsed().as_secs_f64() * 1e9 / ticks as f64);
                best_cyc = best_cyc.min((thread_cycles() - c0) as f64 / ticks as f64);
            }
            println!(
                "{name:7} substeps {sub}: {best:8.0} ns/tick (wall, best of 5) {best_cyc:8.0} cycles/tick  avg contacts {:.2}",
                contacts as f64 / nt as f64
            );
            let mut prof = [0u64; 8];
            let mut ticks = 0u64;
            for seed in 0..20 {
                let mut w = rig.world();
                let mut pol = RandomPolicy::new(seed, 10);
                let mut act = vec![0.0; rig.n_out()];
                for _ in 0..600 {
                    pol.act(&mut act);
                    set_actions(&mut w, &spec, &act, None);
                    w.step_profiled(DT, &mut prof);
                    ticks += 1;
                }
            }
            let names = ["collide", "prepare", "integrate", "warm", "joints", "contacts", "finalize", "-"];
            let line: Vec<String> = names.iter().zip(prof).take(7).map(|(n, p)| format!("{n} {:.0}", p as f64 / ticks as f64)).collect();
            println!("        tsc/tick: {}", line.join("  "));
        }
    }
}
