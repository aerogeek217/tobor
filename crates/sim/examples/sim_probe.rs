//! Prints a short trace of a preset robot on a preset course, for eyeballing
//! physics behaviour.
//!
//! `cargo run --release -p tobor-sim --example sim_probe -- <robot> <course> <mode> [secs]`
//! where mode is `zero` (all actions 0), `rest` (actions that hold the rest
//! pose), `max` (all +1), `min` (all −1) or `random`.

use std::path::PathBuf;
use tobor_model::{BrainSpec, CourseSpec, MotorSpec, RobotSpec};
use tobor_sim::*;

fn presets(kind: &str, name: &str) -> String {
    if name.ends_with(".json") {
        return std::fs::read_to_string(name).unwrap();
    }
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../presets")
        .join(kind)
        .join(format!("{name}.json"));
    std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display()))
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let robot_name = args.get(1).map(String::as_str).unwrap_or("biped");
    let course_name = args.get(2).map(String::as_str).unwrap_or("flat-run");
    let mode = args.get(3).map(String::as_str).unwrap_or("rest");
    let secs: f32 = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(10.0);

    let spec: RobotSpec = serde_json::from_str(&presets("robots", robot_name)).unwrap();
    let course: CourseSpec = serde_json::from_str(&presets("courses", course_name)).unwrap();
    let rb = RobotBlueprint::new(&spec, &BrainSpec::default()).unwrap();
    let cb = CourseBlueprint::new(&course).unwrap();
    let rest: Vec<f32> = spec
        .joints
        .iter()
        .filter(|j| j.motor.is_driven())
        .map(|j| match (j.motor, j.limits) {
            (MotorSpec::Servo { .. }, Some(l)) => 2.0 * (0.0 - l.min) / (l.max - l.min) - 1.0,
            _ => 0.0,
        })
        .collect();
    let opts = EpisodeOptions {
        seed: 1,
        max_secs: secs,
        terminate: std::env::var("TOBOR_TERM").map(|v| v == "1").unwrap_or(false),
        ..Default::default()
    };
    let mut ep = Episode::new(&rb, &cb, &opts);
    let mut obs = vec![0.0; rb.layout().n_inputs()];
    let mut act = vec![0.0; rb.layout().n_outputs()];
    let mut tf = vec![0.0; 3 * rb.n_parts()];
    let mut state = 12345u64;
    loop {
        ep.observe(&mut obs);
        let t = ep.ticks();
        for (i, a) in act.iter_mut().enumerate() {
            *a = match mode {
                "zero" => 0.0,
                "rest" => rest[i],
                "max" => 1.0,
                "min" => -1.0,
                _ => {
                    if t.is_multiple_of(15) {
                        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                        ((state >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
                    } else {
                        *a
                    }
                }
            };
        }
        let end = ep.step(&act);
        if ep.ticks().is_multiple_of(60) || end.is_some() {
            ep.write_transforms(&mut tf);
            let c = ep.core_position();
            println!(
                "t={:5.2} core=({:7.3},{:6.3}) tilt={:6.3} obs[0..5]={:?} contacts={:?} angles={:?}",
                ep.time(),
                c.x,
                c.y,
                tf[3 * spec.part_index(spec.core).unwrap() + 2],
                obs[0..5].iter().map(|v| (v * 100.0).round() / 100.0).collect::<Vec<_>>(),
                ep.part_contacts().iter().map(|&b| b as u8).collect::<Vec<_>>(),
                ep.joint_angles().iter().map(|v| (v * 100.0).round() / 100.0).collect::<Vec<_>>(),
            );
        }
        if end.is_none() && ep.time() >= secs {
            println!("stop: {:?}", ep.result());
            break;
        }
        if let Some(e) = end {
            println!("end: {e:?} {:?}", ep.result());
            break;
        }
    }
}
