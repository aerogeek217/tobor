//! Diagnostic for the reinforcement learner: on every validation course the
//! champion of a checkpoint fails, how many of N copies of it with random
//! nudges (at the run's spread times each given factor) get further, and
//! how many finish.
//!
//! `cargo run --release -p tobor-train --example rl_probe -- CHECKPOINT [N] [FACTOR,...]`

use tobor_model::ReplayWho;
use tobor_train::{Checkpoint, ReplayRequest, replay, validation_params};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let path = args.first().expect("checkpoint path");
    let n: u32 = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(64);
    let factors: Vec<f32> = args
        .get(2)
        .map(|s| s.split(',').filter_map(|x| x.parse().ok()).collect())
        .unwrap_or_else(|| vec![1.0, 2.0, 4.0]);
    let cp: Checkpoint = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let nudges = cp.nudges().expect("a reinforcement checkpoint");
    println!("nudges {:?}", nudges.iter().map(|x| (x * 1000.0).round() / 1000.0).collect::<Vec<_>>());
    let brain = cp.brain();
    let robot = cp.robot().clone();
    let config = cp.config().clone();
    let mut totals = vec![(0u32, 0u32); factors.len()];
    // Expected completions over all validation courses, per factor, and the
    // champion's.
    let mut expected = vec![0.0f64; factors.len()];
    let mut champ_done = 0u32;
    for (i, p) in validation_params(&robot, &config).iter().enumerate() {
        let course = tobor_terrain::generate(p);
        let mut line = String::new();
        let mut champ_progress = 0.0;
        let mut failed = false;
        for (fi, f) in factors.iter().enumerate() {
            let scaled: Vec<f32> = nudges.iter().map(|x| x * f).collect();
            let d = replay(&ReplayRequest {
                replay_id: 0,
                run_id: "probe",
                generation: 1000 + i as u32,
                robot: &robot,
                brain: &brain,
                config: &config,
                sigma: 0.0,
                nudges: Some(&scaled),
                reference_scale: None,
                course: &course,
                body: None,
                who: ReplayWho::Swarm { count: n + 1 },
            })
            .unwrap();
            let champ = d.header.robots[0].result;
            let others = &d.header.robots[1..];
            expected[fi] += others.iter().filter(|r| r.result.reached).count() as f64 / n as f64;
            if fi == 0 && champ.reached {
                champ_done += 1;
            }
            if champ.reached {
                continue;
            }
            failed = true;
            champ_progress = champ.progress;
            let further = others.iter().filter(|r| r.result.progress > champ.progress + 0.02).count() as u32;
            let done = others.iter().filter(|r| r.result.reached).count() as u32;
            totals[fi].0 += further;
            totals[fi].1 += done;
            line += &format!(" | x{f}: further {further:>3} done {done:>3}");
        }
        if failed {
            println!("v{i:<2} d {:.2} champ prog {:.2}{line}", p.difficulty, champ_progress);
        }
    }
    for ((f, (a, b)), e) in factors.iter().zip(totals).zip(&expected) {
        println!("total x{f}: further {a} done {b} (of {n} per failed course); expected completions over all courses {e:.1}");
    }
    println!("champion completes {champ_done}");
}
