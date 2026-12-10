//! Diagnostic: what the gait terms do to the reinforcement learner's
//! feedback, and what the reward pays for speed.
//!
//! `terms ROUNDS CHECKPOINT...`: restores each checkpoint of a reinforcement
//! run, runs ROUNDS training rounds from it (exactly the rounds that
//! followed in the run) and prints the feedback per attempt (before
//! `FEEDBACK_SCALE`), averaged over those rounds: progress before and after
//! the gait divisor, the share the divisor took off, that loss split into
//! posture / slip / smoothness, the progress-weighted mean divisor, and the
//! finish bonus before and after its divisor.
//!
//! `champ CHECKPOINT...`: the champion's plain try (no randomisation) on
//! each validation course; per course and in total: finished, seconds,
//! speed (m/s, ÷ speed_ref, body lengths per second), the episode's gait
//! divisor G and its terms, effort, cost of transport, the attempt score
//! (what evolution maximises) and the discounted return from the start that
//! the reinforcement learner's value estimates (γ from the run's horizon,
//! or 10 s for an evolution run).
//!
//! Cost of transport = energy ÷ (weight × distance), with energy the
//! simulator's effort estimate (`Σ_t effort_t · P_max / TICK_HZ`, where
//! `P_max = Σ max_torque · max_speed` over driven joints; effort is the
//! motors' commanded share of full power, not a measured `τ·ω`), weight
//! `RobotSpec::mass · g` and distance the progress made along the course.
//!
//! `cargo run --release -p tobor-train --example gait_terms -- terms 3 RUN/checkpoints/gen-000100.json ...`
//! `cargo run --release -p tobor-train --example gait_terms -- champ RUN/checkpoint.json ...`

use std::path::Path;
use std::sync::atomic::AtomicBool;
use tobor_brain::Mlp;
use tobor_model::{CourseSpec, EndReason, Learner, MotorSpec};
use tobor_sim::{CourseBlueprint, Episode, EpisodeOptions, RobotBlueprint, TICK_HZ};
use tobor_train::reinforce::{FEEDBACK_SCALE, Feedback, FeedbackTerms};
use tobor_train::{Checkpoint, Trainer, episode_fitness, validation_params_at};

fn read_cp(path: &str) -> Checkpoint {
    serde_json::from_str(&std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{path}: {e}"))).unwrap()
}

fn run_dir(path: &str) -> std::path::PathBuf {
    let p = Path::new(path).parent().unwrap_or(Path::new("."));
    if p.file_name().is_some_and(|n| n == "checkpoints") {
        p.parent().unwrap().to_path_buf()
    } else {
        p.to_path_buf()
    }
}

fn library(path: &str) -> Vec<CourseSpec> {
    let p = run_dir(path).join("library.json");
    if p.exists() {
        serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap()
    } else {
        Vec::new()
    }
}

fn terms(rounds: u32, paths: &[String]) {
    println!(
        "{:>6} {:>5} | {:>6} {:>6} {:>6} {:>5} | {:>5} {:>5} {:>5} | {:>5} | {:>6} {:>6} | {:>6} {:>6} {:>6}",
        "gen", "diff", "raw", "paid", "lost", "lost%", "post%", "slip%", "smo%", "g", "finraw", "fin", "effort", "fall", "total"
    );
    for path in paths {
        let cp = read_cp(path);
        let mut t = Trainer::restore(cp, library(path)).unwrap_or_else(|e| panic!("{path}: {e}"));
        let g0 = t.generation();
        let d0 = t.difficulty();
        let cancel = AtomicBool::new(false);
        let mut sum = FeedbackTerms::default();
        for _ in 0..rounds {
            t.step(&cancel).expect("a round");
            let d = t.reinforcement_diagnostics().expect("a reinforcement run").terms;
            sum.progress += d.progress;
            sum.gait_loss += d.gait_loss;
            sum.effort += d.effort;
            sum.finish += d.finish;
            sum.fall += d.fall;
            for (a, b) in sum.gait_split.iter_mut().zip(d.gait_split) {
                *a += b;
            }
            sum.finish_raw += d.finish_raw;
            sum.raw_progress += d.raw_progress;
            sum.weighted_divisor += d.weighted_divisor;
        }
        let n = rounds as f64;
        let raw = sum.raw_progress / n;
        let lost = sum.gait_loss / n;
        let pct = |x: f64| if sum.gait_loss > 0.0 { 100.0 * x / sum.gait_loss } else { 0.0 };
        println!(
            "{:>6} {:>5.2} | {:>6.3} {:>6.3} {:>6.3} {:>5.1} | {:>5.1} {:>5.1} {:>5.1} | {:>5.3} | {:>6.3} {:>6.3} | {:>6.4} {:>6.3} {:>6.3}",
            g0,
            d0,
            raw,
            sum.progress / n,
            lost,
            if raw > 0.0 { 100.0 * lost / raw } else { 0.0 },
            pct(sum.gait_split[0]),
            pct(sum.gait_split[1]),
            pct(sum.gait_split[2]),
            if sum.raw_progress > 0.0 { sum.weighted_divisor / sum.raw_progress } else { 1.0 },
            sum.finish_raw / n,
            sum.finish / n,
            sum.effort / n,
            sum.fall / n,
            (sum.progress - sum.effort + sum.finish - sum.fall) / n,
        );
    }
}

#[derive(Default, Clone, Copy)]
struct Acc {
    n: f64,
    reached: f64,
    secs: f64,
    dist: f64,
    g: f64,
    posture: f64,
    slip: f64,
    change: f64,
    effort: f64,
    energy: f64,
    score: f64,
    ret: f64,
    ret_finish: f64,
    undisc: f64,
}

fn champ(paths: &[String]) {
    use rayon::prelude::*;
    for path in paths {
        let cp = read_cp(path);
        let robot = cp.robot().clone();
        let config = cp.config().clone();
        let scale = cp.scale();
        let brain = cp.brain();
        let (mlp, params) = Mlp::from_snapshot(&brain).unwrap();
        let rbp = RobotBlueprint::with_reference_scale(&robot, &brain.spec, scale).unwrap();
        let w = config.fitness;
        let horizon = match &config.learner {
            Learner::Reinforcement { settings } => settings.horizon_secs,
            _ => 10.0,
        };
        let gamma = (-1.0 / (horizon as f64 * TICK_HZ as f64)).exp();
        let p_max: f32 = robot
            .joints
            .iter()
            .map(|j| match j.motor {
                MotorSpec::Servo { max_torque, max_speed } | MotorSpec::Spin { max_torque, max_speed } => {
                    max_torque * max_speed
                }
                MotorSpec::Passive { .. } => 0.0,
            })
            .sum();
        let weight = robot.mass() * 9.81;
        let vref = tobor_model::speed_ref(scale);
        println!(
            "\n{path} | gen {} | {} | mass {:.1} kg | P_max {:.0} W | speed_ref {:.2} m/s | scale {:.2} m | gamma {:.5}",
            cp.generation(),
            robot.id,
            robot.mass(),
            p_max,
            vref,
            scale,
            gamma
        );
        let vp = validation_params_at(scale, &config);
        let rows: Vec<(usize, f32, Acc)> = vp
            .par_iter()
            .enumerate()
            .map(|(i, p)| {
                let spec = tobor_terrain::generate(p);
                let cbp = CourseBlueprint::new(&spec).unwrap();
                let max_secs = config.episode_secs(scale, &spec);
                let opts = EpisodeOptions {
                    seed: 0,
                    randomization: tobor_model::Randomization::NONE,
                    max_secs,
                    terminate: true,
                };
                let mut ep = Episode::new(&rbp, &cbp, &opts);
                let mut fb = Feedback::new(&ep, w, max_secs);
                let mut obs = vec![0.0; mlp.n_inputs()];
                let mut act = vec![0.0; mlp.n_outputs()];
                let mut mean = vec![0.0; mlp.n_outputs()];
                let mut scratch = mlp.scratch();
                let mut ret = 0.0f64;
                let mut ret_finish = 0.0f64;
                let mut disc = 1.0f64;
                let mut undisc = 0.0f64;
                loop {
                    ep.observe(&mut obs);
                    mlp.forward(&params, &obs, &mut mean, &mut scratch);
                    for (a, m) in act.iter_mut().zip(&mean) {
                        *a = if m.is_finite() { m.clamp(-1.0, 1.0) } else { 0.0 };
                    }
                    let before = fb.terms.finish;
                    let end = ep.step(&act);
                    let r = fb.tick(&ep, end, &mean) as f64;
                    ret += disc * r;
                    ret_finish += disc * (fb.terms.finish - before) * FEEDBACK_SCALE as f64;
                    undisc += r;
                    disc *= gamma;
                    if end.is_some() || ep.faulted() {
                        break;
                    }
                }
                let r = ep.result();
                let dist = r.progress as f64 * ep.start_goal_distance() as f64;
                let a = Acc {
                    n: 1.0,
                    reached: r.reached as u8 as f64,
                    secs: r.secs as f64,
                    dist,
                    g: w.gait_divisor(&r) as f64,
                    posture: r.posture as f64,
                    slip: r.slip as f64,
                    change: r.action_change as f64,
                    effort: r.effort as f64,
                    energy: r.effort as f64 * r.secs as f64 * p_max as f64,
                    score: episode_fitness(&r, &w, max_secs) as f64,
                    ret,
                    ret_finish,
                    undisc,
                };
                let _ = matches!(r.end, EndReason::Reached);
                (i, p.difficulty, a)
            })
            .collect();
        println!(
            "  {:<4} {:>4} {:>4} {:>6} {:>5} {:>5} {:>5} | {:>5} {:>5} {:>5} {:>5} | {:>5} {:>5} | {:>6} {:>6} {:>6} {:>6}",
            "v", "diff", "done", "secs", "m/s", "v/vr", "bl/s", "G", "post", "slip", "chg", "eff", "CoT", "score", "return", "retfin", "undisc"
        );
        let mut all = Acc::default();
        let mut fin = Acc::default();
        for (i, d, a) in &rows {
            let v = if a.secs > 0.0 { a.dist / a.secs } else { 0.0 };
            println!(
                "  v{:<3} {:>4.2} {:>4} {:>6.1} {:>5.2} {:>5.3} {:>5.2} | {:>5.3} {:>5.3} {:>5.3} {:>5.3} | {:>5.3} {:>5.2} | {:>6.3} {:>6.3} {:>6.3} {:>6.3}",
                i,
                d,
                if a.reached > 0.0 { "yes" } else { "no" },
                a.secs,
                v,
                v / vref as f64,
                v / scale as f64,
                a.g,
                a.posture,
                a.slip,
                a.change,
                a.effort,
                if a.dist > 0.0 { a.energy / (weight as f64 * a.dist) } else { 0.0 },
                a.score,
                a.ret,
                a.ret_finish,
                a.undisc
            );
            for acc in [&mut all].into_iter().chain((a.reached > 0.0).then_some(&mut fin)) {
                acc.n += 1.0;
                acc.reached += a.reached;
                acc.secs += a.secs;
                acc.dist += a.dist;
                acc.g += a.g;
                acc.posture += a.posture;
                acc.slip += a.slip;
                acc.change += a.change;
                acc.effort += a.effort;
                acc.energy += a.energy;
                acc.score += a.score;
                acc.ret += a.ret;
                acc.ret_finish += a.ret_finish;
                acc.undisc += a.undisc;
            }
        }
        for (name, a) in [("all", all), ("finished", fin)] {
            let n = a.n.max(1.0);
            let v = if a.secs > 0.0 { a.dist / a.secs } else { 0.0 };
            println!(
                "  {:<8} n {:>2} done {:>2} | secs {:>5.1} speed {:.2} m/s = {:.3} speed_ref = {:.2} bl/s | G {:.3} (posture {:.3} slip {:.3} change {:.3}) | effort {:.3} CoT {:.2} | score {:.3} return {:.3} (finish part {:.3}) undiscounted {:.3}",
                name,
                a.n,
                a.reached,
                a.secs / n,
                v,
                v / vref as f64,
                v / scale as f64,
                a.g / n,
                a.posture / n,
                a.slip / n,
                a.change / n,
                a.effort / n,
                if a.dist > 0.0 { a.energy / (weight as f64 * a.dist) } else { 0.0 },
                a.score / n,
                a.ret / n,
                a.ret_finish / n,
                a.undisc / n
            );
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("terms") => terms(args[1].parse().expect("ROUNDS"), &args[2..]),
        Some("champ") => champ(&args[1..]),
        _ => eprintln!("usage: gait_terms terms ROUNDS CHECKPOINT... | gait_terms champ CHECKPOINT..."),
    }
}
