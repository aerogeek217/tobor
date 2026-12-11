//! Diagnostic (step 4, reliability): on the standard test's courses, what
//! separates a passing try from a failing one?
//!
//! `cargo run --release -p tobor-train --example try_draws -- CHECKPOINT [TRIES] [SCALE]`
//!
//! SCALE (default 1) multiplies every amount of `EVAL_VARIATION` for the
//! varied tries (a sensitivity check: 0.1 = a tenth of the test's
//! perturbation, same seeds); with SCALE ≠ 1 `STD5` is no longer the
//! standard test.
//!
//! Runs the checkpoint's champion on all 32 standard courses for TRIES tries
//! each (default 24). Try 0 is the plain try (no randomisation, as in the
//! standard test); try `t ≥ 1` runs under `EVAL_VARIATION` with the
//! standard test's seed for try `t`, so tries 0–4 are exactly the standard
//! test's five and further tries extend the same sequence.
//!
//! Prints:
//! - `STD5`: the standard test recomputed from tries 0–4 (it must equal
//!   `tobor-train score`), and the same counts over all TRIES;
//! - one line per course that is neither finished at every try nor at none
//!   (over all tries): pass rate, the plain try's result, the standard
//!   test's five;
//! - `DRAW`: over those courses' varied tries, the drawn values of passing
//!   against failing tries: the mean friction multiplier of the feet (the
//!   parts carrying contact sensors), of all parts, the mean and the lowest
//!   motor-strength multiplier, each as the pass-minus-fail difference of
//!   the means after centring every course on its own mean (so a course's
//!   pass rate does not mix in), and the within-course correlation with
//!   passing. Sensor noise is drawn per tick and input and has no single
//!   value per try.
//!
//! The drawn friction values are recomputed with the simulator's own
//! sequence (checked against the motor multipliers the episode reports).

use rayon::prelude::*;
use tobor_brain::Mlp;
use tobor_model::{EVAL_VARIATION, Randomization, SensorSpec};
use tobor_sim::{CourseBlueprint, Episode, EpisodeOptions, RobotBlueprint};
use tobor_train::{Checkpoint, TryCourse, benchmark_params, eval_try_options, seeds};

// The simulator's randomisation stream (crates/sim, episode.rs and rng.rs).
const RAND_STREAM: u64 = 0x5EED_0F7A_B1E5;
fn mix64(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}
struct Sm(u64);
impl Sm {
    fn signed(&mut self) -> f32 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let bits = mix64(self.0);
        let u = (bits >> 40) as f32 * (1.0 / (1u64 << 24) as f32);
        2.0 * u - 1.0
    }
}

struct TryOut {
    reached: bool,
    feet_friction: f32,
    all_friction: f32,
    motor_mean: f32,
    motor_min: f32,
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let path = &args[0];
    let tries: u32 = args.get(1).map(|s| s.parse().unwrap()).unwrap_or(24).max(5);
    let k_var: f32 = args.get(2).map(|s| s.parse().unwrap()).unwrap_or(1.0);
    let cp: Checkpoint = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let robot = cp.robot().clone();
    let config = cp.config().clone();
    let scale = cp.scale();
    let brain = cp.brain();
    let (mlp, params) = Mlp::from_snapshot(&brain).unwrap();
    let rbp = RobotBlueprint::with_reference_scale(&robot, &brain.spec, scale).unwrap();
    let feet: Vec<usize> = robot
        .sensors
        .iter()
        .filter_map(|s| match *s {
            SensorSpec::Contact { part, .. } => Some(robot.part_index(part).unwrap()),
            _ => None,
        })
        .collect();
    let bps: Vec<CourseBlueprint> = benchmark_params(scale)
        .iter()
        .map(|p| CourseBlueprint::new(&tobor_terrain::generate(p)).unwrap())
        .collect();
    let n = bps.len();
    let t = tries as usize;
    let outs: Vec<TryOut> = (0..n * t)
        .into_par_iter()
        .map(|k| {
            let (i, tr) = (k / t, (k % t) as u32);
            let bp = &bps[i];
            let mut opts = if tr < 5 {
                eval_try_options(&config, scale, bp, TryCourse::Benchmark(i as u32), tr)
            } else {
                let o = eval_try_options(&config, scale, bp, TryCourse::Benchmark(i as u32), 1);
                EpisodeOptions {
                    seed: seeds::fixed_eval_try_seed(i as u32, tr),
                    ..o
                }
            };
            if tr > 0 && k_var != 1.0 {
                opts.randomization = Randomization {
                    motor_strength: EVAL_VARIATION.motor_strength * k_var,
                    friction: EVAL_VARIATION.friction * k_var,
                    sensor_noise: EVAL_VARIATION.sensor_noise * k_var,
                };
            }
            // Recompute the draws as the simulator does.
            let rz: Randomization = opts.randomization;
            let mut rng = Sm(mix64(opts.seed ^ RAND_STREAM));
            let fr: Vec<f32> = if rz.friction > 0.0 {
                robot.parts.iter().map(|_| 1.0 + rz.friction * rng.signed()).collect()
            } else {
                vec![1.0; robot.parts.len()]
            };
            let mut ep = Episode::new(&rbp, bp, &opts);
            let ms: Vec<f32> = ep
                .motor_strength_scales()
                .iter()
                .copied()
                .filter(|_| true)
                .collect();
            if rz.motor_strength > 0.0 {
                // The motor draws follow the friction draws in the same stream.
                let motors: Vec<f32> = ms.iter().filter(|&&m| m != 1.0).copied().collect();
                let mine: Vec<f32> = (0..motors.len()).map(|_| 1.0 + rz.motor_strength * rng.signed()).collect();
                assert!(
                    motors.iter().zip(&mine).all(|(a, b)| (a - b).abs() < 1e-6),
                    "draw sequence differs from the simulator's"
                );
            }
            let mut obs = vec![0.0; mlp.n_inputs()];
            let mut act = vec![0.0; mlp.n_outputs()];
            let mut scratch = mlp.scratch();
            loop {
                ep.observe(&mut obs);
                mlp.forward(&params, &obs, &mut act, &mut scratch);
                for a in act.iter_mut() {
                    *a = if a.is_finite() { a.clamp(-1.0, 1.0) } else { 0.0 };
                }
                if ep.step(&act).is_some() {
                    break;
                }
            }
            let active: Vec<f32> = ms.iter().filter(|&&m| m != 1.0 || rz.motor_strength == 0.0).copied().collect();
            let active = if active.is_empty() { vec![1.0] } else { active };
            TryOut {
                reached: ep.result().reached,
                feet_friction: feet.iter().map(|&f| fr[f]).sum::<f32>() / feet.len().max(1) as f32,
                all_friction: fr.iter().sum::<f32>() / fr.len() as f32,
                motor_mean: active.iter().sum::<f32>() / active.len() as f32,
                motor_min: active.iter().copied().fold(f32::INFINITY, f32::min),
            }
        })
        .collect();
    let course = |i: usize| &outs[i * t..(i + 1) * t];
    let counts = |k: usize| {
        let mut share = 0.0;
        let (mut always, mut ever) = (0, 0);
        for i in 0..n {
            let p = course(i)[..k].iter().filter(|o| o.reached).count();
            share += p as f32 / k as f32;
            always += (p == k) as u32;
            ever += (p > 0) as u32;
        }
        (share, always, ever)
    };
    let (s5, a5, e5) = counts(5);
    let (sa, aa, ea) = counts(t);
    println!(
        "STD5 {s5:.1}/{n} always {a5} ever {e5} sometimes {} | over {t} tries: {sa:.1}/{n} always {aa} ever {ea} sometimes {}",
        e5 - a5,
        ea - aa
    );
    // Within-course centred comparison over the varied tries of the
    // "sometimes" courses (over all tries).
    let names = ["feet friction", "all friction", "motor mean", "motor min"];
    let val = |o: &TryOut, j: usize| match j {
        0 => o.feet_friction,
        1 => o.all_friction,
        2 => o.motor_mean,
        _ => o.motor_min,
    };
    let mut rows: Vec<(bool, [f32; 4])> = Vec::new();
    let mut n_some = 0;
    for i in 0..n {
        let c = course(i);
        let p = c.iter().filter(|o| o.reached).count();
        if p == 0 || p == t {
            continue;
        }
        n_some += 1;
        let five: String = c[..5].iter().map(|o| if o.reached { '+' } else { '-' }).collect();
        println!(
            "  course {i:<2} pass {p:>2}/{t} = {:>3.0}% | plain try {} | standard five {five}",
            100.0 * p as f32 / t as f32,
            if c[0].reached { "passes" } else { "fails" }
        );
        let varied = &c[1..];
        let mut mean = [0.0f32; 4];
        for o in varied {
            for (j, m) in mean.iter_mut().enumerate() {
                *m += val(o, j) / varied.len() as f32;
            }
        }
        for o in varied {
            let mut v = [0.0f32; 4];
            for j in 0..4 {
                v[j] = val(o, j) - mean[j];
            }
            rows.push((o.reached, v));
        }
    }
    let plain_fail_some = (0..n)
        .filter(|&i| {
            let c = course(i);
            let p = c.iter().filter(|o| o.reached).count();
            p > 0 && p < t && !c[0].reached
        })
        .count();
    println!("PLAIN on the {n_some} sometimes courses: passes {}, fails {plain_fail_some}", n_some - plain_fail_some);
    let np = rows.iter().filter(|r| r.0).count() as f32;
    let nf = rows.len() as f32 - np;
    for j in 0..4 {
        let mp = rows.iter().filter(|r| r.0).map(|r| r.1[j]).sum::<f32>() / np.max(1.0);
        let mf = rows.iter().filter(|r| !r.0).map(|r| r.1[j]).sum::<f32>() / nf.max(1.0);
        // Point-biserial correlation of the centred value with passing.
        let all: Vec<(f32, f32)> = rows.iter().map(|r| (r.1[j], r.0 as u8 as f32)).collect();
        let m = all.len() as f32;
        let (mx, my) = (all.iter().map(|a| a.0).sum::<f32>() / m, all.iter().map(|a| a.1).sum::<f32>() / m);
        let cov = all.iter().map(|a| (a.0 - mx) * (a.1 - my)).sum::<f32>() / m;
        let sx = (all.iter().map(|a| (a.0 - mx).powi(2)).sum::<f32>() / m).sqrt();
        let sy = (all.iter().map(|a| (a.1 - my).powi(2)).sum::<f32>() / m).sqrt();
        let r = if sx > 0.0 && sy > 0.0 { cov / (sx * sy) } else { f32::NAN };
        println!(
            "DRAW {:<13} pass − fail {:+.4} (spread ±{:.2}) | r = {:+.2} over {} varied tries ({} pass, {} fail)",
            names[j],
            mp - mf,
            match j {
                0 | 1 => EVAL_VARIATION.friction * k_var,
                _ => EVAL_VARIATION.motor_strength * k_var,
            },
            r,
            rows.len(),
            np,
            nf
        );
    }
}
