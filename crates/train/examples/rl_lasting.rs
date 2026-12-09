//! Diagnostic: do nudges that last in time get copies of a champion over
//! the obstacles it fails at, where white-noise nudges do not?
//!
//! For each checkpoint, on every validation course of difficulty ≥ MIN_D the
//! champion fails, runs N copies with nudges of each form, at the run's
//! learned spread times each factor:
//! - `white`: fresh independent noise every tick (what training uses);
//! - `hold T`: one noise vector held for T seconds, then redrawn;
//! - `ar T`: first-order autoregressive noise with time constant T
//!   (`ε_t = a·ε_{t−1} + √(1−a²)·η_t`, `a = exp(−1/(T·60))`, unit variance).
//!
//! Prints, per form and factor: copies finishing (summed over the courses),
//! courses with at least 3 of N finishing, and the mean over courses of how
//! much further than the champion the best copy got (progress). Also prints
//! how much of each form's nudge reaches the motor target through the 50 ms
//! command lag (std of the lagged nudge ÷ std of the nudge).
//!
//! `cargo run --release -p tobor-train --example rl_lasting -- N MIN_D CHECKPOINT...`

use rayon::prelude::*;
use tobor_brain::Mlp;
use tobor_brain::rng::{derive_key, fill_normal};
use tobor_model::{EpisodeResult, Randomization};
use tobor_sim::{CourseBlueprint, Episode, EpisodeOptions, RobotBlueprint, TICK_HZ};
use tobor_train::{Checkpoint, validation_params};

#[derive(Clone, Copy, Debug)]
enum Form {
    White,
    Hold(f32),
    Ar(f32),
}

impl Form {
    fn name(&self) -> String {
        match self {
            Form::White => "white".into(),
            Form::Hold(t) => format!("hold {t}"),
            Form::Ar(t) => format!("ar {t}"),
        }
    }
}

/// Unit-variance noise per output, one tick at a time.
struct Noise {
    form: Form,
    key: u64,
    eps: Vec<f32>,
    fresh: Vec<f32>,
    t: usize,
}

impl Noise {
    fn new(form: Form, key: u64, n: usize) -> Noise {
        Noise {
            form,
            key,
            eps: vec![0.0; n],
            fresh: vec![0.0; n],
            t: 0,
        }
    }

    fn next(&mut self) -> &[f32] {
        let n = self.eps.len();
        fill_normal(self.key, self.t * n, &mut self.fresh);
        match self.form {
            Form::White => self.eps.copy_from_slice(&self.fresh),
            Form::Hold(secs) => {
                let k = ((secs * TICK_HZ).round() as usize).max(1);
                if self.t.is_multiple_of(k) {
                    self.eps.copy_from_slice(&self.fresh);
                }
            }
            Form::Ar(secs) => {
                let a = (-1.0 / (secs * TICK_HZ)).exp();
                let b = (1.0 - a * a).sqrt();
                if self.t == 0 {
                    self.eps.copy_from_slice(&self.fresh);
                } else {
                    for (e, f) in self.eps.iter_mut().zip(&self.fresh) {
                        *e = a * *e + b * f;
                    }
                }
            }
        }
        self.t += 1;
        &self.eps
    }
}

/// std of the motor target's response to the nudge ÷ std of the nudge, for
/// the simulator's command lag (`1 − exp(−1 / (60 · 0.05))` per tick).
fn lag_gain(form: Form) -> f32 {
    let alpha = 1.0 - (-1.0f64 / (TICK_HZ as f64 * tobor_sim::MOTOR_RESPONSE_SECS as f64)).exp();
    let mut nz = Noise::new(form, derive_key(&[99]), 1);
    let (mut y, mut s_in, mut s_out) = (0.0f64, 0.0f64, 0.0f64);
    let n = 400_000;
    for i in 0..n {
        let e = nz.next()[0] as f64;
        y += alpha * (e - y);
        if i > 1000 {
            s_in += e * e;
            s_out += y * y;
        }
    }
    (s_out / s_in).sqrt() as f32
}

fn run(
    robot: &RobotBlueprint,
    course: &CourseBlueprint,
    mlp: &Mlp,
    params: &[f32],
    spread: Option<(&[f32], Form, u64)>,
    max_secs: f32,
) -> EpisodeResult {
    let opts = EpisodeOptions {
        seed: 0,
        randomization: Randomization::NONE,
        max_secs,
        terminate: true,
    };
    let mut ep = Episode::new(robot, course, &opts);
    let mut obs = vec![0.0; mlp.n_inputs()];
    let mut act = vec![0.0; mlp.n_outputs()];
    let mut scratch = mlp.scratch();
    let mut noise = spread.map(|(_, f, k)| Noise::new(f, k, mlp.n_outputs()));
    loop {
        ep.observe(&mut obs);
        mlp.forward(params, &obs, &mut act, &mut scratch);
        if let (Some(nz), Some((s, _, _))) = (noise.as_mut(), spread) {
            for ((a, e), s) in act.iter_mut().zip(nz.next()).zip(s) {
                *a = (*a + s * e).clamp(-1.0, 1.0);
            }
        }
        if ep.step(&act).is_some() {
            return ep.result();
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let n: usize = args[0].parse().unwrap();
    let min_d: f32 = args[1].parse().unwrap();
    let forms = [
        Form::White,
        Form::Hold(0.1),
        Form::Hold(0.25),
        Form::Hold(0.5),
        Form::Hold(1.0),
        Form::Ar(0.1),
        Form::Ar(0.25),
        Form::Ar(0.5),
        Form::Ar(1.0),
    ];
    let factors = [1.0f32, 2.0, 4.0];
    println!("share of the nudge reaching the motor target through the command lag:");
    for f in forms {
        println!("  {:<9} {:.2}", f.name(), lag_gain(f));
    }
    // (form, factor) → (finished, courses with ≥ 3, sum of best extra progress), and course count.
    let mut tot = vec![vec![(0usize, 0usize, 0.0f64); factors.len()]; forms.len()];
    let mut n_courses = 0usize;
    for path in &args[2..] {
        let cp: Checkpoint = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
        let spread = cp.nudges().expect("a reinforcement checkpoint");
        let brain = cp.brain();
        let (mlp, params) = Mlp::from_snapshot(&brain).unwrap();
        let robot = cp.robot().clone();
        let config = cp.config().clone();
        let rbp = RobotBlueprint::new(&robot, &brain.spec).unwrap();
        for (ci, p) in validation_params(&robot, &config).iter().enumerate() {
            if p.difficulty < min_d {
                continue;
            }
            let spec = tobor_terrain::generate(p);
            let cbp = CourseBlueprint::new(&spec).unwrap();
            let max_secs = config.episode_secs(robot.scale(), &spec);
            let champ = run(&rbp, &cbp, &mlp, &params, None, max_secs);
            if champ.reached {
                continue;
            }
            n_courses += 1;
            let mut line = format!("{path:.40} v{ci:<2} d {:.2} champ {:.2} |", p.difficulty, champ.progress);
            for (fi, form) in forms.iter().enumerate() {
                for (ki, k) in factors.iter().enumerate() {
                    let s: Vec<f32> = spread.iter().map(|x| x * k).collect();
                    let rs: Vec<EpisodeResult> = (0..n)
                        .into_par_iter()
                        .map(|r| {
                            let key = derive_key(&[0x1A57, ci as u64, fi as u64, ki as u64, r as u64]);
                            run(&rbp, &cbp, &mlp, &params, Some((&s, *form, key)), max_secs)
                        })
                        .collect();
                    let done = rs.iter().filter(|r| r.reached).count();
                    let best = rs.iter().map(|r| r.progress).fold(0.0f32, f32::max);
                    let t = &mut tot[fi][ki];
                    t.0 += done;
                    t.1 += (done >= 3) as usize;
                    t.2 += (best - champ.progress).max(0.0) as f64;
                    if *k == 1.0 || *k == 4.0 {
                        line += &format!(" {}x{k}:{done}", form.name());
                    }
                }
            }
            println!("{line}");
        }
    }
    println!("\n{n_courses} failed courses, {n} copies each");
    println!("form       factor  finished  courses>=3  mean best extra progress");
    for (fi, form) in forms.iter().enumerate() {
        for (ki, k) in factors.iter().enumerate() {
            let (d, c3, ex) = tot[fi][ki];
            println!(
                "{:<10} x{:<5} {:>8}  {:>10}  {:.3}",
                form.name(),
                k,
                d,
                c3,
                ex / n_courses.max(1) as f64
            );
        }
    }
}
