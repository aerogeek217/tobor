//! Step-1 measurement for sturdier scoring: how the score of saved brains
//! behaves with 1, 3, 5 and 9 evaluation tries per validation course.
//!
//! `cargo run --release -p tobor-train --example score_tries -- RUN_DIR [LAST_N] [--cost]`
//!
//! - For the newest checkpoint: courses finished every time / sometimes /
//!   never, for the first 1, 3, 5 and 9 tries (tries are nested: try t has
//!   the same seed whatever the total).
//! - Over the last LAST_N saved checkpoints (default 20): mean, standard
//!   deviation and mean absolute change between successive checkpoints of
//!   the headline (`validation_trained` share of tries) and of the
//!   all-difficulty share (×32), per number of tries.
//! - With `--cost`: seconds of one evaluation with 1/3/5/9 tries against
//!   seconds of `eval_every` training generations from the newest
//!   checkpoint, measured back to back.

use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::time::Instant;
use tobor_model::{CourseSpec, EpisodeResult};
use tobor_train::{Checkpoint, Trainer, set_score, trained_validation_indices};

const KS: [usize; 4] = [1, 3, 5, 9];

fn read<T: serde::de::DeserializeOwned>(p: &Path) -> T {
    serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap()
}

fn shares(t: &Trainer, data: &[(f32, Vec<EpisodeResult>)], k: usize) -> (f32, f32) {
    let cut: Vec<Vec<EpisodeResult>> = data.iter().map(|(_, r)| r[..k].to_vec()).collect();
    let all: Vec<&Vec<EpisodeResult>> = cut.iter().collect();
    let diffs: Vec<f32> = data.iter().map(|(d, _)| *d).collect();
    let trained: Vec<&Vec<EpisodeResult>> = if t.config().courses_per_gen == 0 {
        all.clone()
    } else {
        trained_validation_indices(&diffs, t.difficulty()).into_iter().map(|i| &cut[i]).collect()
    };
    let a = set_score(&all);
    let h = set_score(&trained);
    (h.completion, a.completion * a.n as f32)
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let run = PathBuf::from(&args[0]);
    let last_n: usize = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(20);
    let cost = args.iter().any(|a| a == "--cost");
    let lib: Vec<CourseSpec> = {
        let p = run.join("library.json");
        if p.exists() { read(&p) } else { Vec::new() }
    };
    let load = |p: &Path| {
        let mut t = Trainer::restore(read::<Checkpoint>(p), lib.clone()).unwrap();
        t.set_eval_tries(9);
        t
    };

    // Newest brain: every time / sometimes / never.
    let t = load(&run.join("checkpoint.json"));
    let data = t.validation_tries();
    print!("{} gen {} |", run.display(), t.generation());
    for k in KS {
        let (mut always, mut some, mut never) = (0, 0, 0);
        for (_, r) in &data {
            let f = r[..k].iter().filter(|x| x.reached).count();
            if f == k {
                always += 1;
            } else if f == 0 {
                never += 1;
            } else {
                some += 1;
            }
        }
        let (h, a) = shares(&t, &data, k);
        print!(" k{k}: always {always} some {some} never {never} share {a:.1} head {:.3} |", h);
    }
    println!();

    // Stability over the last saved checkpoints.
    let mut cps: Vec<PathBuf> = std::fs::read_dir(run.join("checkpoints"))
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "json"))
        .collect();
    cps.sort();
    let cps = &cps[cps.len().saturating_sub(last_n)..];
    let mut series: Vec<Vec<(f32, f32)>> = vec![Vec::new(); KS.len()];
    for p in cps {
        let t = load(p);
        let data = t.validation_tries();
        for (i, k) in KS.iter().enumerate() {
            series[i].push(shares(&t, &data, *k));
        }
    }
    for (i, k) in KS.iter().enumerate() {
        let stat = |xs: Vec<f64>| {
            let n = xs.len() as f64;
            let m = xs.iter().sum::<f64>() / n;
            let sd = (xs.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (n - 1.0).max(1.0)).sqrt();
            let mad = xs.windows(2).map(|w| (w[1] - w[0]).abs()).sum::<f64>() / (n - 1.0).max(1.0);
            (m, sd, mad)
        };
        let (hm, hsd, hmad) = stat(series[i].iter().map(|x| x.0 as f64 * 100.0).collect());
        let (am, asd, amad) = stat(series[i].iter().map(|x| x.1 as f64).collect());
        println!(
            "  k{k} over {} checkpoints: headline % mean {hm:.1} sd {hsd:.1} mean|change| {hmad:.1} | all (of 32) mean {am:.1} sd {asd:.2} mean|change| {amad:.2}",
            cps.len()
        );
    }

    if cost {
        let mut t = load(&run.join("checkpoint.json"));
        let mut eval_secs = Vec::new();
        for k in KS {
            t.set_eval_tries(k as u32);
            let s = Instant::now();
            let _ = t.evaluate();
            eval_secs.push(s.elapsed().as_secs_f64());
        }
        let every = t.config().eval_every;
        let mut u = load(&run.join("checkpoint.json"));
        let s = Instant::now();
        let c = AtomicBool::new(false);
        for _ in 0..every {
            u.step(&c);
        }
        let train = s.elapsed().as_secs_f64();
        print!("  cost: {every} generations {train:.1}s |");
        for (k, e) in KS.iter().zip(&eval_secs) {
            print!(" eval k{k} {e:.1}s = {:.0}%", 100.0 * e / train);
        }
        println!();
    }
}
