#![allow(dead_code)]

use tobor_brain::Optimizer;

/// Evaluates every candidate of the current generation on worker threads
/// (exercising `candidate`'s `&self`, any-thread contract) and returns the
/// fitnesses in candidate order.
pub fn evaluate<O: Optimizer + ?Sized, F: Fn(&[f32]) -> f32 + Sync>(opt: &O, f: &F) -> Vec<f32> {
    let p = opt.population();
    let dim = opt.dim();
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).min(16);
    let mut fitness = vec![0.0f32; p];
    let chunk = p.div_ceil(threads);
    std::thread::scope(|s| {
        for (c, out) in fitness.chunks_mut(chunk).enumerate() {
            s.spawn(move || {
                let mut x = vec![0.0f32; dim];
                for (j, o) in out.iter_mut().enumerate() {
                    opt.candidate(c * chunk + j, &mut x);
                    *o = f(&x);
                }
            });
        }
    });
    fitness
}

/// Runs `gens` generations maximising `f`; returns `f(mean)` after each.
pub fn run<O: Optimizer + ?Sized, F: Fn(&[f32]) -> f32 + Sync>(opt: &mut O, f: &F, gens: u32) -> Vec<f32> {
    (0..gens)
        .map(|_| {
            let fit = evaluate(&*opt, f);
            opt.tell(&fit);
            f(opt.mean())
        })
        .collect()
}

pub fn sphere(x: &[f32]) -> f32 {
    x.iter().map(|v| v * v).sum()
}

/// Axis-aligned ellipsoid with condition number `cond`.
pub fn ellipsoid(x: &[f32], cond: f32) -> f32 {
    let n = x.len();
    x.iter()
        .enumerate()
        .map(|(i, v)| cond.powf(i as f32 / (n - 1).max(1) as f32) * v * v)
        .sum()
}

pub fn rosenbrock(x: &[f32]) -> f32 {
    x.windows(2)
        .map(|w| 100.0 * (w[1] - w[0] * w[0]).powi(2) + (1.0 - w[0]).powi(2))
        .sum()
}
