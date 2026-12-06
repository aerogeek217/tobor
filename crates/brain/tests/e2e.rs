//! End-to-end numeric sanity: OpenAI-ES training an `Mlp` (through
//! `MlpPolicy`, as the trainer will) on small tasks.

mod common;

use common::evaluate;
use tobor_brain::*;

fn train(mlp: &Mlp, pop: usize, gens: u32, fitness: &(dyn Fn(&mut MlpPolicy) -> f32 + Sync)) -> (f32, f32) {
    let init = mlp.init_params(1);
    let f0 = fitness(&mut MlpPolicy::new(mlp, init.clone()));
    let cfg = EsConfig {
        population: pop,
        sigma: 0.1,
        learning_rate: 0.03,
        weight_decay: 0.0,
        ..EsConfig::default()
    };
    let mut es = OpenAiEs::new(init, cfg, 7);
    let f = |p: &[f32]| fitness(&mut MlpPolicy::new(mlp, p.to_vec()));
    for _ in 0..gens {
        let fit = evaluate(&es, &f);
        es.tell(&fit);
    }
    (f0, f(es.mean()))
}

#[test]
fn es_fits_a_regression_target() {
    // y = 0.8·sin(2x) on [-2, 2] with a 1 → 16 → 1 tanh network.
    let xs: Vec<f32> = (0..41).map(|i| -2.0 + i as f32 * 0.1).collect();
    let mse = |pol: &mut MlpPolicy| {
        let mut y = [0.0f32];
        xs.iter()
            .map(|&x| {
                pol.act(&[x], &mut y);
                (y[0] - 0.8 * (2.0 * x).sin()).powi(2)
            })
            .sum::<f32>()
            / xs.len() as f32
    };
    let mlp = Mlp::from_layer_sizes(&[1, 16, 1]);
    let (f0, f1) = train(&mlp, 128, 400, &|p| -mse(p));
    println!("regression MSE {} -> {}", -f0, -f1);
    assert!(-f0 > 0.1, "task should not start solved");
    assert!(-f1 < 0.01, "MSE after training: {}", -f1);
}

#[test]
fn es_learns_to_steer_a_point_mass() {
    // Drive a 1-D point mass (force-controlled, light damping) to a goal and
    // hold it there, from eight fixed start conditions. Observation is
    // (goal − position, velocity); the action is the force.
    let starts: Vec<(f32, f32)> = (0..8)
        .map(|i| {
            let g = -1.0 + 2.0 * i as f32 / 7.0;
            (g, if i % 2 == 0 { 0.3 } else { -0.3 })
        })
        .collect();
    let cost = |pol: &mut MlpPolicy| {
        let dt = 0.05;
        let mut total = 0.0;
        let mut a = [0.0f32];
        for &(goal, v0) in &starts {
            let (mut p, mut v) = (0.0f32, v0);
            for t in 0..100 {
                pol.act(&[goal - p, v], &mut a);
                v += (2.0 * a[0] - 0.1 * v) * dt;
                p += v * dt;
                if t >= 50 {
                    total += (goal - p).abs();
                }
            }
        }
        total / (starts.len() * 50) as f32
    };
    let mlp = Mlp::from_layer_sizes(&[2, 8, 1]);
    let (f0, f1) = train(&mlp, 64, 150, &|p| -cost(p));
    println!("control mean |error| {} -> {}", -f0, -f1);
    assert!(-f0 > 0.3, "task should not start solved");
    assert!(-f1 < 0.05, "mean |error| after training: {}", -f1);
}
