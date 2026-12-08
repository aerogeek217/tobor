//! Times one PPO update on a Walker-sized batch:
//! `cargo run --release -p tobor-brain --example ppo_bench [ticks] [threads]`.

use std::sync::atomic::AtomicBool;
use std::time::Instant;
use tobor_brain::rng::fill_normal;
use tobor_brain::*;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let n: usize = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(100_000);
    let threads: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(0);
    let (n_in, n_out) = (30, 6);
    let ppo = Ppo {
        policy: Mlp::from_layer_sizes(&[n_in, 32, 32, n_out]),
        value: Mlp::from_layer_sizes(&[n_in, 64, 64, 1]),
        config: PpoConfig {
            learning_rate: 3e-4,
            clip: 0.2,
            epochs: 1,
            minibatch: 4096,
            max_grad_norm: 0.5,
            entropy_coef: 0.0,
            min_log_std: -3.0,
            max_log_std: 0.0,
            target_kl: None,
            desired_kl: None,
        },
    };
    let mut s = ppo.init_state(ppo.policy.init_params(1), ppo.value.init_params_scaled(2, 0.1), 0.5, 3);
    let mut obs = vec![0.0; n * n_in];
    fill_normal(1, 0, &mut obs);
    let mut act = vec![0.0; n * n_out];
    fill_normal(2, 0, &mut act);
    let mut adv = vec![0.0; n];
    fill_normal(3, 0, &mut adv);
    let ret = adv.clone();
    let lp = vec![-5.0; n];
    let b = Batch {
        obs: &obs,
        actions: &act,
        log_probs: &lp,
        advantages: &adv,
        returns: &ret,
    };
    // The kernels alone, one thread.
    for (mlp, kind, params) in [
        (&ppo.policy, OutputKind::Tanh, &s.policy),
        (&ppo.value, OutputKind::Linear, &s.value),
    ] {
        let mut net = BlockNet::new(mlp, kind);
        net.load(mlp, params);
        let d = vec![0.1f32; BLOCK * mlp.n_outputs()];
        let t = Instant::now();
        let mut fwd = 0.0;
        for blk in 0..n / BLOCK {
            let inputs: Vec<&[f32]> = (0..BLOCK).map(|b| &obs[(blk * BLOCK + b) * n_in..(blk * BLOCK + b + 1) * n_in]).collect();
            let t1 = Instant::now();
            net.forward(&inputs);
            fwd += t1.elapsed().as_secs_f64();
            net.backward(&d);
        }
        let secs = t.elapsed().as_secs_f64();
        println!(
            "{:?}: {:.2} µs per tick (forward {:.2})",
            mlp.layer_sizes(),
            secs * 1e6 / n as f64,
            fwd * 1e6 / n as f64
        );
    }
    let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
    pool.install(|| {
        for _ in 0..3 {
            let t = Instant::now();
            ppo.update(&mut s, &b, &AtomicBool::new(false)).unwrap();
            let secs = t.elapsed().as_secs_f64();
            println!(
                "{n} ticks, 1 epoch, {} threads: {:.3} s = {:.2} µs per tick-thread",
                rayon::current_num_threads(),
                secs,
                secs * 1e6 * rayon::current_num_threads() as f64 / n as f64
            );
        }
    });
}
