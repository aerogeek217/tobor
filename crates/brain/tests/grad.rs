//! Gradient learning: finite-difference checks of the backward pass and of
//! the Gaussian policy, Adam, and the PPO update.

use std::sync::atomic::AtomicBool;
use tobor_brain::rng::{SplitMix64, fill_normal};
use tobor_brain::*;

fn random_vec(seed: u64, n: usize, scale: f32) -> Vec<f32> {
    let mut v = vec![0.0; n];
    fill_normal(seed, 0, &mut v);
    v.iter_mut().for_each(|x| *x *= scale);
    v
}

/// L = Σ_o c_o · y_o for fixed random c, so ∂L/∂y = c.
fn loss(mlp: &Mlp, p: &[f32], x: &[f32], c: &[f32], kind: OutputKind) -> f64 {
    let mut acts = vec![0.0; mlp.activation_count()];
    mlp.forward_trace_kind(p, x, &mut acts, kind);
    let out = &acts[acts.len() - mlp.n_outputs()..];
    out.iter().zip(c).map(|(y, c)| (*y as f64) * (*c as f64)).sum()
}

fn check_backward(sizes: &[usize], kind: OutputKind, seed: u64) {
    let mlp = Mlp::from_layer_sizes(sizes);
    let p = mlp.init_params_scaled(seed, 1.0);
    // Non-zero biases too.
    let mut p = p;
    for (i, v) in p.iter_mut().enumerate() {
        *v += 0.05 * ((i as f32) * 0.7).sin();
    }
    let x = random_vec(seed + 1, mlp.n_inputs(), 0.8);
    let c = random_vec(seed + 2, mlp.n_outputs(), 1.0);
    let mut acts = vec![0.0; mlp.activation_count()];
    mlp.forward_trace_kind(&p, &x, &mut acts, kind);
    let mut grad = vec![0.0; mlp.param_count()];
    let mut s = mlp.grad_scratch();
    mlp.backward(&p, &acts, &c, kind, &mut grad, &mut s);
    let h = 1e-3f32;
    let mut worst = 0.0f64;
    for j in 0..p.len() {
        let mut a = p.clone();
        a[j] += h;
        let mut b = p.clone();
        b[j] -= h;
        let fd = (loss(&mlp, &a, &x, &c, kind) - loss(&mlp, &b, &x, &c, kind)) / (2.0 * h as f64);
        let err = (fd - grad[j] as f64).abs() / (1e-2 + fd.abs().max(grad[j].abs() as f64));
        worst = worst.max(err);
    }
    assert!(worst < 2e-2, "{sizes:?} {kind:?}: worst relative error {worst}");
    // Backward adds into the gradient.
    let mut twice = grad.clone();
    mlp.backward(&p, &acts, &c, kind, &mut twice, &mut s);
    for (t, g) in twice.iter().zip(&grad) {
        assert!((t - 2.0 * g).abs() <= 1e-6 * g.abs().max(1.0));
    }
}

#[test]
fn backward_matches_finite_differences() {
    check_backward(&[5, 7, 6, 3], OutputKind::Tanh, 11);
    check_backward(&[5, 7, 6, 3], OutputKind::Linear, 12);
    check_backward(&[9, 4], OutputKind::Tanh, 13);
    check_backward(&[4, 16, 1], OutputKind::Linear, 14);
    check_backward(&[20, 32, 32, 6], OutputKind::Tanh, 15);
}

#[test]
fn block_net_matches_the_reference_forward_and_backward() {
    for (sizes, kind) in [
        (vec![30usize, 32, 32, 6], OutputKind::Tanh),
        (vec![30, 64, 64, 1], OutputKind::Linear),
        (vec![5, 3], OutputKind::Tanh),
        (vec![9, 13, 2], OutputKind::Linear),
    ] {
        let mlp = Mlp::from_layer_sizes(&sizes);
        let p = mlp.init_params_scaled(4, 1.0);
        let n_out = mlp.n_outputs();
        let mut net = BlockNet::new(&mlp, kind);
        net.load(&mlp, &p);
        for count in [BLOCK, 3] {
            let xs: Vec<Vec<f32>> = (0..count).map(|b| random_vec(100 + b as u64, mlp.n_inputs(), 0.7)).collect();
            let refs: Vec<&[f32]> = xs.iter().map(|x| x.as_slice()).collect();
            let mut d = vec![0.0f32; BLOCK * n_out];
            for b in 0..count {
                d[b * n_out..(b + 1) * n_out].copy_from_slice(&random_vec(200 + b as u64, n_out, 1.0));
            }
            net.load(&mlp, &p);
            net.forward(&refs);
            net.backward(&d);
            let mut fast = vec![0.0f32; mlp.param_count()];
            net.add_grad_to(&mlp, &mut fast);
            let mut slow = vec![0.0f32; mlp.param_count()];
            let mut acts = vec![0.0; mlp.activation_count()];
            let mut s = mlp.grad_scratch();
            for b in 0..count {
                mlp.forward_trace_kind(&p, &xs[b], &mut acts, kind);
                let out = &acts[acts.len() - n_out..];
                for (u, v) in out.iter().zip(net.output(b)) {
                    assert!((u - v).abs() < 1e-5, "{sizes:?} output {u} vs {v}");
                }
                mlp.backward(&p, &acts, &d[b * n_out..(b + 1) * n_out], kind, &mut slow, &mut s);
            }
            for (f, g) in fast.iter().zip(&slow) {
                assert!((f - g).abs() < 1e-4 * g.abs().max(1.0), "{sizes:?} gradient {f} vs {g}");
            }
        }
    }
}

#[test]
fn linear_output_shares_the_hidden_layers() {
    let mlp = Mlp::from_layer_sizes(&[6, 8, 3]);
    let p = mlp.init_params(3);
    let x = random_vec(4, 6, 1.0);
    let mut a = vec![0.0; mlp.activation_count()];
    let mut b = vec![0.0; mlp.activation_count()];
    mlp.forward_trace(&p, &x, &mut a);
    mlp.forward_trace_linear(&p, &x, &mut b);
    assert_eq!(a[..14], b[..14]);
    for (ya, yb) in a[14..].iter().zip(&b[14..]) {
        assert!((ya - tobor_brain::mlp::tanh(*yb)).abs() < 1e-6);
    }
}

#[test]
fn gaussian_log_prob_and_its_gradient() {
    let mean = [0.3f32, -0.5, 0.0];
    let ls = [-1.0f32, -0.3, 0.2];
    let a = [0.1f32, -0.2, 0.9];
    // Against the closed form of a normal density.
    let mut direct = 0.0f64;
    for j in 0..3 {
        let s = (ls[j] as f64).exp();
        let z = (a[j] - mean[j]) as f64 / s;
        direct += (-0.5 * z * z).exp().ln() - s.ln() - 0.5 * (2.0 * std::f64::consts::PI).ln();
    }
    let lp = gaussian::log_prob(&mean, &ls, &a);
    assert!((lp as f64 - direct).abs() < 1e-5, "{lp} vs {direct}");
    let mut dm = [0.0; 3];
    let mut dl = [0.0; 3];
    assert_eq!(gaussian::log_prob_grad(&mean, &ls, &a, &mut dm, &mut dl), lp);
    let h = 1e-3f32;
    for j in 0..3 {
        let mut m1 = mean;
        m1[j] += h;
        let mut m2 = mean;
        m2[j] -= h;
        let fd = (gaussian::log_prob(&m1, &ls, &a) - gaussian::log_prob(&m2, &ls, &a)) / (2.0 * h);
        assert!((fd - dm[j]).abs() < 2e-2 * dm[j].abs().max(1.0), "mean {j}: {fd} vs {}", dm[j]);
        let mut l1 = ls;
        l1[j] += h;
        let mut l2 = ls;
        l2[j] -= h;
        let fd = (gaussian::log_prob(&mean, &l1, &a) - gaussian::log_prob(&mean, &l2, &a)) / (2.0 * h);
        assert!((fd - dl[j]).abs() < 2e-2 * dl[j].abs().max(1.0), "log_std {j}: {fd} vs {}", dl[j]);
    }
    let e = gaussian::entropy(&ls);
    let expect: f32 = ls.iter().map(|s| s + 0.5 * (1.0 + (2.0 * std::f32::consts::PI).ln())).sum();
    assert!((e - expect).abs() < 1e-5);
    let mut out = [0.0; 3];
    gaussian::sample(&mean, &ls, &[1.0, 0.0, -2.0], &mut out);
    assert!((out[0] - (0.3 + (-1.0f32).exp())).abs() < 1e-6);
    assert_eq!(out[1], -0.5);
}

#[test]
fn adam_minimises_a_quadratic() {
    let target = [1.0f32, -2.0, 0.5];
    let mut p = vec![0.0f32; 3];
    let mut adam = Adam::new(3);
    for _ in 0..2000 {
        let g: Vec<f32> = p.iter().zip(&target).map(|(x, t)| 2.0 * (x - t)).collect();
        adam.step(&mut p, &g, 0.01);
    }
    for (x, t) in p.iter().zip(&target) {
        assert!((x - t).abs() < 1e-2, "{p:?}");
    }
    assert_eq!(adam.t, 2000);
    assert!(adam.is_valid(3));
    assert!(!adam.is_valid(4));
}

fn ppo(threads_hint: usize) -> Ppo {
    let _ = threads_hint;
    Ppo {
        policy: Mlp::from_layer_sizes(&[3, 8, 2]),
        value: Mlp::from_layer_sizes(&[3, 8, 1]),
        config: PpoConfig {
            learning_rate: 3e-3,
            clip: 0.2,
            epochs: 4,
            minibatch: 300,
            max_grad_norm: 0.5,
            entropy_coef: 0.0,
            min_log_std: -3.0,
            max_log_std: 0.5,
            target_kl: None,
            desired_kl: None,
        },
    }
}

/// A contextual bandit: observation `x`, best action `(x₀, −x₁)` within
/// [−0.8, 0.8]; feedback `−|a − best|²`. Returns (obs, actions, logp, adv,
/// returns) for `n` samples drawn from the current policy, and the mean
/// feedback.
#[allow(clippy::type_complexity)]
fn bandit_batch(p: &Ppo, s: &PpoState, n: usize, seed: u64) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, f32) {
    let mut rng = SplitMix64::new(seed);
    let (mut obs, mut act, mut lp, mut adv, mut ret) = (vec![], vec![], vec![], vec![], vec![]);
    let mut acts = vec![0.0; p.policy.activation_count()];
    let mut vs = p.value_scratch();
    let mut total = 0.0f64;
    for i in 0..n {
        let x = [rng.next_f32() * 1.6 - 0.8, rng.next_f32() * 1.6 - 0.8, 1.0];
        p.policy.forward_trace(&s.policy, &x, &mut acts);
        let mean = acts[acts.len() - 2..].to_vec();
        let mut noise = [0.0; 2];
        fill_normal(seed ^ 0xABCD, 2 * i, &mut noise);
        let mut a = [0.0; 2];
        gaussian::sample(&mean, &s.log_std, &noise, &mut a);
        let r = -((a[0] - x[0]).powi(2) + (a[1] + x[1]).powi(2));
        total += r as f64;
        let v = p.value_of(&s.value, &x, &mut vs);
        obs.extend_from_slice(&x);
        act.extend_from_slice(&a);
        lp.push(gaussian::log_prob(&mean, &s.log_std, &a));
        adv.push(r - v);
        ret.push(r);
    }
    (obs, act, lp, adv, ret, (total / n as f64) as f32)
}

fn bandit_run(p: &Ppo, rounds: usize) -> (PpoState, Vec<f32>) {
    let pol = p.policy.init_params(1);
    let val = p.value.init_params_scaled(2, 0.1);
    let mut s = p.init_state(pol, val, 0.5, 77);
    let mut scores = Vec::new();
    for r in 0..rounds {
        let (o, a, l, adv, ret, score) = bandit_batch(p, &s, 1200, r as u64 + 100);
        scores.push(score);
        let b = Batch {
            obs: &o,
            actions: &a,
            log_probs: &l,
            advantages: &adv,
            returns: &ret,
        };
        let st = p.update(&mut s, &b, &AtomicBool::new(false)).unwrap();
        assert!(st.grad_steps == 16, "{st:?}");
        assert!(st.approx_kl.is_finite() && st.value_loss.is_finite());
    }
    (s, scores)
}

#[test]
fn ppo_learns_a_contextual_bandit() {
    let p = ppo(0);
    let (s, scores) = bandit_run(&p, 60);
    let first = scores[..5].iter().sum::<f32>() / 5.0;
    let last = scores[55..].iter().sum::<f32>() / 5.0;
    assert!(last > first * 0.3 && last > -0.15, "first {first} last {last}");
    // The spread shrank once the mean was good.
    assert!(s.log_std.iter().all(|&l| l < 0.5f32.ln()), "{:?}", s.log_std);
    assert_eq!(s.updates, 60);
    assert!(s.validate(&p.policy, &p.value).is_ok());
}

#[test]
fn ppo_update_is_the_same_on_any_number_of_threads() {
    let p = ppo(0);
    let run = |threads: usize| {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
        pool.install(|| bandit_run(&p, 3).0)
    };
    let a = run(1);
    assert_eq!(a, run(3));
    assert_eq!(a, run(8));
    // And the state survives JSON exactly.
    let json = serde_json::to_string(&a).unwrap();
    let back: PpoState = serde_json::from_str(&json).unwrap();
    assert_eq!(back, a);
}

#[test]
fn a_cancelled_update_changes_nothing_and_kl_can_stop_it_early() {
    let mut p = ppo(0);
    let pol = p.policy.init_params(1);
    let val = p.value.init_params_scaled(2, 0.1);
    let mut s = p.init_state(pol, val, 0.5, 5);
    let (o, a, l, adv, ret, _) = bandit_batch(&p, &s, 900, 9);
    let b = Batch {
        obs: &o,
        actions: &a,
        log_probs: &l,
        advantages: &adv,
        returns: &ret,
    };
    let before = s.clone();
    assert!(p.update(&mut s, &b, &AtomicBool::new(true)).is_none());
    assert_eq!(s, before);
    p.config.target_kl = Some(1e-9);
    p.config.learning_rate = 0.05;
    let st = p.update(&mut s, &b, &AtomicBool::new(false)).unwrap();
    assert!(st.stopped_early);
    // The first minibatch still sees the old policy (ratios 1 up to
    // rounding), so the update stops after the first or second step.
    assert!((1..=2).contains(&st.grad_steps), "{st:?}");
    // Spreads stay inside their bounds.
    p.config.target_kl = None;
    p.config.min_log_std = -0.7;
    p.config.max_log_std = -0.69;
    p.update(&mut s, &b, &AtomicBool::new(false)).unwrap();
    assert!(s.log_std.iter().all(|&x| (-0.7..=-0.69).contains(&x)));
}
