mod common;

use common::*;
use tobor_brain::*;
use tobor_model::TrainConfig;

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn cfg(population: usize) -> EsConfig {
    EsConfig {
        population,
        sigma: 0.05,
        learning_rate: 0.02,
        weight_decay: 0.0,
        ..EsConfig::default()
    }
}

/// Runs a convergence experiment from x0 = 1 and returns f(mean) / f(x0).
fn converge(dim: usize, pop: usize, gens: u32, f: &(dyn Fn(&[f32]) -> f32 + Sync)) -> f32 {
    let x0 = vec![1.0f32; dim];
    let f0 = f(&x0);
    let mut es = OpenAiEs::new(x0, cfg(pop), 1);
    let trace = run(&mut es, &|x| -f(x), gens);
    assert!(es.mean().iter().all(|v| v.is_finite()));
    let rel = -trace.last().unwrap() / f0;
    println!("dim {dim}, population {pop}, {gens} generations: f/f0 = {rel:.3e}");
    rel
}

// ---------------------------------------------------------------------------
// Convergence (σ = 0.05, lr = 0.02, no weight decay, x0 = 1, seed 1).
// Thresholds have roughly 10× margin over the values measured on the
// development machine.
// ---------------------------------------------------------------------------

#[test]
fn converges_on_sphere_dim_100() {
    // Measured: 4.5e-6 after 150 generations.
    let rel = converge(100, 256, 150, &sphere);
    assert!(rel < 1e-4, "sphere-100: f/f0 = {rel}");
}

#[test]
fn converges_on_ill_conditioned_ellipsoid_dim_100() {
    // Condition number 1e3. Measured: 6.7e-5 after 300 generations.
    let rel = converge(100, 256, 300, &|x| ellipsoid(x, 1e3));
    assert!(rel < 1e-3, "ellipsoid-100: f/f0 = {rel}");
}

#[test]
fn converges_on_sphere_dim_2000() {
    let rel = converge(2000, 512, 200, &sphere);
    assert!(rel < 2e-2, "sphere-2000: f/f0 = {rel}");
}

#[test]
fn converges_on_ill_conditioned_ellipsoid_dim_2000() {
    let rel = converge(2000, 512, 250, &|x| ellipsoid(x, 1e3));
    assert!(rel < 2e-2, "ellipsoid-2000: f/f0 = {rel}");
}

// ---------------------------------------------------------------------------
// Sampling
// ---------------------------------------------------------------------------

#[test]
fn antithetic_pairs_are_symmetric_about_the_mean() {
    let dim = 300;
    let mean: Vec<f32> = (0..dim).map(|i| (i as f32 * 0.1).sin()).collect();
    let es = OpenAiEs::new(mean.clone(), EsConfig { population: 16, sigma: 0.1, ..cfg(16) }, 3);
    let mut plus = vec![0.0; dim];
    let mut minus = vec![0.0; dim];
    let mut all = Vec::new();
    for k in 0..8 {
        es.candidate(2 * k, &mut plus);
        es.candidate(2 * k + 1, &mut minus);
        let mut sq = 0.0;
        for j in 0..dim {
            let dp = plus[j] - mean[j];
            let dm = minus[j] - mean[j];
            assert!((dp + dm).abs() < 1e-6, "pair {k} dim {j}: {dp} vs {dm}");
            sq += (dp / 0.1) * (dp / 0.1);
            all.push(dp / 0.1);
        }
        // ε has unit variance per coordinate.
        let var = sq / dim as f32;
        assert!((0.75..1.25).contains(&var), "pair {k}: var {var}");
    }
    // Different pairs use different noise.
    es.candidate(0, &mut plus);
    es.candidate(2, &mut minus);
    assert_ne!(plus, minus);
    let m = all.iter().sum::<f32>() / all.len() as f32;
    assert!(m.abs() < 0.05, "noise mean {m}");
}

#[test]
fn candidate_is_pure_and_order_independent() {
    let dim = 257;
    let mut es = OpenAiEs::new(vec![0.3; dim], cfg(64), 5);
    // Advance a couple of generations so state is non-trivial.
    for _ in 0..2 {
        let fit = evaluate(&es, &|x: &[f32]| -sphere(x));
        es.tell(&fit);
    }
    let before = es.save();
    let forward: Vec<Vec<f32>> = (0..64)
        .map(|i| {
            let mut v = vec![0.0; dim];
            es.candidate(i, &mut v);
            v
        })
        .collect();
    // Reverse order, repeated, and from many threads at once.
    for i in (0..64).rev() {
        let mut v = vec![1.0; dim];
        es.candidate(i, &mut v);
        es.candidate(i, &mut v);
        assert_eq!(bits(&v), bits(&forward[i]));
    }
    std::thread::scope(|s| {
        for t in 0..8 {
            let (es, forward) = (&es, &forward);
            s.spawn(move || {
                let mut v = vec![0.0; dim];
                for i in (t..64).step_by(8) {
                    es.candidate(63 - i, &mut v);
                    assert_eq!(bits(&v), bits(&forward[63 - i]));
                }
            });
        }
    });
    assert_eq!(es.save(), before, "candidate must not change state");
}

// ---------------------------------------------------------------------------
// Fitness handling
// ---------------------------------------------------------------------------

#[test]
fn invariant_to_monotonic_fitness_transforms() {
    let dim = 50;
    let gens = 25;
    let transforms: [fn(f64) -> f64; 4] = [
        |f| f,
        |f| 1000.0 * f - 3.0,
        |f| (f / 50.0).exp(),
        |f| f * f * f,
    ];
    let mut trajectories = Vec::new();
    for g in transforms {
        let mut es = OpenAiEs::new(vec![1.0; dim], cfg(32), 8);
        let mut traj = Vec::new();
        for _ in 0..gens {
            let fit = evaluate(&es, &|x: &[f32]| g(-(sphere(x) as f64)) as f32);
            es.tell(&fit);
            traj.push(bits(es.mean()));
        }
        trajectories.push(traj);
    }
    for t in &trajectories[1..] {
        assert_eq!(t, &trajectories[0]);
    }
}

#[test]
fn non_finite_fitness_counts_as_worst() {
    let dim = 40;
    let bad = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY];
    let mut with_nan = OpenAiEs::new(vec![1.0; dim], cfg(32), 2);
    let mut with_worst = with_nan.clone();
    for g in 0..30 {
        let fit = evaluate(&with_nan, &|x: &[f32]| -sphere(x));
        // Same candidates either get a non-finite value, or a finite value
        // below everything else (ties among them in both cases).
        let mut a = fit.clone();
        let mut b = fit.clone();
        for (n, i) in [3usize, 4, 17, 30].into_iter().enumerate() {
            a[(i + g) % 32] = bad[(n + g) % 3];
            b[(i + g) % 32] = -1e30;
        }
        with_nan.tell(&a);
        with_worst.tell(&b);
        assert_eq!(with_nan.last_step().non_finite, 4);
        assert!(with_nan.mean().iter().all(|v| v.is_finite()));
        assert_eq!(bits(with_nan.mean()), bits(with_worst.mean()), "generation {g}");
    }
    // A generation where every fitness is NaN carries no signal: with no
    // momentum yet and no weight decay, the mean does not move at all.
    let mut es = OpenAiEs::new(vec![0.5; dim], cfg(32), 2);
    es.tell(&[f32::NAN; 32]);
    assert_eq!(es.mean(), &[0.5; 40][..]);
    assert_eq!(es.generation(), 1);
}

#[test]
fn all_equal_fitness_gives_zero_gradient() {
    let mut es = OpenAiEs::new(vec![0.5; 10], cfg(8), 2);
    es.tell(&[3.0; 8]);
    assert_eq!(es.last_step().grad_norm, 0.0);
    assert_eq!(es.mean(), &[0.5; 10][..]);
}

#[test]
fn weight_decay_shrinks_the_mean_in_both_modes() {
    for mode in [WeightDecay::Coupled, WeightDecay::Decoupled] {
        let c = EsConfig {
            weight_decay: 0.1,
            weight_decay_mode: mode,
            ..cfg(8)
        };
        let mut es = OpenAiEs::new(vec![1.0, -2.0, 0.5], c, 1);
        for _ in 0..20 {
            es.tell(&[0.0; 8]); // no fitness signal: only decay acts
        }
        let m = es.mean();
        assert!(m[0] < 1.0 && m[0] > 0.0, "{mode:?}: {m:?}");
        assert!(m[1] > -2.0 && m[1] < 0.0, "{mode:?}: {m:?}");
    }
}

#[test]
fn annealing_follows_the_schedule() {
    let c = EsConfig {
        sigma_decay: 0.5,
        sigma_min: 0.01,
        learning_rate_decay: 0.9,
        ..cfg(8)
    };
    let mut es = OpenAiEs::new(vec![0.0; 4], c, 1);
    es.tell(&[1., 2., 3., 4., 5., 6., 7., 8.]);
    assert_eq!(es.sigma(), 0.025);
    assert!((es.learning_rate() - 0.018).abs() < 1e-9);
    for _ in 0..10 {
        es.tell(&[0.0; 8]);
    }
    assert_eq!(es.sigma(), 0.01);
}

// ---------------------------------------------------------------------------
// Determinism and checkpointing
// ---------------------------------------------------------------------------

fn trajectory(seed: u64, gens: u32) -> (Vec<Vec<u32>>, OptimizerState) {
    let mut es = OpenAiEs::new(vec![1.0; 64], cfg(32), seed);
    let mut out = Vec::new();
    for _ in 0..gens {
        let fit = evaluate(&es, &|x: &[f32]| -ellipsoid(x, 100.0));
        es.tell(&fit);
        out.push(bits(es.mean()));
    }
    (out, es.save())
}

#[test]
fn same_seed_same_trajectory() {
    let (a, sa) = trajectory(42, 20);
    let (b, sb) = trajectory(42, 20);
    assert_eq!(a, b);
    assert_eq!(sa, sb);
}

#[test]
fn different_seeds_differ() {
    let (a, _) = trajectory(1, 5);
    let (b, _) = trajectory(2, 5);
    assert_ne!(a[0], b[0]);
    let e1 = OpenAiEs::new(vec![0.0; 16], cfg(8), 1);
    let e2 = OpenAiEs::new(vec![0.0; 16], cfg(8), 2);
    let (mut c1, mut c2) = (vec![0.0; 16], vec![0.0; 16]);
    e1.candidate(0, &mut c1);
    e2.candidate(0, &mut c2);
    assert_ne!(c1, c2);
    // Successive generations also use fresh noise.
    let mut e3 = e1.clone();
    e3.tell(&[0.0; 8]);
    let mut c3 = vec![0.0; 16];
    e3.candidate(0, &mut c3);
    assert_ne!(c1, c3);
}

fn step<O: Optimizer + ?Sized>(opt: &mut O) {
    let fit = evaluate(&*opt, &|x: &[f32]| -ellipsoid(x, 100.0));
    opt.tell(&fit);
}

#[test]
fn save_restore_continue_is_bit_identical() {
    let c = EsConfig {
        weight_decay: 0.005,
        sigma_decay: 0.99,
        learning_rate_decay: 0.995,
        ..cfg(32)
    };
    let mut straight = OpenAiEs::new(vec![1.0; 100], c.clone(), 77);
    let mut first = OpenAiEs::new(vec![1.0; 100], c, 77);
    for _ in 0..10 {
        step(&mut straight);
        step(&mut first);
    }
    let json = serde_json::to_string(&first.save()).unwrap();
    assert!(json.contains("\"type\":\"open_ai_es\""));
    drop(first);
    let state: OptimizerState = serde_json::from_str(&json).unwrap();
    let mut resumed = OpenAiEs::restore(state.clone()).unwrap();
    let mut boxed = restore_optimizer(state).unwrap();
    assert_eq!(resumed.save(), straight.save());
    for _ in 0..10 {
        step(&mut straight);
        step(&mut resumed);
        step(boxed.as_mut());
    }
    assert_eq!(resumed.save(), straight.save());
    assert_eq!(boxed.save(), straight.save());
    assert_eq!(resumed.generation(), 20);
}

#[test]
fn retune_takes_new_values_and_keeps_what_was_learned() {
    let mut es = OpenAiEs::new(vec![1.0; 16], cfg(8), 3);
    for _ in 0..5 {
        step(&mut es);
    }
    let OptimizerState::OpenAiEs(before) = es.save() else { unreachable!() };
    es.retune(12, 0.1, 0.01, 0.003).unwrap();
    let OptimizerState::OpenAiEs(after) = es.save() else { unreachable!() };
    assert_eq!(es.population(), 12);
    assert_eq!((after.sigma, after.learning_rate), (0.1, 0.01));
    assert_eq!(after.config.weight_decay, 0.003);
    assert_eq!(after.config.adam_beta1, before.config.adam_beta1);
    // Nothing learned is reset.
    assert_eq!(after.mean, before.mean);
    assert_eq!(after.adam_m, before.adam_m);
    assert_eq!(after.adam_v, before.adam_v);
    assert_eq!((after.adam_t, after.generation), (before.adam_t, before.generation));
    // The next generation has the new population, and its first pairs are
    // the pairs any population draws at that generation.
    let mut other = OpenAiEs::restore_state(before.clone()).unwrap();
    let (mut a, mut b) = (vec![0.0; 16], vec![0.0; 16]);
    es.noise(5, &mut a);
    other.noise(5, &mut b);
    assert_eq!(bits(&a), bits(&b));
    let fit = evaluate(&es, &|x: &[f32]| -ellipsoid(x, 100.0));
    assert_eq!(fit.len(), 12);
    es.tell(&fit);
    assert_eq!(es.generation(), before.generation + 1);
    // Saved and restored with the new values, it goes on identically.
    let mut resumed = OpenAiEs::restore(es.save()).unwrap();
    step(&mut es);
    step(&mut resumed);
    assert_eq!(es.save(), resumed.save());
    // An unchanged σ keeps its current value; an invalid change is refused
    // with nothing changed.
    other.retune(8, 0.05, 0.02, 0.0).unwrap();
    assert_eq!(other.save(), OptimizerState::OpenAiEs(before.clone()));
    assert!(other.retune(7, 0.05, 0.02, 0.0).is_err());
    assert_eq!(other.save(), OptimizerState::OpenAiEs(before));
}

#[test]
fn restore_rejects_bad_state() {
    let es = OpenAiEs::new(vec![1.0; 8], cfg(8), 1);
    let OptimizerState::OpenAiEs(mut s) = es.save() else { unreachable!() };
    s.adam_v.pop();
    assert!(matches!(OpenAiEs::restore_state(s.clone()), Err(BrainError::CorruptState(_))));
    s.adam_v.push(f32::NAN);
    assert!(matches!(OpenAiEs::restore_state(s.clone()), Err(BrainError::CorruptState(_))));
    s.adam_v[7] = 0.0;
    s.config.population = 7;
    assert!(matches!(OpenAiEs::restore_state(s), Err(BrainError::InvalidConfig(_))));
    let ga = ElitistGa::new(vec![0.0; 3], GaConfig::default(), 1);
    assert!(matches!(OpenAiEs::restore(ga.save()), Err(BrainError::WrongOptimizer { .. })));
}

#[test]
fn config_from_train_config() {
    let t = TrainConfig::default();
    let c = EsConfig::from(&t);
    assert_eq!(c.population, t.population as usize);
    assert_eq!(c.sigma, t.sigma);
    assert_eq!(c.learning_rate, t.learning_rate);
    assert_eq!(c.weight_decay, t.weight_decay);
    assert!(c.validate().is_ok());
    assert!(EsConfig { population: 7, ..c.clone() }.validate().is_err());
    assert!(EsConfig { sigma: 0.0, ..c.clone() }.validate().is_err());
    // Missing fields deserialise to defaults.
    let partial: EsConfig = serde_json::from_str(r#"{"population": 64, "sigma": 0.1}"#).unwrap();
    assert_eq!(partial.population, 64);
    assert_eq!(partial.learning_rate, EsConfig::default().learning_rate);
}

#[test]
#[should_panic(expected = "invalid EsConfig")]
fn odd_population_panics() {
    OpenAiEs::new(vec![0.0; 4], cfg(5), 1);
}

// ---------------------------------------------------------------------------
// The alternative optimiser behind the same trait
// ---------------------------------------------------------------------------

#[test]
fn elitist_ga_improves_and_checkpoints() {
    let make = || -> Box<dyn Optimizer> {
        Box::new(ElitistGa::new(
            vec![1.0; 20],
            GaConfig {
                population: 64,
                sigma: 0.05,
                elites: 8,
            },
            3,
        ))
    };
    let mut ga = make();
    let f0 = ellipsoid(ga.mean(), 100.0);
    let mut c0 = vec![0.0; 20];
    ga.candidate(0, &mut c0);
    assert_eq!(&c0[..], ga.mean(), "candidate 0 is the champion");
    let mut last = f0;
    for _ in 0..100 {
        step(ga.as_mut());
        let f = ellipsoid(ga.mean(), 100.0);
        // Elitism with a deterministic objective: the champion never gets worse.
        assert!(f <= last, "{f} > {last}");
        last = f;
    }
    assert!(ellipsoid(ga.mean(), 100.0) < 0.2 * f0, "{} vs {f0}", ellipsoid(ga.mean(), 100.0));

    // Save/restore through JSON continues identically.
    let mut straight = make();
    for _ in 0..5 {
        step(straight.as_mut());
    }
    let json = serde_json::to_string(&straight.save()).unwrap();
    let mut resumed = restore_optimizer(serde_json::from_str(&json).unwrap()).unwrap();
    for _ in 0..5 {
        step(straight.as_mut());
        step(resumed.as_mut());
    }
    assert_eq!(resumed.save(), straight.save());
}
