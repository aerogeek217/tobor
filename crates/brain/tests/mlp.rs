use tobor_brain::rng::SplitMix64;
use tobor_brain::{BrainError, Mlp, MlpPolicy, snapshot};
use tobor_model::{BrainSnapshot, BrainSpec, IoGroup, IoLabel, IoLayout};

fn spec(hidden: &[u32]) -> BrainSpec {
    BrainSpec {
        hidden: hidden.to_vec(),
        clock_hz: 1.5,
    }
}

fn layout(n_in: usize, n_out: usize) -> IoLayout {
    let l = |g, i| IoLabel {
        group: g,
        name: format!("x{i}"),
        target: None,
    };
    IoLayout {
        inputs: (0..n_in).map(|i| l(IoGroup::Core, i)).collect(),
        outputs: (0..n_out).map(|i| l(IoGroup::Motor, i)).collect(),
    }
}

fn random_vec(rng: &mut SplitMix64, n: usize, scale: f32) -> Vec<f32> {
    (0..n).map(|_| rng.next_normal() * scale).collect()
}

/// Reference forward pass in f64 with `f64::tanh`.
fn reference(mlp: &Mlp, params: &[f32], input: &[f32]) -> Vec<Vec<f64>> {
    let mut acts = vec![input.iter().map(|&v| v as f64).collect::<Vec<_>>()];
    for l in 0..mlp.n_layers() {
        let (w, b) = mlp.layer_params(params, l);
        let x = acts.last().unwrap();
        let y = (0..b.len())
            .map(|o| {
                let s: f64 = (0..x.len()).map(|i| w[o * x.len() + i] as f64 * x[i]).sum();
                (s + b[o] as f64).tanh()
            })
            .collect();
        acts.push(y);
    }
    acts
}

#[test]
fn forward_matches_hand_computation() {
    // 2 -> 2 -> 1.
    let mlp = Mlp::from_layer_sizes(&[2, 2, 1]);
    assert_eq!(mlp.param_count(), 2 * 2 + 2 + 2 + 1);
    #[rustfmt::skip]
    let params = [
        0.5, -1.0,   // W1 row 0
        0.25, 0.75,  // W1 row 1
        0.1, -0.2,   // b1
        1.0, -2.0,   // W2 row 0
        0.3,         // b2
    ];
    let x = [0.8f32, -0.4];
    let h0 = (0.5f64 * 0.8 + -1.0 * -0.4 + 0.1).tanh(); // tanh(0.9)
    let h1 = (0.25f64 * 0.8 + 0.75 * -0.4 - 0.2).tanh(); // tanh(-0.3)
    let y = (h0 - 2.0 * h1 + 0.3).tanh();
    let mut out = [0.0f32];
    mlp.forward(&params, &x, &mut out, &mut mlp.scratch());
    assert!((out[0] as f64 - y).abs() < 1e-6, "{} vs {y}", out[0]);

    let mut acts = [0.0f32; 5];
    mlp.forward_trace(&params, &x, &mut acts);
    let expect = [0.8, -0.4, h0, h1, y];
    for (a, e) in acts.iter().zip(expect) {
        assert!((*a as f64 - e).abs() < 1e-6, "{a} vs {e}");
    }
}

#[test]
fn linear_policy_without_hidden_layers() {
    let mlp = Mlp::new(&spec(&[]), 3, 2);
    assert_eq!(mlp.layer_sizes(), &[3, 2]);
    let params = [0.1, 0.2, 0.3, -0.4, 0.5, -0.6, 0.05, -0.05];
    let x = [1.0f32, -1.0, 0.5];
    let mut out = [0.0f32; 2];
    mlp.forward(&params, &x, &mut out, &mut mlp.scratch());
    let y0 = (0.1f64 - 0.2 + 0.15 + 0.05).tanh();
    let y1 = (-0.4f64 - 0.5 - 0.3 - 0.05).tanh();
    assert!((out[0] as f64 - y0).abs() < 1e-6);
    assert!((out[1] as f64 - y1).abs() < 1e-6);
}

#[test]
fn param_count_matches_brain_spec() {
    let shapes: &[(&[u32], usize, usize)] = &[
        (&[], 23, 4),
        (&[], 1, 1),
        (&[32, 32], 23, 4),
        (&[5], 7, 3),
        (&[1, 2, 3], 9, 2),
        (&[64, 16, 8, 4], 40, 12),
    ];
    for &(hidden, n_in, n_out) in shapes {
        let s = spec(hidden);
        let mlp = Mlp::new(&s, n_in, n_out);
        assert_eq!(mlp.param_count(), s.param_count(n_in, n_out), "{hidden:?}");
        assert_eq!(mlp.layer_sizes(), &s.layer_sizes(n_in, n_out)[..]);
        assert_eq!(
            mlp.activation_count(),
            n_in + n_out + hidden.iter().map(|&h| h as usize).sum::<usize>()
        );
        assert_eq!(mlp.init_params(3).len(), mlp.param_count());
    }
    // The default brain on a typical robot is about 2,000 parameters.
    assert_eq!(Mlp::new(&BrainSpec::default(), 23, 4).param_count(), 1956);
}

#[test]
fn forward_trace_agrees_exactly_with_forward() {
    let mut rng = SplitMix64::new(9);
    let shapes: &[&[usize]] = &[&[23, 32, 32, 4], &[3, 2], &[17, 5, 9, 1], &[8, 8, 8], &[1, 1, 1, 1, 1], &[40, 33, 7]];
    for &sizes in shapes {
        let mlp = Mlp::from_layer_sizes(sizes);
        let mut scratch = mlp.scratch();
        let n_out = mlp.n_outputs();
        for trial in 0..50 {
            let params = random_vec(&mut rng, mlp.param_count(), 0.5);
            let x = random_vec(&mut rng, mlp.n_inputs(), 1.5);
            let mut out = vec![0.0; n_out];
            mlp.forward(&params, &x, &mut out, &mut scratch);
            let mut acts = vec![f32::NAN; mlp.activation_count()];
            mlp.forward_trace(&params, &x, &mut acts);
            // Output block is bit-identical.
            let tail = &acts[acts.len() - n_out..];
            assert_eq!(
                tail.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "{sizes:?} trial {trial}"
            );
            // Layout: input copy, then each layer in order, matching the
            // f64 reference.
            assert_eq!(&acts[..x.len()], &x[..]);
            let reference = reference(&mlp, &params, &x);
            let flat: Vec<f64> = reference.into_iter().flatten().collect();
            assert_eq!(flat.len(), acts.len());
            for (i, (a, r)) in acts.iter().zip(&flat).enumerate() {
                assert!((*a as f64 - r).abs() < 1e-5, "{sizes:?} activation {i}: {a} vs {r}");
            }
        }
    }
}

#[test]
fn outputs_always_in_unit_range() {
    let mut rng = SplitMix64::new(4);
    let mlp = Mlp::from_layer_sizes(&[23, 32, 32, 4]);
    let mut scratch = mlp.scratch();
    let mut out = [0.0f32; 4];
    for scale in [0.01f32, 1.0, 10.0, 1000.0] {
        for _ in 0..200 {
            let params = random_vec(&mut rng, mlp.param_count(), scale);
            let x = random_vec(&mut rng, 23, scale);
            mlp.forward(&params, &x, &mut out, &mut scratch);
            assert!(out.iter().all(|v| (-1.0..=1.0).contains(v)), "{out:?}");
        }
    }
    // Pathological inputs still give finite, in-range actions.
    let params = random_vec(&mut rng, mlp.param_count(), 1.0);
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, f32::MAX] {
        let mut x = random_vec(&mut rng, 23, 1.0);
        x[5] = bad;
        mlp.forward(&params, &x, &mut out, &mut scratch);
        assert!(out.iter().all(|v| (-1.0..=1.0).contains(v)), "{bad}: {out:?}");
        let mut acts = vec![0.0; mlp.activation_count()];
        mlp.forward_trace(&params, &x, &mut acts);
        assert!(acts[23..].iter().all(|v| (-1.0..=1.0).contains(v)));
    }
}

#[test]
fn init_params_are_deterministic_and_sensible() {
    let mlp = Mlp::from_layer_sizes(&[23, 32, 32, 4]);
    let a = mlp.init_params(1);
    assert_eq!(a, mlp.init_params(1));
    assert_ne!(a, mlp.init_params(2));
    assert!(a.iter().all(|v| v.is_finite() && v.abs() < 2.0));
    for l in 0..mlp.n_layers() {
        let (w, b) = mlp.layer_params(&a, l);
        assert!(b.iter().all(|&v| v == 0.0), "biases start at zero");
        let n_in = mlp.layer_sizes()[l] as f32;
        let var = w.iter().map(|v| v * v).sum::<f32>() / w.len() as f32;
        let target = if l + 1 == mlp.n_layers() { 0.25 / n_in } else { 1.0 / n_in };
        assert!((var / target - 1.0).abs() < 0.35, "layer {l}: var {var} vs {target}");
    }
    // Initial policy is not saturated.
    let mut out = [0.0f32; 4];
    mlp.forward(&a, &[0.5; 23], &mut out, &mut mlp.scratch());
    assert!(out.iter().all(|v| v.abs() < 0.95), "{out:?}");
}

#[test]
fn policy_matches_forward_and_set_params() {
    let mut rng = SplitMix64::new(11);
    let mlp = Mlp::new(&BrainSpec::default(), 23, 4);
    let p1 = random_vec(&mut rng, mlp.param_count(), 0.3);
    let p2 = random_vec(&mut rng, mlp.param_count(), 0.3);
    let x = random_vec(&mut rng, 23, 1.0);
    let mut pol = MlpPolicy::new(&mlp, p1.clone());
    let (mut a, mut b) = ([0.0f32; 4], [0.0f32; 4]);
    pol.act(&x, &mut a);
    mlp.forward(&p1, &x, &mut b, &mut mlp.scratch());
    assert_eq!(a, b);
    pol.set_params(&p2);
    pol.act(&x, &mut a);
    mlp.forward(&p2, &x, &mut b, &mut mlp.scratch());
    assert_eq!(a, b);
    assert_eq!(pol.params(), &p2[..]);
    let mut acts = vec![0.0; mlp.activation_count()];
    pol.trace(&x, &mut acts);
    assert_eq!(&acts[acts.len() - 4..], &a[..]);
}

#[test]
fn snapshot_round_trip() {
    let s = spec(&[16, 8]);
    let lay = layout(11, 3);
    let mlp = Mlp::new(&s, 11, 3);
    let params = mlp.init_params(5);
    let snap = snapshot(&s, &lay, &params);
    assert_eq!(snap.params, params);

    let (mlp2, params2) = Mlp::from_snapshot(&snap).unwrap();
    assert_eq!(mlp2, mlp);
    assert_eq!(params2, params);

    // Through JSON, bit-exact.
    let json = serde_json::to_string(&snap).unwrap();
    let back: BrainSnapshot = serde_json::from_str(&json).unwrap();
    assert_eq!(back, snap);
    let pol = MlpPolicy::from_snapshot(&back).unwrap();
    assert_eq!(pol.params(), &params[..]);

    let mut bad = snap.clone();
    bad.params.pop();
    assert_eq!(
        Mlp::from_snapshot(&bad).unwrap_err(),
        BrainError::ParamCount {
            expected: params.len(),
            got: params.len() - 1
        }
    );
}

#[test]
#[should_panic(expected = "parameter count")]
fn snapshot_rejects_wrong_length() {
    snapshot(&spec(&[4]), &layout(2, 1), &[0.0; 3]);
}
