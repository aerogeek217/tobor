//! `cargo run --release -p tobor-brain --example brain_bench`
//!
//! Times `Mlp::forward` (23→32→32→4), `Optimizer::candidate` and
//! `Optimizer::tell` (dim ≈ 2,000, population 512).

use std::hint::black_box;
use std::time::Instant;
use tobor_brain::{ElitistGa, EsConfig, GaConfig, Mlp, OpenAiEs, Optimizer};
use tobor_model::BrainSpec;

/// The straightforward implementation, for comparison: sequential dot
/// products and `f32::tanh`.
fn naive_forward(mlp: &Mlp, params: &[f32], input: &[f32], out: &mut [f32]) {
    let mut cur = input.to_vec();
    for l in 0..mlp.n_layers() {
        let (w, b) = mlp.layer_params(params, l);
        let n_in = cur.len();
        let next: Vec<f32> = (0..b.len())
            .map(|o| {
                let s: f32 = w[o * n_in..(o + 1) * n_in].iter().zip(&cur).map(|(a, x)| a * x).sum();
                (s + b[o]).tanh()
            })
            .collect();
        cur = next;
    }
    out.copy_from_slice(&cur);
}

fn time<F: FnMut()>(iters: usize, mut f: F) -> f64 {
    // Warm up, then take the best of 5 runs.
    for _ in 0..iters / 10 + 1 {
        f();
    }
    let mut best = f64::INFINITY;
    for _ in 0..5 {
        let t = Instant::now();
        for _ in 0..iters {
            f();
        }
        best = best.min(t.elapsed().as_secs_f64() / iters as f64);
    }
    best
}

fn main() {
    let spec = BrainSpec::default();
    let mlp = Mlp::new(&spec, 23, 4);
    let params = mlp.init_params(1);
    let mut scratch = mlp.scratch();
    let mut out = [0.0f32; 4];
    // A varying input so nothing is constant-folded.
    let inputs: Vec<Vec<f32>> = (0..64)
        .map(|k| (0..23).map(|i| ((i * 7 + k * 13) as f32 * 0.1).sin()).collect())
        .collect();
    println!("MLP {:?}, {} params", mlp.layer_sizes(), mlp.param_count());

    let mut k = 0;
    let t = time(2_000_000, || {
        k = (k + 1) & 63;
        mlp.forward(black_box(&params), black_box(&inputs[k]), &mut out, &mut scratch);
        black_box(&out);
    });
    println!("  forward        {:8.1} ns", t * 1e9);

    let mut acts = vec![0.0; mlp.activation_count()];
    let t = time(2_000_000, || {
        k = (k + 1) & 63;
        mlp.forward_trace(black_box(&params), black_box(&inputs[k]), &mut acts);
        black_box(&acts);
    });
    println!("  forward_trace  {:8.1} ns", t * 1e9);

    let t = time(500_000, || {
        k = (k + 1) & 63;
        naive_forward(&mlp, black_box(&params), black_box(&inputs[k]), &mut out);
        black_box(&out);
    });
    println!("  naive forward  {:8.1} ns  (sequential dot + f32::tanh + allocation; reference)", t * 1e9);

    let xs: Vec<f32> = (0..1024).map(|i| (i as f32 - 512.0) * 0.01).collect();
    let mut ys = vec![0.0f32; 1024];
    let t = time(20_000, || {
        for (y, &x) in ys.iter_mut().zip(black_box(&xs)) {
            *y = tobor_brain::mlp::tanh(x);
        }
        black_box(&ys);
    });
    println!("  fast tanh      {:8.2} ns/value", t * 1e9 / 1024.0);
    let t = time(20_000, || {
        for (y, &x) in ys.iter_mut().zip(black_box(&xs)) {
            *y = x.tanh();
        }
        black_box(&ys);
    });
    println!("  f32::tanh      {:8.2} ns/value", t * 1e9 / 1024.0);

    // Optimisers.
    let dim = mlp.param_count();
    let pop = 512;
    let mut es = OpenAiEs::new(
        params.clone(),
        EsConfig {
            population: pop,
            ..EsConfig::default()
        },
        7,
    );
    let mut cand = vec![0.0; dim];
    let t = time(20_000, || {
        es.candidate(black_box(123), &mut cand);
        black_box(&cand);
    });
    println!("\nOpenAI-ES, dim {dim}, population {pop}");
    println!("  candidate      {:8.2} us", t * 1e6);
    let fitness: Vec<f32> = (0..pop).map(|i| ((i * 7919) % 1013) as f32).collect();
    let t = time(50, || {
        es.tell(black_box(&fitness));
    });
    println!("  tell           {:8.2} ms", t * 1e3);
    println!(
        "  generation overhead (all candidates + tell): {:.1} ms single-threaded",
        (time(5_000, || {
            es.candidate(black_box(5), &mut cand);
            black_box(&cand);
        }) * pop as f64
            + t)
            * 1e3
    );

    let mut ga = ElitistGa::new(
        params.clone(),
        GaConfig {
            population: pop,
            ..GaConfig::default()
        },
        7,
    );
    let t_c = time(20_000, || {
        ga.candidate(black_box(123), &mut cand);
        black_box(&cand);
    });
    let t_t = time(50, || ga.tell(black_box(&fitness)));
    println!("\nElitist GA, dim {dim}, population {pop}");
    println!("  candidate      {:8.2} us", t_c * 1e6);
    println!("  tell           {:8.2} ms", t_t * 1e3);
}
