//! Regression guard: courses of static terrain only must stay exactly as they
//! were before the moving kinds (platform, seesaw, loose) existed.
//!
//! Training runs on static terrain (the default feature set) must not change,
//! so for every feature set without a moving kind the generator's output is
//! pinned here: a hash of each course's JSON and of its obstacle list over a
//! grid of seeds, difficulties, scales and lengths, one hash per feature set.
//! The golden values were computed from the generator as it was before the
//! moving kinds were added. Never update them to make this test pass: a
//! difference means static training courses changed.

use tobor_model::{GenParams, TerrainFeature as F};
use tobor_terrain::{Tuning, generate, generate_layout};

const SEEDS: u32 = 40;
const DIFFICULTIES: [f32; 8] = [0.0, 0.1, 0.25, 0.4, 0.55, 0.7, 0.85, 1.0];
const SCALES: [f32; 5] = [0.1, 0.5, 1.0, 1.55, 10.0];
const LENGTHS: [f32; 3] = [3.0, 15.0, 60.0];

/// FNV-1a, 64 bit.
fn fnv(h: &mut u64, bytes: &[u8]) {
    for &b in bytes {
        *h ^= b as u64;
        *h = h.wrapping_mul(0x0100_0000_01b3);
    }
}

fn feature_sets() -> Vec<(&'static str, Vec<F>)> {
    vec![
        ("static", F::STATIC.to_vec()),
        ("none", vec![]),
        ("flat", vec![F::Flat]),
        ("slope", vec![F::Slope]),
        ("rough", vec![F::Rough]),
        ("step", vec![F::Step]),
        ("stairs", vec![F::Stairs]),
        ("gap", vec![F::Gap]),
        ("hurdle", vec![F::Hurdle]),
        ("gap+hurdle+step", vec![F::Gap, F::Hurdle, F::Step]),
        ("slope+rough+stairs", vec![F::Flat, F::Slope, F::Rough, F::Stairs]),
        // Order and duplicates are irrelevant.
        ("static reversed twice", {
            let mut v = F::STATIC.to_vec();
            v.reverse();
            v.extend(F::STATIC);
            v
        }),
    ]
}

fn hash_set(features: &[F]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for seed in 0..SEEDS {
        for &d in &DIFFICULTIES {
            for &s in &SCALES {
                for &len in &LENGTHS {
                    let p = GenParams { seed: seed * 7919 + 3, difficulty: d, scale: s, length: len * s, features: features.to_vec() };
                    let c = generate(&p);
                    fnv(&mut h, serde_json::to_string(&c).unwrap().as_bytes());
                    let l = generate_layout(&p, &Tuning::default());
                    assert_eq!(l.course, c);
                    for o in &l.obstacles {
                        fnv(&mut h, format!("{:?}", o.feature).as_bytes());
                        for v in [o.x_start, o.x_end, o.intensity, o.size, o.rise] {
                            fnv(&mut h, &v.to_bits().to_le_bytes());
                        }
                    }
                    fnv(&mut h, &(l.obstacles.len() as u32).to_le_bytes());
                }
            }
        }
    }
    h
}

#[test]
fn static_terrain_is_unchanged() {
    let mut bad = Vec::new();
    for ((name, features), &(gname, golden)) in feature_sets().iter().zip(GOLDEN.iter()) {
        assert_eq!(*name, gname);
        let h = hash_set(features);
        println!("(\"{name}\", {h:#018x}),");
        if h != golden {
            bad.push(*name);
        }
    }
    assert_eq!(feature_sets().len(), GOLDEN.len());
    assert!(bad.is_empty(), "static courses changed for feature sets {bad:?}");
}

const GOLDEN: [(&str, u64); 12] = [
    ("static", 0x76d87603e1236c7f),
    ("none", 0x7680263352590d17),
    ("flat", 0x7680263352590d17),
    ("slope", 0x196f767a439b5197),
    ("rough", 0x4d6d9ea7746e344f),
    ("step", 0xec7bdca294f3c36d),
    ("stairs", 0x188ac28edd86b6ce),
    ("gap", 0xab55adf05a3805f1),
    ("hurdle", 0x87e839905e593f2c),
    ("gap+hurdle+step", 0x0640eebd15a47c9f),
    ("slope+rough+stairs", 0x1502f435474b38a9),
    ("static reversed twice", 0x76d87603e1236c7f),
];
