//! Determinism and robustness against garbage input.

mod common;
use common::*;
use rayon::prelude::*;
use std::sync::Arc;
use tobor_model::RobotSpec;
use tobor_physics::*;

#[test]
fn repeated_runs_are_bit_identical() {
    for name in all_robot_names() {
        let spec = robot(&name);
        let rig = Rig::new(&spec, &course("rolling-hills"));
        let first = trajectory_hash(&rig, 1, 360);
        for _ in 0..2 {
            assert_eq!(first, trajectory_hash(&rig, 1, 360), "{name}");
        }
        // Rebuilding the prototype and terrain changes nothing.
        let rig2 = Rig::new(&spec, &course("rolling-hills"));
        assert_eq!(first, trajectory_hash(&rig2, 1, 360), "{name}");
        // A different seed does change the trajectory.
        assert_ne!(first, trajectory_hash(&rig, 2, 360), "{name}");
    }
}

#[test]
fn hundreds_of_mixed_worlds_in_parallel_match_serial_runs() {
    let names = all_robot_names();
    let courses = ["flat-run", "ledges", "rolling-hills", "westward"];
    let rigs: Vec<Vec<Rig>> = names
        .iter()
        .map(|n| courses.iter().map(|c| Rig::new(&robot(n), &course(c))).collect())
        .collect();
    let jobs: Vec<(usize, usize, u64)> =
        (0..400u64).map(|i| ((i as usize) % names.len(), (i as usize / 3) % courses.len(), i)).collect();
    let run = |&(r, c, seed): &(usize, usize, u64)| trajectory_hash(&rigs[r][c], seed, 240);
    let serial: Vec<u64> = jobs.iter().map(run).collect();
    for pass in 0..3 {
        let mut order: Vec<usize> = (0..jobs.len()).collect();
        if pass == 1 {
            order.reverse();
        }
        if pass == 2 {
            order.sort_by_key(|&i| (i * 7919) % jobs.len());
        }
        let par: Vec<(usize, u64)> = order.par_iter().map(|&i| (i, run(&jobs[i]))).collect();
        for (i, h) in par {
            assert_eq!(serial[i], h, "job {i} differs in pass {pass}");
        }
    }
}

#[test]
fn interleaved_worlds_on_one_thread_do_not_interfere() {
    let spec = robot("biped");
    let rig = Rig::new(&spec, &course("ledges"));
    let alone = trajectory_hash(&rig, 9, 300);
    let mut ws: Vec<World> = (0..5).map(|_| rig.world()).collect();
    let mut pols: Vec<RandomPolicy> = (0..5).map(|k| RandomPolicy::new(if k == 2 { 9 } else { k }, 5)).collect();
    let mut act = vec![0.0; rig.n_out()];
    let mut tf = vec![0.0f32; 3 * spec.parts.len()];
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for _ in 0..300 {
        for k in 0..5 {
            pols[k].act(&mut act);
            tick(&mut ws[k], &spec, &act);
            if k == 2 {
                ws[k].write_transforms(&mut tf);
                for &x in tf.iter().chain(std::iter::once(&(ws[k].touching_mask() as f32))) {
                    h ^= x.to_bits() as u64;
                    h = h.wrapping_mul(0x100_0000_01b3);
                }
                for j in 0..ws[k].joint_count() {
                    h ^= ws[k].joint_angle(j).to_bits() as u64;
                    h = h.wrapping_mul(0x100_0000_01b3);
                }
            }
        }
    }
    assert_eq!(alone, h);
}

#[test]
fn nan_and_infinite_commands_count_as_zero() {
    let spec = robot("biped");
    let rig = Rig::new(&spec, &course("flat-run"));
    let mut a = rig.world();
    let mut z = rig.world();
    for _ in 0..60 {
        for j in 0..4 {
            let base = spec::motor_for_action(&spec.joints[j], 0.0, 1.0);
            let Motor::Servo { gain, max_speed, max_torque, .. } = base else { panic!() };
            a.set_motor(
                j,
                Motor::Servo {
                    target: f32::NAN,
                    gain,
                    max_speed,
                    max_torque,
                },
            );
            z.set_motor(j, base);
        }
        a.step(DT);
        z.step(DT);
    }
    assert_eq!(a.body_center(0), z.body_center(0));
    // Garbage everywhere: torques, speeds, gains, frictions, dt.
    let mut g = rig.world();
    let mut s = 1u64;
    let mut rnd = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        match s % 7 {
            0 => f32::NAN,
            1 => f32::INFINITY,
            2 => f32::NEG_INFINITY,
            3 => 1e30,
            4 => -1e30,
            5 => 0.0,
            _ => (s >> 40) as f32 / 1e5 - 80.0,
        }
    };
    for _ in 0..300 {
        for j in 0..4 {
            let m = match (rnd().abs() as u64) % 4 {
                0 => Motor::Off,
                1 => Motor::Velocity {
                    speed: rnd(),
                    max_torque: rnd(),
                },
                2 => Motor::Servo {
                    target: rnd(),
                    gain: rnd(),
                    max_speed: rnd(),
                    max_torque: rnd(),
                },
                _ => Motor::Spin {
                    speed: rnd(),
                    gain: rnd(),
                    window: rnd(),
                    max_speed: rnd(),
                    max_torque: rnd(),
                },
            };
            g.set_motor(j, m);
        }
        g.set_body_friction(2, rnd());
        g.step(DT);
        g.step(rnd()); // garbage dt is ignored unless positive and finite
        assert!(g.is_finite());
        for i in 0..g.body_count() {
            assert!(g.linear_velocity(i).length() <= 100.0 * 1.001);
        }
    }
}

#[test]
fn extreme_specs_do_not_panic_or_produce_nans() {
    // Maximal torque and speed on tiny, light parts next to a 200 kg beam.
    let spec: RobotSpec = serde_json::from_str(
        r#"{
        "id": "x", "name": "x", "core": 1,
        "parts": [
          { "id": 1, "shape": { "type": "circle", "center": { "x": 0.0, "y": 0.2 }, "radius": 0.02 }, "density": 1, "friction": 4, "fragile": false },
          { "id": 2, "shape": { "type": "capsule", "a": { "x": 0.0, "y": 0.2 }, "b": { "x": 5.0, "y": 0.2 }, "radius": 0.01 }, "density": 2000, "friction": 0, "fragile": false },
          { "id": 3, "shape": { "type": "circle", "center": { "x": 5.0, "y": 0.2 }, "radius": 0.15 }, "density": 1, "friction": 4, "fragile": false }
        ],
        "joints": [
          { "id": 1, "a": 1, "b": 2, "anchor": { "x": 0.0, "y": 0.2 }, "limits": { "min": -6.0, "max": 6.0 }, "motor": { "type": "servo", "max_torque": 20000, "max_speed": 60 } },
          { "id": 2, "a": 2, "b": 3, "anchor": { "x": 5.0, "y": 0.2 }, "limits": null, "motor": { "type": "spin", "max_torque": 20000, "max_speed": 60 } }
        ],
        "sensors": []
    }"#,
    )
    .unwrap();
    let rig = Rig::new(&spec, &course("rolling-hills"));
    for seed in 0..4 {
        let mut w = rig.world();
        let mut pol = RandomPolicy::new(seed, 2);
        let mut act = vec![0.0; 2];
        for _ in 0..10 * 60 {
            pol.act(&mut act);
            tick(&mut w, &spec, &act);
            assert!(w.is_finite(), "seed {seed}");
        }
    }
}

#[test]
fn bodies_far_outside_the_terrain_and_huge_velocities_are_harmless() {
    let t = Arc::new(Terrain::new(&[vec![Vec2::new(-1.0, 0.0), Vec2::new(1.0, 0.0)]], 0.02).unwrap());
    let spec = robot("dog");
    let model = Arc::new(spec::robot_model(&spec, Settings::default()).unwrap());
    let mut w = World::new(&model, &t, Vec2::new(1e6, -1e6));
    for i in 0..w.body_count() {
        w.set_body_velocity(i, Vec2::new(1e9, -1e9), 1e9);
    }
    for _ in 0..120 {
        w.step(DT);
        assert!(w.is_finite());
    }
    let mut w = World::new(&model, &t, Vec2::new(f32::NAN, 0.0));
    w.step(DT);
    assert!(w.is_finite(), "non-finite offset falls back to the origin");
}
