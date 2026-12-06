//! Tuning and diagnostics sweeps used to choose the default [`Settings`].
//!
//! `cargo run --release -p tobor-physics --example tune -- <mode> [args]`
//!
//! - `quality [substeps joint_hz joint_zeta limit_hz limit_zeta contact_hz spec_dist]`:
//!   limit overshoot of a light arm driven into its limit at 150 and
//!   2000 N·m; per preset the worst joint separation and limit violation
//!   under violent random flailing, and with every motor at the model's
//!   maxima (20 kN·m, 60 rad/s) also the deepest penetration.
//! - `drop [substeps joint_hz joint_zeta limit_hz limit_zeta contact_hz contact_zeta]`:
//!   rebound and penetration of the legged presets dropped from 30 m.
//! - `wheels`, `ledge`, `limit`, `garbage`: traces of specific scenarios.
#[path = "../tests/common/mod.rs"]
mod common;
use common::*;
use tobor_model::MotorSpec;
use tobor_physics::*;

fn main() {
    let which = std::env::args().nth(1).unwrap_or_default();
    if which == "wheels" {
        let mut spec = robot("rover");
        for j in &mut spec.joints {
            j.motor = MotorSpec::Spin {
                max_torque: 20_000.0,
                max_speed: 60.0,
            };
        }
        let rig = Rig::new(&spec, &course("flat-run"));
        let mut w = rig.world();
        for k in 0..6 * 60 {
            let a = if k < 4 * 60 { 1.0 } else { -1.0 };
            tick(&mut w, &spec, &[a, a]);
            if k % 10 == 0 || rig.lowest_y(&w) < 0.0 {
                println!(
                    "{k}: low {:.4} core {:?} v {:?} w {:.2} {:.2} {:.2} contacts {} sep {:.4}",
                    rig.lowest_y(&w),
                    rig.core_pos(&w),
                    w.linear_velocity(0),
                    w.angular_velocity(0),
                    w.angular_velocity(1),
                    w.angular_velocity(2),
                    w.contact_count(),
                    w.max_joint_separation()
                );
                for c in w.contacts() {
                    println!("     {c:?}");
                }
            }
            if rig.lowest_y(&w) < -0.5 {
                break;
            }
        }
    }
    if which == "quality" {
        let a: Vec<f32> = std::env::args().skip(2).filter_map(|s| s.parse().ok()).collect();
        let settings = Settings {
            substeps: a.first().map_or(8, |&v| v as u32),
            joint_hertz: a.get(1).copied().unwrap_or(60.0),
            joint_damping_ratio: a.get(2).copied().unwrap_or(2.0),
            limit_hertz: a.get(3).copied().unwrap_or(240.0),
            limit_damping_ratio: a.get(4).copied().unwrap_or(4.0),
            contact_hertz: a.get(5).copied().unwrap_or(30.0),
            speculative_distance: a.get(6).copied().unwrap_or(0.01),
            ..Settings::default()
        };
        // Arm limit overshoot under 2000 and 150 N·m.
        let spec: tobor_model::RobotSpec = serde_json::from_str(
            r#"{ "id": "arm", "name": "arm", "core": 1,
        "parts": [
          { "id": 1, "shape": { "type": "capsule", "a": { "x": -1.0, "y": 0.1 }, "b": { "x": 1.0, "y": 0.1 }, "radius": 0.1 }, "density": 200, "friction": 1.0, "fragile": false },
          { "id": 2, "shape": { "type": "capsule", "a": { "x": 0.0, "y": 0.1 }, "b": { "x": 0.0, "y": 0.6 }, "radius": 0.03 }, "density": 20, "friction": 1.0, "fragile": false } ],
        "joints": [ { "id": 1, "a": 1, "b": 2, "anchor": { "x": 0.0, "y": 0.1 }, "limits": { "min": -1.2, "max": 1.2 }, "motor": { "type": "servo", "max_torque": 30, "max_speed": 3 } } ],
        "sensors": [] }"#,
        )
        .unwrap();
        let rig = Rig::with_settings(&spec, &flat_course(-10.0, 10.0, 0.0, 0.0, 8.0), settings);
        for torque in [150.0f32, 2000.0] {
            let mut w = rig.world();
            let mut worst = 0.0f32;
            let mut sep = 0.0f32;
            for _ in 0..240 {
                w.set_motor(0, Motor::Velocity { speed: 50.0, max_torque: torque });
                w.step(DT);
                worst = worst.max(w.joint_angle(0) - 1.2);
                sep = sep.max(w.max_joint_separation());
            }
            println!("arm {torque}: overshoot {worst:.4} final {:.4} sep {sep:.4}", w.joint_angle(0) - 1.2);
        }
        for name in all_robot_names() {
            // Presets flailing.
            let spec = robot(&name);
            let rig = Rig::with_settings(&spec, &course("rolling-hills"), settings);
            let mut worst = 0.0f32;
            let mut lim = 0.0f32;
            for seed in 0..4 {
                let mut w = rig.world();
                let mut pol = RandomPolicy::new(seed, 3);
                let mut act = vec![0.0; rig.n_out()];
                for _ in 0..15 * 60 {
                    pol.act(&mut act);
                    tick(&mut w, &spec, &act);
                    worst = worst.max(w.max_joint_separation());
                    for (k, j) in spec.joints.iter().enumerate() {
                        if let Some(l) = j.limits {
                            let a = w.joint_angle(k);
                            lim = lim.max(l.min - a).max(a - l.max);
                        }
                    }
                }
            }
            // Extreme motors.
            let mut xs = spec.clone();
            for j in &mut xs.joints {
                j.motor = match j.motor {
                    MotorSpec::Spin { .. } => MotorSpec::Spin { max_torque: 20_000.0, max_speed: 60.0 },
                    _ => MotorSpec::Servo { max_torque: 20_000.0, max_speed: 60.0 },
                };
            }
            let xr = Rig::with_settings(&xs, &course("flat-run"), settings);
            let mut xworst = 0.0f32;
            let mut xlow = f32::INFINITY;
            let mut xlim = 0.0f32;
            for seed in 0..3 {
                let mut w = xr.world();
                let mut pol = RandomPolicy::new(seed, 5);
                let mut act = vec![0.0; xr.n_out()];
                for _ in 0..6 * 60 {
                    pol.act(&mut act);
                    tick(&mut w, &xs, &act);
                    xworst = xworst.max(w.max_joint_separation());
                    xlow = xlow.min(xr.lowest_y(&w));
                    for (k, j) in xs.joints.iter().enumerate() {
                        if let Some(l) = j.limits {
                            let a = w.joint_angle(k);
                            xlim = xlim.max(l.min - a).max(a - l.max);
                        }
                    }
                }
            }
            println!(
                "{name:7} flail sep {worst:.4} limit+ {lim:.4} | extreme sep {xworst:.4} limit+ {xlim:.4} low {xlow:.4}"
            );
        }
    }
    if which == "drop" {
        let a: Vec<f32> = std::env::args().skip(2).filter_map(|s| s.parse().ok()).collect();
        let settings = Settings {
            substeps: a.first().map_or(8, |&v| v as u32),
            joint_hertz: a.get(1).copied().unwrap_or(60.0),
            joint_damping_ratio: a.get(2).copied().unwrap_or(2.0),
            limit_hertz: a.get(3).copied().unwrap_or(240.0),
            limit_damping_ratio: a.get(4).copied().unwrap_or(4.0),
            contact_hertz: a.get(5).copied().unwrap_or(30.0),
            contact_damping_ratio: a.get(6).copied().unwrap_or(10.0),
            ..Settings::default()
        };
        let mut line = String::new();
        for name in ["biped", "hopper", "dog"] {
            let spec = robot(name);
            let rig = Rig::with_settings(&spec, &flat_course(-50.0, 50.0, 0.0, 30.0, 40.0), settings);
            let mut w = rig.world();
            let rest = vec![0.0; rig.n_out()];
            let mut landed = false;
            let mut rebound = f32::NEG_INFINITY;
            let mut deepest = f32::INFINITY;
            for _ in 0..360 {
                tick(&mut w, &spec, &rest);
                let l = rig.lowest_y(&w);
                deepest = deepest.min(l);
                if l < 0.05 {
                    landed = true;
                }
                if landed {
                    rebound = rebound.max(l);
                }
            }
            line += &format!("{name} {rebound:.2} ({:.1} mm)  ", (0.02 - deepest) * 1000.0);
        }
        println!("{a:?}: {line}");
    }
    if which == "ledge" {
        let cs = course_from(vec![vec![(-10.0, 0.0), (3.0, 0.0), (3.0, 1.0), (20.0, 1.0)]], (0.0, 0.0), (15.0, 1.0));
        let spec = robot("rover");
        let rig = Rig::new(&spec, &cs);
        let mut w = rig.world();
        for k in 0..10 * 60 {
            tick(&mut w, &spec, &[1.0, 1.0]);
            let x = w.body_center(2).x + 0.25;
            if x > 2.97 || k % 60 == 0 {
                println!("{k}: front wheel right edge {x:.4} y {:.3} v {:?} w {:.2}", w.body_center(2).y, w.linear_velocity(2), w.angular_velocity(2));
                for c in w.contacts() {
                    if c.body == 2 {
                        println!("     {c:?}");
                    }
                }
            }
        }
    }
    if which == "garbage" {
        let spec = robot("biped");
        let rig = Rig::new(&spec, &course("flat-run"));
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
        for k in 0..300 {
            for j in 0..4 {
                let m = match (rnd().abs() as u64) % 4 {
                    0 => Motor::Off,
                    1 => Motor::Velocity { speed: rnd(), max_torque: rnd() },
                    2 => Motor::Servo { target: rnd(), gain: rnd(), max_speed: rnd(), max_torque: rnd() },
                    _ => Motor::Spin { speed: rnd(), gain: rnd(), window: rnd(), max_speed: rnd(), max_torque: rnd() },
                };
                g.set_motor(j, m);
            }
            g.set_body_friction(2, rnd());
            g.step(DT);
            let d = rnd();
            g.step(d);
            if !g.is_finite() {
                println!("non-finite at {k} (dt {d})");
                for j in 0..4 {
                    println!("  motor {j}: {:?} angle {} cmd {}", g.motor(j), g.joint_angle(j), g.motor_speed_command(j));
                }
                for i in 0..5 {
                    println!("  body {i}: {:?} {:?} {}", g.body_center(i), g.linear_velocity(i), g.angular_velocity(i));
                }
                break;
            }
        }
    }
    if which == "limit" {
        let spec: tobor_model::RobotSpec = serde_json::from_str(
            r#"{
        "id": "arm", "name": "arm", "core": 1,
        "parts": [
          { "id": 1, "shape": { "type": "capsule", "a": { "x": -1.0, "y": 0.1 }, "b": { "x": 1.0, "y": 0.1 }, "radius": 0.1 }, "density": 200, "friction": 1.0, "fragile": false },
          { "id": 2, "shape": { "type": "capsule", "a": { "x": 0.0, "y": 0.1 }, "b": { "x": 0.0, "y": 0.6 }, "radius": 0.03 }, "density": 20, "friction": 1.0, "fragile": false }
        ],
        "joints": [
          { "id": 1, "a": 1, "b": 2, "anchor": { "x": 0.0, "y": 0.1 }, "limits": { "min": -1.2, "max": 1.2 }, "motor": { "type": "servo", "max_torque": 30, "max_speed": 3 } }
        ],
        "sensors": []
    }"#,
        )
        .unwrap();
        let rig = Rig::new(&spec, &flat_course(-10.0, 10.0, 0.0, 0.0, 8.0));
        let mut w = rig.world();
        for k in 0..120 {
            w.set_motor(
                0,
                Motor::Velocity {
                    speed: 50.0,
                    max_torque: 2000.0,
                },
            );
            w.step(DT);
            println!(
                "{k}: angle {:.4} speed {:.3} base angle {:.3} arm angle {:.3} motor {:.1}",
                w.joint_angle(0),
                w.joint_speed(0),
                w.body_angle(0),
                w.body_angle(1),
                w.motor_torque(0)
            );
        }
    }
}
