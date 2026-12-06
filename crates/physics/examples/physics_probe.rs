//! Quick behaviour probe used while tuning: rest stability, drops, flailing
//! and a rough timing per preset. `cargo run --release -p tobor-physics --example physics_probe [substeps]`
#[path = "../tests/common/mod.rs"]
mod common;
use common::*;
use std::time::Instant;
use tobor_physics::Settings;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut settings = Settings::default();
    if let Some(n) = args.get(1).and_then(|s| s.parse().ok()) {
        settings.substeps = n;
    }
    if let Some(n) = args.get(2).and_then(|s| s.parse().ok()) {
        settings.joint_hertz = n;
    }
    if let Some(n) = args.get(3).and_then(|s| s.parse().ok()) {
        settings.joint_damping_ratio = n;
    }
    if let Some(n) = args.get(4).and_then(|s| s.parse().ok()) {
        settings.limit_hertz = n;
    }
    if let Some(n) = args.get(5).and_then(|s| s.parse().ok()) {
        settings.limit_damping_ratio = n;
    }
    println!("{settings:?}");
    for name in all_robot_names() {
        let spec = robot(&name);
        // Rest.
        let rig = Rig::with_settings(&spec, &course("flat-run"), settings);
        let mut w = rig.world();
        let rest = vec![0.0; rig.n_out()];
        for _ in 0..60 {
            tick(&mut w, &spec, &rest);
        }
        let p1 = rig.core_pos(&w);
        let mut maxv = 0.0f32;
        for _ in 0..1200 {
            tick(&mut w, &spec, &rest);
            let c = rig.core();
            maxv = maxv.max(w.linear_velocity(c).length()).max(w.angular_velocity(c).abs());
        }
        let p2 = rig.core_pos(&w);
        let sag = (0..w.joint_count()).map(|j| w.joint_angle(j).abs()).fold(0.0, f32::max);
        println!(
            "{name:7} rest: drift {:.2e} maxv {:.2e} tilt {:.4} sag {:.4} low {:.4} contacts {}",
            p1.distance(p2),
            maxv,
            w.body_angle(rig.core()),
            sag,
            rig.lowest_y(&w),
            w.contact_count()
        );
        // Drops.
        for h in [5.0f32, 30.0] {
            let rig = Rig::with_settings(&spec, &flat_course(-50.0, 50.0, 0.0, h, 40.0), settings);
            let mut w = rig.world();
            let mut low = f32::INFINITY;
            let mut maxy_after = f32::NEG_INFINITY;
            let mut landed = false;
            for _ in 0..300 {
                tick(&mut w, &spec, &rest);
                let l = rig.lowest_y(&w);
                low = low.min(l);
                if l < 0.1 {
                    landed = true;
                }
                if landed {
                    maxy_after = maxy_after.max(l);
                }
            }
            println!(
                "        drop {h:4}: lowest {low:.4} rebound {maxy_after:.3} final {:.4} sep {:.4}",
                rig.lowest_y(&w),
                w.max_joint_separation()
            );
        }
        // Flailing.
        for cname in ["rolling-hills", "ledges"] {
            let rig = Rig::with_settings(&spec, &course(cname), settings);
            let mut maxsep = 0.0f32;
            let mut maxv = 0.0f32;
            let mut low = f32::INFINITY;
            let mut fin = true;
            let t0 = Instant::now();
            let mut ticks = 0;
            for seed in 0..8 {
                let mut w = rig.world();
                let mut pol = RandomPolicy::new(seed, 3);
                let mut act = vec![0.0; rig.n_out()];
                for _ in 0..900 {
                    pol.act(&mut act);
                    tick(&mut w, &spec, &act);
                    ticks += 1;
                    maxsep = maxsep.max(w.max_joint_separation());
                    maxv = maxv.max(w.linear_velocity(rig.core()).length());
                    low = low.min(rig.lowest_y(&w));
                    fin &= w.is_finite();
                }
            }
            let us = t0.elapsed().as_secs_f64() * 1e6 / ticks as f64;
            println!("        flail {cname:13}: maxsep {maxsep:.4} maxv {maxv:.2} low {low:.3} finite {fin} {us:.2} us/tick");
        }
    }
}
