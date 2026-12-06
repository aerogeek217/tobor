//! Side-by-side behaviour of tobor-physics and the Rapier simulator
//! (tobor-sim) under identical open-loop motor commands.
//!
//! `cargo run --release -p tobor-physics --example compare [-- <secs>]`
//!
//! For each preset on flat ground and on a generated bumpy course, the same
//! command sequences (hold the rest pose, a sinusoidal "gait" or full
//! throttle, and three random sequences held 10 ticks) drive a Rapier
//! `Episode` (playground mode, no randomisation) and a `World` set up the way
//! the simulator sets up its world (same spawn, same motor mapping). Printed
//! per run, physics | Rapier:
//! - `dist`: distance travelled by the core (x, canonical frame), m;
//! - `y`: final core height, m;
//! - `up`: time upright (until a fragile part touches the ground or the core
//!   tilts past 60°), s — legged presets only;
//! - `sep`: maximum joint separation seen, mm;
//! - `vmax`: maximum core speed, m/s.
//!
//! The two engines are different solvers, so numbers will not match; what
//! must agree is the qualitative outcome.

#[path = "../tests/common/mod.rs"]
mod common;
use common::*;
use tobor_model::{BrainSpec, CourseSpec, Randomization, RobotSpec, TerrainFeature};
use tobor_physics::World;

#[derive(Clone, Copy, Default)]
struct Stats {
    dist: f32,
    y: f32,
    up: f32,
    sep: f32,
    vmax: f32,
}

enum Seq {
    Hold,
    Gait,
    Random(u64),
}

impl Seq {
    fn name(&self, rover: bool) -> String {
        match self {
            Seq::Hold => "hold".into(),
            Seq::Gait => if rover { "throttle".into() } else { "gait".into() },
            Seq::Random(s) => format!("random {s}"),
        }
    }
}

fn actions_for(seq: &Seq, spec: &RobotSpec, t: usize, pol: &mut Option<RandomPolicy>, out: &mut [f32]) {
    match seq {
        Seq::Hold => out.fill(0.0),
        Seq::Gait => {
            let rover = spec.joints.iter().all(|j| !j.motor.is_driven() || j.limits.is_none());
            for (k, a) in out.iter_mut().enumerate() {
                *a = if rover {
                    1.0
                } else {
                    let ph = std::f32::consts::TAU * 1.2 * t as f32 / 60.0 + k as f32 * 1.7;
                    0.7 * ph.sin()
                };
            }
        }
        Seq::Random(_) => pol.as_mut().unwrap().act(out),
    }
}

/// Anchor positions from per-part transforms, for joint separation.
fn separation(spec: &RobotSpec, tf: &[f32]) -> f32 {
    let mut worst = 0.0f32;
    for j in &spec.joints {
        let ia = spec.part_index(j.a).unwrap();
        let ib = spec.part_index(j.b).unwrap();
        let w = |i: usize| {
            let (s, c) = tf[3 * i + 2].sin_cos();
            let p = j.anchor;
            (tf[3 * i] + c * p.x - s * p.y, tf[3 * i + 1] + s * p.x + c * p.y)
        };
        let (a, b) = (w(ia), w(ib));
        worst = worst.max(((a.0 - b.0).powi(2) + (a.1 - b.1).powi(2)).sqrt());
    }
    worst
}

fn fragile_touch(spec: &RobotSpec, contacts: impl Fn(usize) -> bool) -> bool {
    spec.parts.iter().enumerate().any(|(i, p)| p.fragile && contacts(i))
}

fn run_physics(spec: &RobotSpec, cs: &CourseSpec, seq: &Seq, ticks: usize) -> Stats {
    let rig = Rig::new(spec, cs);
    let mut w: World = rig.world();
    let core = rig.core();
    let legged = spec.parts.iter().any(|p| p.fragile);
    let mut pol = match seq {
        Seq::Random(s) => Some(RandomPolicy::new(*s, 10)),
        _ => None,
    };
    let mut act = vec![0.0; rig.n_out()];
    let mut tf = vec![0.0; 3 * spec.parts.len()];
    let x0 = w.body_center(core).x;
    let mut st = Stats::default();
    let mut fallen = false;
    let mut prev = w.body_center(core);
    for t in 0..ticks {
        actions_for(seq, spec, t, &mut pol, &mut act);
        set_actions(&mut w, spec, &act, None);
        w.step(DT);
        w.write_transforms(&mut tf);
        st.sep = st.sep.max(separation(spec, &tf));
        let c = w.body_center(core);
        st.vmax = st.vmax.max(c.distance(prev) / DT);
        prev = c;
        if legged && !fallen {
            if fragile_touch(spec, |i| w.touching(i)) || w.body_angle(core).abs() > 60f32.to_radians() {
                fallen = true;
            } else {
                st.up = (t + 1) as f32 * DT;
            }
        }
    }
    let c = w.body_center(core);
    st.dist = c.x - x0;
    st.y = c.y;
    st
}

fn run_rapier(spec: &RobotSpec, cs: &CourseSpec, seq: &Seq, ticks: usize) -> Stats {
    let rb = tobor_sim::RobotBlueprint::new(spec, &BrainSpec::default()).unwrap();
    let cb = tobor_sim::CourseBlueprint::new(cs).unwrap();
    let opts = tobor_sim::EpisodeOptions {
        seed: 0,
        randomization: Randomization::NONE,
        max_secs: 1e9,
        terminate: false,
    };
    let mut ep = tobor_sim::Episode::new(&rb, &cb, &opts);
    let core = spec.part_index(spec.core).unwrap();
    let legged = spec.parts.iter().any(|p| p.fragile);
    let mut pol = match seq {
        Seq::Random(s) => Some(RandomPolicy::new(*s, 10)),
        _ => None,
    };
    let mut act = vec![0.0; spec.driven_joint_count()];
    let mut tf = vec![0.0; 3 * spec.parts.len()];
    let p0 = ep.core_position();
    let mut st = Stats::default();
    let mut fallen = false;
    let mut prev = p0;
    for t in 0..ticks {
        actions_for(seq, spec, t, &mut pol, &mut act);
        ep.step(&act);
        ep.write_transforms(&mut tf);
        st.sep = st.sep.max(separation(spec, &tf));
        let c = ep.core_position();
        st.vmax = st.vmax.max(((c.x - prev.x).powi(2) + (c.y - prev.y).powi(2)).sqrt() / DT);
        prev = c;
        if legged && !fallen {
            let contacts = ep.part_contacts();
            if fragile_touch(spec, |i| contacts[i]) || tf[3 * core + 2].abs() > 60f32.to_radians() {
                fallen = true;
            } else {
                st.up = (t + 1) as f32 * DT;
            }
        }
    }
    let c = ep.core_position();
    st.dist = c.x - p0.x;
    st.y = c.y;
    st
}

fn bumpy(spec: &RobotSpec) -> CourseSpec {
    let mut c = tobor_terrain::generate(&tobor_model::GenParams {
        seed: 7,
        difficulty: 0.5,
        scale: spec.scale(),
        length: 60.0,
        features: vec![TerrainFeature::Flat, TerrainFeature::Rough, TerrainFeature::Slope],
    });
    c.goal_radius = 0.1;
    c
}

fn main() {
    if tobor_sim::BACKEND != "rapier" {
        eprintln!(
            "this example compares against tobor-sim's Rapier backend, but tobor-sim is built with backend `{}`; \n             run it from a checkout whose crates/sim/Cargo.toml has `default = [\"backend-rapier\"]`",
            tobor_sim::BACKEND
        );
        std::process::exit(2);
    }
    let secs: f32 = std::env::args().nth(1).and_then(|s| s.parse().ok()).unwrap_or(10.0);
    let ticks = (secs * 60.0) as usize;
    println!("tobor-physics vs tobor-sim (Rapier), {secs} s per run, open-loop commands, no randomisation");
    println!("columns: physics | rapier;  dist = core x travelled (m), y = final core height (m), up = time upright (s),");
    println!("         sep = max joint separation (mm), vmax = max core speed (m/s)\n");
    let mut sum_abs_ddist = 0.0f32;
    let mut n_runs = 0;
    for name in ["rover", "biped", "hopper", "dog"] {
        let spec = robot(name);
        let rover = name == "rover";
        let mut flat = flat_course(-30.0, 200.0, 0.0, 0.0, 190.0);
        flat.goal_radius = 0.1;
        for (cname, cs) in [("flat", flat), ("bumpy", bumpy(&spec))] {
            println!("{name} on {cname}:");
            let seqs = [Seq::Hold, Seq::Gait, Seq::Random(1), Seq::Random(2), Seq::Random(3)];
            for seq in &seqs {
                let p = run_physics(&spec, &cs, seq, ticks);
                let r = run_rapier(&spec, &cs, seq, ticks);
                let up = if rover {
                    String::from("        -        ")
                } else {
                    format!("{:5.2} | {:5.2}", p.up, r.up)
                };
                println!(
                    "  {:10} dist {:7.2} | {:7.2}   y {:5.2} | {:5.2}   up {}   sep {:5.1} | {:5.1}   vmax {:5.2} | {:5.2}",
                    seq.name(rover),
                    p.dist,
                    r.dist,
                    p.y,
                    r.y,
                    up,
                    p.sep * 1000.0,
                    r.sep * 1000.0,
                    p.vmax,
                    r.vmax
                );
                sum_abs_ddist += (p.dist - r.dist).abs();
                n_runs += 1;
            }
        }
    }
    println!("\nmean |Δdist| over {n_runs} runs: {:.2} m", sum_abs_ddist / n_runs as f32);

    // Drops: servos holding the rest pose, from 5 and 30 m onto flat ground.
    println!("\ndrops (hold pose): deepest point below the surface (mm) and rebound height of the lowest point (m), physics | rapier");
    for name in ["rover", "biped", "hopper", "dog"] {
        let spec = robot(name);
        for h in [5.0f32, 30.0] {
            let cs = flat_course(-50.0, 50.0, 0.0, h, 40.0);
            let lowest = |tf: &[f32]| {
                let mut low = f32::INFINITY;
                for (i, p) in spec.parts.iter().enumerate() {
                    let (s, c) = tf[3 * i + 2].sin_cos();
                    let w = |q: tobor_model::Vec2| tf[3 * i + 1] + s * q.x + c * q.y;
                    low = low.min(match p.shape {
                        tobor_model::PartShape::Capsule { a, b, radius } => w(a).min(w(b)) - radius,
                        tobor_model::PartShape::Circle { center, radius } => w(center) - radius,
                    });
                }
                low
            };
            let mut res = [(0.0f32, 0.0f32); 2];
            for (k, res) in res.iter_mut().enumerate() {
                let mut tf = vec![0.0; 3 * spec.parts.len()];
                let mut deepest = f32::INFINITY;
                let mut landed = false;
                let mut rebound = f32::NEG_INFINITY;
                let rest = vec![0.0; spec.driven_joint_count()];
                let mut track = |tf: &[f32]| {
                    let l = lowest(tf);
                    deepest = deepest.min(l);
                    if l < 0.05 {
                        landed = true;
                    }
                    if landed {
                        rebound = rebound.max(l);
                    }
                };
                if k == 0 {
                    let rig = Rig::new(&spec, &cs);
                    let mut w = rig.world();
                    for _ in 0..360 {
                        tick(&mut w, &spec, &rest);
                        w.write_transforms(&mut tf);
                        track(&tf);
                    }
                } else {
                    let rb = tobor_sim::RobotBlueprint::new(&spec, &BrainSpec::default()).unwrap();
                    let cb = tobor_sim::CourseBlueprint::new(&cs).unwrap();
                    let opts = tobor_sim::EpisodeOptions {
                        terminate: false,
                        ..Default::default()
                    };
                    let mut ep = tobor_sim::Episode::new(&rb, &cb, &opts);
                    for _ in 0..360 {
                        ep.step(&rest);
                        ep.write_transforms(&mut tf);
                        track(&tf);
                    }
                }
                *res = ((0.02 - deepest) * 1000.0, rebound);
            }
            println!(
                "  {name:7} {h:4} m   deepest {:6.1} | {:6.1} mm   rebound {:5.2} | {:5.2} m",
                res[0].0, res[1].0, res[0].1, res[1].1
            );
        }
    }
}
