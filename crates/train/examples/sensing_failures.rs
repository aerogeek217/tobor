//! Diagnostic: is the obstacle still in the rangefinders' view when a
//! robot fails?
//!
//! `cargo run --release -p tobor-train --example sensing_failures -- CHECKPOINT [TRIES]`
//!
//! 1. **Geometry.** Every rangefinder of the robot: where it is mounted,
//!    its direction and range (in robot heights, `scale`), and where it
//!    meets flat ground in the rest pose (a brain-less episode holding the
//!    rest pose for 1 s on validation course 0's start), measured from the
//!    core and from the front-most foot point.
//! 2. **Attempts.** The champion runs every validation course with the
//!    evaluation's tries (`eval_try_options`, TRIES, default 5). Courses are
//!    finished every time, sometimes or never. Every failed try is analysed:
//!    - *the obstacle*: the first obstacle whose far end is not more than
//!      0.3 heights behind the core's final position (as `tobor-train gait`
//!      blames a failure);
//!    - *the decisive moment* `t_d`: for a gap, the take-off (the last tick a
//!      foot touched the ground on the near side of the gap); otherwise for a
//!      fall the tick of the fall, and for a stall or time-out the tick the
//!      best progress last grew;
//!    - *the feature that matters*: for a gap its far edge (far wall and
//!      the landing up to 0.3 heights beyond it); for a step its face and top
//!      (from 0.05 heights before it to 0.4 heights past its far end); for a
//!      hurdle, stairs, slope or rough patch the obstacle itself (±0.05
//!      heights);
//!    - which rays hit it at `t_d` and anywhere in the second before;
//!      what every ray reads at `t_d` (where it hits relative to the
//!      obstacle's start, in heights, or `-` for nothing in range); whether
//!      a ray hits the ground under or just behind the feet (from 0.3
//!      heights behind the rear-most foot point to 0.1 ahead of the front-
//!      most); and when a ray first hit the feature: how far ahead of the
//!      front foot the obstacle then started (heights), how long that is at
//!      the robot's mean speed up to `t_d`, and how long before `t_d` it
//!      was.
//!    - A failure is *in view* if a ray hits the feature at `t_d`, *left
//!      view* if one hit it earlier but none does at `t_d`, and *never seen*
//!      if no ray hit it before `t_d`.
//!
//! A ray "hits" when its reading is above 0.03 (readings are `1 − distance
//! / range`, 0 for nothing in range; varied tries add sensor noise of
//! ±0.02, so a hit position is known to about 0.06 m).

use rayon::prelude::*;
use tobor_brain::Mlp;
use tobor_model::{EndReason, IoGroup, PartShape, RobotSpec, SensorSpec, TerrainFeature};
use tobor_sim::{CourseBlueprint, Episode, EpisodeOptions, RobotBlueprint, TICK_HZ};
use tobor_train::{Checkpoint, TryCourse, eval_try_options, validation_params_at};

const HIT: f32 = 0.03;

#[derive(Clone, Copy)]
struct Ray {
    part: usize,
    ox: f32,
    oy: f32,
    angle: f32,
    range: f32,
    obs: usize,
}

fn rays(robot: &RobotSpec, layout: &tobor_model::IoLayout) -> Vec<Ray> {
    robot
        .sensors
        .iter()
        .filter_map(|s| match *s {
            SensorSpec::Rangefinder {
                id,
                part,
                origin,
                angle,
                range,
            } => Some(Ray {
                part: robot.part_index(part).unwrap(),
                ox: origin.x,
                oy: origin.y,
                angle,
                range,
                obs: layout
                    .inputs
                    .iter()
                    .position(|l| l.group == IoGroup::Rangefinder && l.target == Some(id))
                    .unwrap(),
            }),
            _ => None,
        })
        .collect()
}

fn rot(x: f32, y: f32, a: f32) -> (f32, f32) {
    let (s, c) = a.sin_cos();
    (c * x - s * y, s * x + c * y)
}

/// Per tick: what the analysis needs.
#[derive(Clone)]
struct Tick {
    t: f32,
    core_x: f32,
    rear_x: f32,
    front_x: f32,
    foot_touch_x: Option<f32>,
    /// Hit point (x, y) of each ray, or None.
    hits: Vec<Option<(f32, f32)>>,
    progress: f32,
}

fn tick_of(ep: &Episode, robot: &RobotSpec, feet: &[usize], rs: &[Ray], obs: &[f32], tf: &mut [f32]) -> Tick {
    ep.write_transforms(tf);
    let point = |i: usize, x: f32, y: f32| {
        let (rx, ry) = rot(x, y, tf[3 * i + 2]);
        (tf[3 * i] + rx, tf[3 * i + 1] + ry)
    };
    let (mut rear, mut front) = (f32::INFINITY, f32::NEG_INFINITY);
    let mut touch: Option<f32> = None;
    let contacts = ep.part_contacts();
    for &f in feet {
        let pts: Vec<(f32, f32, f32)> = match robot.parts[f].shape {
            PartShape::Capsule { a, b, radius } => vec![(a.x, a.y, radius), (b.x, b.y, radius)],
            PartShape::Circle { center, radius } => vec![(center.x, center.y, radius)],
        };
        for (x, y, r) in pts {
            let (wx, _) = point(f, x, y);
            rear = rear.min(wx - r);
            front = front.max(wx + r);
            if contacts[f] {
                touch = Some(touch.map_or(wx, |t: f32| t.min(wx)));
            }
        }
    }
    let hits = rs
        .iter()
        .map(|r| {
            let v = obs[r.obs];
            if v > HIT {
                let (ox, oy) = point(r.part, r.ox, r.oy);
                let a = r.angle + tf[3 * r.part + 2];
                let d = (1.0 - v) * r.range;
                Some((ox + d * a.cos(), oy + d * a.sin()))
            } else {
                None
            }
        })
        .collect();
    Tick {
        t: ep.time(),
        core_x: ep.core_position().x,
        rear_x: rear,
        front_x: front,
        foot_touch_x: touch,
        hits,
        progress: ep.progress(),
    }
}

fn kind(f: TerrainFeature) -> String {
    format!("{f:?}").to_lowercase()
}

#[derive(Default)]
struct Counts {
    in_view: u32,
    left: u32,
    never: u32,
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let path = &args[0];
    let tries: u32 = args.get(1).map(|s| s.parse().unwrap()).unwrap_or(5);
    let cp: Checkpoint = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let robot = cp.robot().clone();
    let config = cp.config().clone();
    let scale = cp.scale();
    let brain = cp.brain();
    let (mlp, params) = Mlp::from_snapshot(&brain).unwrap();
    let rbp = RobotBlueprint::with_reference_scale(&robot, &brain.spec, scale).unwrap();
    let layout = tobor_model::io_layout(&robot, &brain.spec);
    let rs = rays(&robot, &layout);
    let feet: Vec<usize> = robot
        .sensors
        .iter()
        .filter_map(|s| match *s {
            SensorSpec::Contact { part, .. } => Some(robot.part_index(part).unwrap()),
            _ => None,
        })
        .collect();
    let h = scale;
    let vp = validation_params_at(scale, &config);
    let tuning = tobor_terrain::Tuning::default();

    // 1. Geometry in the rest pose.
    {
        let spec = tobor_terrain::generate(&vp[0]);
        let bp = CourseBlueprint::new(&spec).unwrap();
        let mut ep = Episode::new(&rbp, &bp, &EpisodeOptions::default());
        let mut obs = vec![0.0; rbp.n_inputs()];
        let zero = vec![0.0; rbp.n_outputs()];
        for _ in 0..60 {
            ep.step(&zero);
        }
        ep.observe(&mut obs);
        let mut tf = vec![0.0; 3 * robot.parts.len()];
        let tk = tick_of(&ep, &robot, &feet, &rs, &obs, &mut tf);
        let ground = {
            // Lowest point of the feet = the ground under them.
            let mut lo = f32::INFINITY;
            for &f in &feet {
                let pts: Vec<(f32, f32, f32)> = match robot.parts[f].shape {
                    PartShape::Capsule { a, b, radius } => vec![(a.x, a.y, radius), (b.x, b.y, radius)],
                    PartShape::Circle { center, radius } => vec![(center.x, center.y, radius)],
                };
                for (x, y, r) in pts {
                    let (_, ry) = rot(x, y, tf[3 * f + 2]);
                    lo = lo.min(tf[3 * f + 1] + ry - r);
                }
            }
            lo
        };
        println!(
            "robot {} | scale (height) {:.2} m | {} rangefinders | rest pose on flat ground, core x {:.2}, feet from {:.2} to {:.2} (heights from the core: {:+.2} to {:+.2})",
            robot.id,
            h,
            rs.len(),
            tk.core_x,
            tk.rear_x,
            tk.front_x,
            (tk.rear_x - tk.core_x) / h,
            (tk.front_x - tk.core_x) / h
        );
        println!("  ray  part  mount (design, m)   height   angle    range   | meets ground at (heights ahead of core / of front foot)");
        for (k, r) in rs.iter().enumerate() {
            let (rx, ry) = rot(r.ox, r.oy, tf[3 * r.part + 2]);
            let (ox, oy) = (tf[3 * r.part] + rx, tf[3 * r.part + 1] + ry);
            let hit = match tk.hits[k] {
                Some((x, _)) => format!("{:+.2} / {:+.2}", (x - tk.core_x) / h, (x - tk.front_x) / h),
                None => {
                    // Where it would meet the ground beyond its range.
                    let a = r.angle + tf[3 * r.part + 2];
                    let d = (oy - ground) / (-a.sin()).max(1e-6);
                    format!("out of range (would meet it {:+.2} ahead of the core at {:.2} heights' distance)", (ox + d * a.cos() - tk.core_x) / h, d / h)
                }
            };
            println!(
                "  {:<4} {:<5} ({:+.2}, {:.2})    {:>5.2} h  {:>5.1}°  {:>5.2} h  | {}",
                k + 1,
                robot.parts[r.part].id,
                r.ox,
                r.oy,
                (oy - ground) / h,
                (r.angle + tf[3 * r.part + 2]).to_degrees(),
                r.range / h,
                hit
            );
        }
    }

    // 2. Attempts.
    struct TryOut {
        ticks: Vec<Tick>,
        end: EndReason,
        reached: bool,
        final_x: f32,
    }
    let runs: Vec<(usize, u32, TryOut)> = (0..vp.len())
        .flat_map(|i| (0..tries).map(move |t| (i, t)))
        .collect::<Vec<_>>()
        .into_par_iter()
        .map(|(i, t)| {
            let spec = tobor_terrain::generate(&vp[i]);
            let bp = CourseBlueprint::new(&spec).unwrap();
            assert!(!bp.mirrored(), "validation courses run toward +x");
            let opts = eval_try_options(&config, scale, &bp, TryCourse::Validation(i as u32), t);
            let mut ep = Episode::new(&rbp, &bp, &opts);
            let mut obs = vec![0.0; mlp.n_inputs()];
            let mut act = vec![0.0; mlp.n_outputs()];
            let mut scratch = mlp.scratch();
            let mut tf = vec![0.0; 3 * robot.parts.len()];
            let mut ticks = Vec::new();
            let end = loop {
                ep.observe(&mut obs);
                ticks.push(tick_of(&ep, &robot, &feet, &rs, &obs, &mut tf));
                mlp.forward(&params, &obs, &mut act, &mut scratch);
                for a in act.iter_mut() {
                    *a = if a.is_finite() { a.clamp(-1.0, 1.0) } else { 0.0 };
                }
                if let Some(e) = ep.step(&act) {
                    break e;
                }
            };
            let r = ep.result();
            (
                i,
                t,
                TryOut {
                    ticks,
                    end,
                    reached: r.reached,
                    final_x: r.final_x,
                },
            )
        })
        .collect();

    let n_courses = vp.len();
    let mut done = vec![0u32; n_courses];
    for (i, _, o) in &runs {
        done[*i] += o.reached as u32;
    }
    let never: Vec<usize> = (0..n_courses).filter(|&i| done[i] == 0).collect();
    let some: Vec<usize> = (0..n_courses).filter(|&i| done[i] > 0 && done[i] < tries).collect();
    println!(
        "\n{} tries per course: every time {}, sometimes {} {:?}, never {} {:?}",
        tries,
        (0..n_courses).filter(|&i| done[i] == tries).count(),
        some.len(),
        some.iter().map(|i| format!("v{i}")).collect::<Vec<_>>(),
        never.len(),
        never.iter().map(|i| format!("v{i}")).collect::<Vec<_>>()
    );
    println!(
        "\nfailed tries (x positions in heights relative to the obstacle's start; rays 1..{} at t_d: hit x, '*' = on the feature, 'u' = under/behind the feet, '-' = nothing in range):",
        rs.len()
    );
    let mut by_group: [Counts; 2] = [Counts::default(), Counts::default()];
    let mut by_kind: std::collections::BTreeMap<String, Counts> = Default::default();
    let mut under_any = 0u32;
    let mut n_failed = 0u32;
    let mut first_seen: Vec<(f32, f32, f32)> = Vec::new();
    let mut open_ground = [0u32; 2];
    // Per kind: seconds between first sight and t_d.
    let mut lead: std::collections::BTreeMap<String, Vec<f32>> = Default::default();
    for (i, t, o) in &runs {
        if o.reached {
            continue;
        }
        let group = if done[*i] == 0 { 0 } else { 1 };
        n_failed += 1;
        let lay = tobor_terrain::generate_layout(&vp[*i], &tuning);
        // The obstacle the robot ended at: the nearest one whose extent,
        // widened by one height on either side, holds the core's final
        // position.
        let dist = |ob: &&tobor_terrain::Obstacle| {
            if o.final_x < ob.x_start {
                ob.x_start - o.final_x
            } else if o.final_x > ob.x_end {
                o.final_x - ob.x_end
            } else {
                0.0
            }
        };
        let Some(ob) = lay
            .obstacles
            .iter()
            .filter(|ob| dist(ob) <= h)
            .min_by(|a, b| dist(a).total_cmp(&dist(b)))
        else {
            let prev = lay.obstacles.iter().rev().find(|ob| ob.x_end < o.final_x);
            let next = lay.obstacles.iter().find(|ob| ob.x_start > o.final_x);
            println!(
                "  v{i:<2} try {t} {:<9} {:?} on open ground: {:.2}h past {} and {:.2}h before {}",
                if done[*i] == 0 { "never" } else { "sometimes" },
                o.end,
                prev.map_or(f32::NAN, |p| (o.final_x - p.x_end) / h),
                prev.map_or("the start".into(), |p| kind(p.feature)),
                next.map_or(f32::NAN, |p| (p.x_start - o.final_x) / h),
                next.map_or("the goal".into(), |p| kind(p.feature)),
            );
            open_ground[group] += 1;
            continue;
        };
        let k = ob.feature;
        let is_gap = matches!(k, TerrainFeature::Gap);
        let is_step = matches!(k, TerrainFeature::Step);
        let (lo, hi) = if is_gap {
            (ob.x_end - 0.05 * h, ob.x_end + 0.3 * h)
        } else if is_step {
            (ob.x_start - 0.05 * h, ob.x_end.max(ob.x_start) + 0.4 * h)
        } else {
            (ob.x_start - 0.05 * h, ob.x_end + 0.05 * h)
        };
        let on = |hit: &Option<(f32, f32)>| hit.is_some_and(|(x, _)| x >= lo && x <= hi);
        let ticks = &o.ticks;
        let n = ticks.len();
        // Decisive tick.
        let mut td = n - 1;
        let mut how = format!("{:?}", o.end).to_lowercase();
        if is_gap {
            if let Some(j) = (0..n).rev().find(|&j| ticks[j].foot_touch_x.is_some_and(|x| x < ob.x_start + 0.02 * h)) {
                td = j;
                how = "take-off".into();
            }
        } else if !matches!(o.end, EndReason::Fell) {
            let best = ticks.iter().map(|x| x.progress).fold(0.0f32, f32::max);
            td = ticks.iter().position(|x| x.progress >= best - 1e-5).unwrap_or(n - 1);
            how = format!("{} (last progress)", how);
        }
        let tk = &ticks[td];
        let win0 = ticks.iter().position(|x| x.t >= tk.t - 1.0).unwrap_or(0);
        let at_td = tk.hits.iter().any(on);
        let in_window = ticks[win0..=td].iter().any(|x| x.hits.iter().any(on));
        let first = ticks[..=td].iter().position(|x| x.hits.iter().any(on));
        let under = tk
            .hits
            .iter()
            .any(|hh| hh.is_some_and(|(x, _)| x >= tk.rear_x - 0.3 * h && x <= tk.front_x + 0.1 * h));
        under_any += under as u32;
        let speed = if tk.t > 0.0 { (tk.core_x - ticks[0].core_x) / tk.t } else { 0.0 };
        let cat = if in_window {
            "in view"
        } else if first.is_some() {
            "left view"
        } else {
            "never seen"
        };
        let c = by_kind.entry(kind(k)).or_default();
        for c in [c, &mut by_group[group]] {
            match cat {
                "in view" => c.in_view += 1,
                "left view" => c.left += 1,
                _ => c.never += 1,
            }
        }
        let mut s = format!(
            "  v{i:<2} try {t} {:<9} {:<6} {:<5.2}h | t_d {:>5.1}s {:<22} core {:+.2} front foot {:+.2} speed {:.2} h/s | {:<10} at t_d {} | rays",
            if group == 0 { "never" } else { "sometimes" },
            kind(k),
            ob.size / h,
            tk.t,
            how,
            (tk.core_x - ob.x_start) / h,
            (tk.front_x - ob.x_start) / h,
            speed / h,
            cat,
            if at_td { "yes" } else { "no " },
        );
        for hit in &tk.hits {
            match hit {
                Some((x, _)) => {
                    let mark = if on(hit) {
                        "*"
                    } else if *x >= tk.rear_x - 0.3 * h && *x <= tk.front_x + 0.1 * h {
                        "u"
                    } else {
                        ""
                    };
                    s += &format!(" {:+.2}{mark}", (x - ob.x_start) / h);
                }
                None => s += " -",
            }
        }
        if let Some(j) = first {
            let f = &ticks[j];
            let ahead = (ob.x_start - f.front_x) / h;
            let secs = if speed > 0.0 { ahead * h / speed } else { f32::INFINITY };
            first_seen.push((ahead, secs, tk.t - f.t));
            lead.entry(kind(k)).or_default().push(tk.t - f.t);
            s += &format!(
                " | first seen {:.2}h ahead of the front foot = {:.1}s at its speed, {:.1}s before t_d",
                ahead,
                secs,
                tk.t - f.t
            );
        }
        println!("{s}");
    }
    let tot = |c: &Counts| c.in_view + c.left + c.never;
    println!("\n{n_failed} failed tries. Obstacle at the decisive moment:");
    println!("  group          in view  left view  never seen");
    for (name, c) in [("never", &by_group[0]), ("sometimes", &by_group[1])] {
        println!("  {:<14} {:>7}  {:>9}  {:>10}   (of {})", name, c.in_view, c.left, c.never, tot(c));
    }
    for (name, c) in &by_kind {
        println!("  {:<14} {:>7}  {:>9}  {:>10}   (of {})", name, c.in_view, c.left, c.never, tot(c));
    }
    println!(
        "  on open ground (no obstacle within one height of the end): never {}, sometimes {}",
        open_ground[0], open_ground[1]
    );
    println!("  a ray on the ground under or just behind the feet at t_d: {under_any} of {n_failed}");
    for (k, v) in &mut lead {
        v.sort_by(f32::total_cmp);
        println!(
            "  {k}: first sight of the feature {:.1}s before t_d (median of {}; range {:.1}–{:.1}); under 0.6 s (about one stride): {}",
            v[v.len() / 2],
            v.len(),
            v[0],
            v[v.len() - 1],
            v.iter().filter(|&&x| x < 0.6).count()
        );
    }
    if !first_seen.is_empty() {
        let m = first_seen.len() as f32;
        let mean = |f: fn(&(f32, f32, f32)) -> f32| first_seen.iter().map(f).sum::<f32>() / m;
        println!(
            "  first sight (when seen): {:.2} heights ahead of the front foot on average, {:.1}s at the robot's speed, {:.1}s before t_d",
            mean(|x| x.0),
            mean(|x| x.1),
            mean(|x| x.2)
        );
    }

    // 3. Every gap approached, finished tries included: crossed or not, and
    // how early its far edge was first seen before the take-off.
    let mut approached = 0u32;
    let mut crossed_n = 0u32;
    let mut largest: f32 = 0.0;
    let mut smallest_failed = f32::INFINITY;
    let mut leads: Vec<f32> = Vec::new();
    let mut aheads: Vec<f32> = Vec::new();
    let mut unseen = 0u32;
    // Gap widths (heights) in bins of 0.25: [approached, crossed].
    let mut bins: std::collections::BTreeMap<u32, [u32; 2]> = Default::default();
    for (i, _, o) in &runs {
        let lay = tobor_terrain::generate_layout(&vp[*i], &tuning);
        let ticks = &o.ticks;
        let reach = ticks.iter().map(|x| x.front_x).fold(f32::NEG_INFINITY, f32::max);
        for ob in lay.obstacles.iter().filter(|ob| matches!(ob.feature, TerrainFeature::Gap)) {
            if reach < ob.x_start - 0.3 * h {
                continue;
            }
            approached += 1;
            let land = ticks.iter().position(|x| x.foot_touch_x.is_some_and(|fx| fx >= ob.x_end));
            let crossed = land.is_some() || (o.reached && o.final_x > ob.x_end);
            let w = ob.size / h;
            let b = bins.entry((w / 0.25) as u32).or_default();
            b[0] += 1;
            if crossed {
                crossed_n += 1;
                largest = largest.max(w);
                b[1] += 1;
            } else {
                smallest_failed = smallest_failed.min(w);
            }
            let upto = land.unwrap_or(ticks.len());
            let Some(td) = (0..upto)
                .rev()
                .find(|&j| ticks[j].foot_touch_x.is_some_and(|x| x < ob.x_start + 0.02 * h))
            else {
                continue;
            };
            let (lo, hi) = (ob.x_end - 0.05 * h, ob.x_end + 0.3 * h);
            match ticks[..=td]
                .iter()
                .position(|x| x.hits.iter().any(|hh| hh.is_some_and(|(x, _)| x >= lo && x <= hi)))
            {
                Some(j) => {
                    leads.push(ticks[td].t - ticks[j].t);
                    aheads.push((ob.x_start - ticks[j].front_x) / h);
                }
                None => unseen += 1,
            }
        }
    }
    let med = |v: &mut Vec<f32>| {
        v.sort_by(f32::total_cmp);
        if v.is_empty() { f32::NAN } else { v[v.len() / 2] }
    };
    let n_leads = leads.len();
    println!(
        "\nGAPS approached {approached}, crossed {crossed_n}; largest crossed {largest:.2} h; smallest not crossed {:.2} h",
        smallest_failed
    );
    println!(
        "GAPS far edge first seen {:.2} s before take-off (median of {n_leads}), with the gap starting {:.2} h ahead of the front foot (median); not seen before take-off: {unseen}",
        med(&mut leads),
        med(&mut aheads)
    );
    let bins_s: Vec<String> = bins
        .iter()
        .map(|(k, v)| format!("{:.2}-{:.2}h {}/{}", *k as f32 * 0.25, (*k + 1) as f32 * 0.25, v[1], v[0]))
        .collect();
    println!("GAPS crossed/approached by width: {}", bins_s.join(", "));
    let _ = TICK_HZ;
}
