//! Writes `target/terrain-gallery.html`: inline SVG drawings of generated
//! courses for several difficulties, seeds and robot scales, drawn to scale
//! with start/goal markers and a box the robot's height. Moving parts are
//! drawn where they start, with where a platform travels to and where a
//! seesaw turns to.
//!
//! `cargo run -p tobor-terrain --example gallery`

use std::fmt::Write as _;
use std::path::PathBuf;
use std::time::Instant;
use tobor_model::{GenParams, Motion, MovingPart, MoverShape, TerrainFeature, Vec2, validate_course};
use tobor_terrain::{Layout, Tuning, generate_layout};

const WIDTH_PX: f64 = 1100.0;
const LENGTH_SCALES: f32 = 30.0;

fn short(f: TerrainFeature) -> &'static str {
    match f {
        TerrainFeature::Flat => "flat",
        TerrainFeature::Slope => "slope",
        TerrainFeature::Rough => "rough",
        TerrainFeature::Step => "step",
        TerrainFeature::Stairs => "stairs",
        TerrainFeature::Gap => "gap",
        TerrainFeature::Hurdle => "hurdle",
        TerrainFeature::Platform => "platform",
        TerrainFeature::Seesaw => "seesaw",
        TerrainFeature::Loose => "loose",
    }
}

fn svg(layout: &Layout) -> String {
    let c = &layout.course;
    let s = layout.params.scale as f64;
    let pts = &c.terrain[0].points;
    let xmin = pts.first().unwrap().x as f64;
    let xmax = pts.last().unwrap().x as f64;
    let mut ymin = f64::INFINITY;
    let mut ymax = f64::NEG_INFINITY;
    for p in pts {
        ymin = ymin.min(p.y as f64);
        ymax = ymax.max(p.y as f64);
    }
    for m in &c.movers {
        let bb = m.shape.bounds();
        ymax = ymax.max(bb.max.y as f64);
        if let Motion::Slide { travel, .. } = m.motion {
            ymax = ymax.max((bb.max.y + travel.y) as f64);
        }
    }
    ymax = ymax.max(c.start.y as f64 + s * 1.6);
    let pad = 0.3 * s;
    let k = WIDTH_PX / (xmax - xmin);
    // Room above for the labels (14 px).
    let (ymin, ymax) = (ymin - pad, (ymax + pad).max(ymax + 14.0 / k));
    let hpx = ((ymax - ymin) * k).ceil();
    let px = |x: f64| (x - xmin) * k;
    let py = |y: f64| (ymax - y) * k;

    let mut o = String::new();
    let _ = write!(
        o,
        r#"<svg viewBox="0 0 {WIDTH_PX} {hpx}" width="100%" xmlns="http://www.w3.org/2000/svg" class="course">"#
    );
    // Grid: one line per robot scale.
    let mut gx = (xmin / s).ceil() * s;
    while gx <= xmax {
        let _ = write!(o, r#"<line x1="{:.1}" y1="0" x2="{:.1}" y2="{hpx}" class="grid"/>"#, px(gx), px(gx));
        gx += s;
    }
    let mut gy = (ymin / s).ceil() * s;
    while gy <= ymax {
        let _ = write!(o, r#"<line x1="0" y1="{:.1}" x2="{WIDTH_PX}" y2="{:.1}" class="grid"/>"#, py(gy), py(gy));
        gy += s;
    }
    // Ground fill and line.
    let mut path = String::new();
    for (i, p) in pts.iter().enumerate() {
        let _ = write!(path, "{}{:.2},{:.2} ", if i == 0 { "M" } else { "L" }, px(p.x as f64), py(p.y as f64));
    }
    let _ = write!(
        o,
        r#"<path d="{path}L{:.2},{hpx} L0,{hpx} Z" class="earth"/><path d="{path}" class="ground"/>"#,
        px(xmax)
    );
    // Moving parts.
    for m in &c.movers {
        draw_mover(&mut o, m, &px, &py, k);
    }
    // Obstacle labels.
    for ob in &layout.obstacles {
        let mid = (ob.x_start + ob.x_end) as f64 / 2.0;
        let mut top = pts
            .iter()
            .filter(|p| (p.x as f64) >= ob.x_start as f64 - 1e-4 && (p.x as f64) <= ob.x_end as f64 + 1e-4)
            .map(|p| p.y as f64)
            .fold(f64::NEG_INFINITY, f64::max);
        for &id in &ob.movers {
            top = top.max(c.movers[id as usize - 1].shape.bounds().max.y as f64);
        }
        let _ = write!(
            o,
            r#"<text x="{:.1}" y="{:.1}" class="lbl">{} {:.2}</text>"#,
            px(mid),
            py(top) - 6.0,
            short(ob.feature),
            ob.size
        );
    }
    // Robot silhouette: a box the robot's height (and 0.8 scales wide) at the start.
    let (sx, sy) = (c.start.x as f64, c.start.y as f64);
    let _ = write!(
        o,
        r#"<rect x="{:.1}" y="{:.1}" width="{:.1}" height="{:.1}" class="robot"/>"#,
        px(sx - 0.4 * s),
        py(sy + s),
        0.8 * s * k,
        s * k
    );
    // Start and goal.
    let (gx, gy) = (c.goal.x as f64, c.goal.y as f64);
    let _ = write!(
        o,
        r#"<circle cx="{:.1}" cy="{:.1}" r="4" class="start"/><circle cx="{:.1}" cy="{:.1}" r="{:.1}" class="goalr"/><line x1="{:.1}" y1="{:.1}" x2="{:.1}" y2="{:.1}" class="pole"/><path d="M{:.1},{:.1} l14,5 l-14,5 Z" class="flag"/>"#,
        px(sx),
        py(sy),
        px(gx),
        py(gy),
        c.goal_radius as f64 * k,
        px(gx),
        py(gy),
        px(gx),
        py(gy + s),
        px(gx),
        py(gy + s),
    );
    o.push_str("</svg>");
    o
}

/// One shape as SVG: a capsule is a round-capped line as thick as it is.
fn shape_svg(shape: &MoverShape, off: Vec2, class: &str, px: &dyn Fn(f64) -> f64, py: &dyn Fn(f64) -> f64, k: f64) -> String {
    match *shape {
        MoverShape::Capsule { a, b, radius } => format!(
            r#"<line x1="{:.1}" y1="{:.1}" x2="{:.1}" y2="{:.1}" stroke-width="{:.2}" class="{class}"/>"#,
            px((a.x + off.x) as f64),
            py((a.y + off.y) as f64),
            px((b.x + off.x) as f64),
            py((b.y + off.y) as f64),
            (2.0 * radius as f64 * k).max(1.0)
        ),
        MoverShape::Circle { center, radius } => format!(
            r#"<circle cx="{:.1}" cy="{:.1}" r="{:.2}" class="{class}"/>"#,
            px((center.x + off.x) as f64),
            py((center.y + off.y) as f64),
            (radius as f64 * k).max(0.5)
        ),
        MoverShape::Box { .. } => {
            let pts: Vec<String> = shape
                .corners()
                .unwrap_or_default()
                .iter()
                .map(|c| format!("{:.1},{:.1}", px((c.x + off.x) as f64), py((c.y + off.y) as f64)))
                .collect();
            format!(r#"<polygon points="{}" class="{class}"/>"#, pts.join(" "))
        }
    }
}

/// A moving part where it starts; a platform also where it travels to (with
/// an arrow), a seesaw also turned to its lower limit and its pivot.
fn draw_mover(o: &mut String, m: &MovingPart, px: &dyn Fn(f64) -> f64, py: &dyn Fn(f64) -> f64, k: f64) {
    let zero = Vec2::new(0.0, 0.0);
    match m.motion {
        Motion::Slide { travel, period } => {
            o.push_str(&shape_svg(&m.shape, travel, "mover ghost", px, py, k));
            let c = m.shape.center();
            let _ = write!(
                o,
                r#"<line x1="{:.1}" y1="{:.1}" x2="{:.1}" y2="{:.1}" class="travel"><title>slides {:.2} m in {:.1} s and back</title></line>"#,
                px(c.x as f64),
                py(c.y as f64),
                px((c.x + travel.x) as f64),
                py((c.y + travel.y) as f64),
                travel.length(),
                period / 2.0
            );
            o.push_str(&shape_svg(&m.shape, zero, "mover slide", px, py, k));
        }
        Motion::Hinge { pivot, limits, .. } => {
            if let (Some(lim), MoverShape::Capsule { a, b, radius }) = (limits, m.shape) {
                let (sn, cs) = lim.min.sin_cos();
                let rot = |p: Vec2| {
                    let d = p - pivot;
                    Vec2::new(pivot.x + d.x * cs - d.y * sn, pivot.y + d.x * sn + d.y * cs)
                };
                let turned = MoverShape::Capsule { a: rot(a), b: rot(b), radius };
                o.push_str(&shape_svg(&turned, zero, "mover ghost", px, py, k));
            }
            o.push_str(&shape_svg(&m.shape, zero, "mover hinge", px, py, k));
            let _ = write!(o, r#"<circle cx="{:.1}" cy="{:.1}" r="2.5" class="pivot"/>"#, px(pivot.x as f64), py(pivot.y as f64));
        }
        Motion::Turn { .. } => o.push_str(&shape_svg(&m.shape, zero, "mover hinge", px, py, k)),
        Motion::Loose { .. } => o.push_str(&shape_svg(&m.shape, zero, "mover loose", px, py, k)),
    }
}

fn card(layout: &Layout, title: &str) -> String {
    let c = &layout.course;
    let issues = validate_course(c);
    let errs = issues.iter().filter(|i| i.severity == tobor_model::Severity::Error).count();
    let mut kinds: Vec<&str> = layout.obstacles.iter().map(|o| short(o.feature)).collect();
    kinds.sort();
    kinds.dedup();
    format!(
        r#"<div class="card"><div class="hd"><b>{title}</b> <span>{} · {} obstacles ({}) · {} pts{} · net rise {:+.2} m · goal {:.1} m{}</span></div>{}</div>"#,
        c.id,
        layout.obstacles.len(),
        if kinds.is_empty() { "none".to_string() } else { kinds.join(", ") },
        c.point_count(),
        if c.movers.is_empty() { String::new() } else { format!(" · {} moving parts", c.movers.len()) },
        c.goal.y - c.start.y,
        c.goal.x - c.start.x,
        if errs > 0 { format!(" · <em>{errs} validation errors</em>") } else { String::new() },
        svg(layout)
    )
}

fn main() {
    let tuning = Tuning::default();
    let all = TerrainFeature::STATIC.to_vec();
    let seeds = [1u32, 2, 3];
    let diffs = [0.0f32, 0.25, 0.5, 0.75, 1.0];
    let scales = [(0.5f32, "rover-sized, scale 0.5 m"), (1.55f32, "biped-sized, scale 1.55 m")];

    // Timing.
    let n = 20_000;
    let t0 = Instant::now();
    let mut pts = 0usize;
    for i in 0..n {
        let p = GenParams {
            seed: i,
            difficulty: (i % 11) as f32 / 10.0,
            scale: 1.0,
            length: 30.0,
            features: all.clone(),
        };
        pts += tobor_terrain::generate(&p).point_count();
    }
    let per = t0.elapsed().as_secs_f64() / n as f64;
    println!("generated {n} courses (30 scales long): {:.1} µs each, {:.0} points on average", per * 1e6, pts as f64 / n as f64);

    let mut body = String::new();
    for (scale, label) in scales {
        let _ = write!(body, "<h2>{label}</h2>");
        for d in diffs {
            let _ = write!(body, "<h3>difficulty {d:.2}</h3>");
            for seed in seeds {
                let p = GenParams { seed, difficulty: d, scale, length: LENGTH_SCALES * scale, features: all.clone() };
                let l = generate_layout(&p, &tuning);
                body.push_str(&card(&l, &format!("seed {seed}")));
            }
        }
    }
    let _ = write!(body, "<h2>Single features at difficulty 1 (scale 1.55 m)</h2>");
    for f in TerrainFeature::STATIC {
        let p = GenParams { seed: 7, difficulty: 1.0, scale: 1.55, length: LENGTH_SCALES * 1.55, features: vec![f] };
        let l = generate_layout(&p, &tuning);
        body.push_str(&card(&l, &format!("only {}", short(f))));
    }
    let _ = write!(body, "<h2>Moving kinds, one at a time</h2>");
    for f in TerrainFeature::MOVING {
        for (scale, label) in scales {
            let _ = write!(body, "<h3>only {} ({label})</h3>", short(f));
            for d in [0.25f32, 0.5, 0.75, 1.0] {
                let p = GenParams { seed: 7, difficulty: d, scale, length: LENGTH_SCALES * scale, features: vec![f] };
                let l = generate_layout(&p, &tuning);
                body.push_str(&card(&l, &format!("d = {d:.2}")));
            }
        }
    }
    let _ = write!(body, "<h2>Every kind, static and moving (scale 1.0 m)</h2>");
    for d in [0.5f32, 0.75, 1.0] {
        let _ = write!(body, "<h3>difficulty {d:.2}</h3>");
        for seed in seeds {
            let p = GenParams { seed, difficulty: d, scale: 1.0, length: LENGTH_SCALES, features: TerrainFeature::ALL.to_vec() };
            let l = generate_layout(&p, &tuning);
            body.push_str(&card(&l, &format!("seed {seed}")));
        }
    }
    let _ = write!(body, "<h2>Same seed, rising difficulty (seed 11, scale 1.0 m)</h2>");
    for i in 0..=10 {
        let d = i as f32 / 10.0;
        let p = GenParams { seed: 11, difficulty: d, scale: 1.0, length: 30.0, features: all.clone() };
        let l = generate_layout(&p, &tuning);
        body.push_str(&card(&l, &format!("d = {d:.1}")));
    }

    let html = format!(
        r#"<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Terrain gallery</title>
<style>
:root {{ --bg:#f6f4ef; --fg:#222; --muted:#666; --earth:#d9c7a3; --ground:#5b4630; --grid:#0000000f; --card:#fff; }}
@media (prefers-color-scheme: dark) {{ :root {{ --bg:#16181b; --fg:#e8e6e1; --muted:#9a9a9a; --earth:#4a3f2e; --ground:#e0c58f; --grid:#ffffff12; --card:#1f2226; }} }}
body {{ background:var(--bg); color:var(--fg); font:14px/1.4 system-ui,sans-serif; margin:0 auto; padding:16px; max-width:1200px; }}
h2 {{ margin-top:2em; border-bottom:1px solid var(--muted); }}
h3 {{ margin:1.2em 0 .3em; color:var(--muted); font-weight:600; }}
.card {{ background:var(--card); border-radius:6px; padding:6px 8px; margin:6px 0; }}
.hd span {{ color:var(--muted); font-size:12px; }}
.hd em {{ color:#d33; }}
svg.course {{ display:block; margin-top:4px; }}
.grid {{ stroke:var(--grid); stroke-width:1; }}
.earth {{ fill:var(--earth); }}
.ground {{ fill:none; stroke:var(--ground); stroke-width:1.5; stroke-linejoin:round; }}
.robot {{ fill:#3b82f633; stroke:#3b82f6; stroke-width:1; }}
.start {{ fill:#16a34a; }}
.goalr {{ fill:#dc262618; stroke:#dc2626; stroke-dasharray:3 3; }}
.pole {{ stroke:var(--fg); stroke-width:1.5; }}
.flag {{ fill:#dc2626; }}
.lbl {{ font-size:10px; fill:var(--muted); text-anchor:middle; }}
.mover {{ fill:none; stroke-linecap:round; }}
circle.mover {{ stroke:none; }}
.slide {{ stroke:#7c3aed; }} circle.slide {{ fill:#7c3aed; }}
.hinge {{ stroke:#0891b2; }} circle.hinge {{ fill:#0891b2; }}
.loose {{ stroke:#ea580c; }} circle.loose {{ fill:#ea580c; }}
.ghost {{ stroke:var(--muted); stroke-opacity:.35; }} circle.ghost {{ fill:var(--muted); fill-opacity:.35; }}
.travel {{ stroke:#7c3aed; stroke-width:1; stroke-dasharray:4 3; }}
.pivot {{ fill:var(--card); stroke:var(--fg); stroke-width:1; }}
</style></head><body>
<h1>Tobor terrain gallery</h1>
<p>Each drawing is to scale with equal axes; faint grid lines are one robot scale apart. Blue box: the robot's height at the start. Green dot: start. Red flag and dashed circle: goal and goal radius. Labels give each obstacle's main size in metres (height, gap or platform-pit width, amplitude, ramp rise, seesaw raised-end height, or tallest loose object). Moving parts: purple, a sliding platform where it starts, with a dashed line and a faint copy where it travels to; teal, a seesaw at rest with a faint copy at its lower limit and its pivot; orange, loose balls and bars. Courses are {LENGTH_SCALES} scales long. Generation time: {:.1} µs per course.</p>
{body}
</body></html>"#,
        per * 1e6
    );
    let out = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/terrain-gallery.html");
    std::fs::write(&out, html).expect("write gallery");
    println!("wrote {}", out.canonicalize().unwrap_or(out).display());
}
