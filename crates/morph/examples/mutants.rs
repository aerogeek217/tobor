//! Draws chains of structure changes on every starter robot as one
//! self-contained HTML page.
//!
//! ```text
//! cargo run -p tobor-morph --example mutants -- target/mutants.html [chains] [steps]
//! ```

use std::collections::HashSet;
use std::fmt::Write as _;
use tobor_model::{BodyChange, BodySearchConfig, BodyStats, MotorSpec, PartShape, RobotSpec, SensorSpec, Vec2};
use tobor_morph::robot_stats;
use tobor_morph::structure::{describe, mutate};

const CARD_W: f32 = 230.0;
const CARD_H: f32 = 190.0;

fn presets() -> Vec<RobotSpec> {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../presets/robots");
    let mut paths: Vec<_> = std::fs::read_dir(&dir)
        .expect("presets/robots")
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|x| x == "json"))
        .collect();
    paths.sort();
    paths
        .iter()
        .map(|p| serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap())
        .collect()
}

struct Step {
    body: RobotSpec,
    parent: Option<RobotSpec>,
    changes: Vec<BodyChange>,
}

struct View {
    min: Vec2,
    max: Vec2,
    ground: f32,
}

impl View {
    fn scale(&self) -> f32 {
        let w = self.max.x - self.min.x;
        let h = self.max.y - self.min.y;
        (CARD_W / w).min(CARD_H / h)
    }
    fn x(&self, x: f32) -> f32 {
        let s = self.scale();
        let pad = (CARD_W - (self.max.x - self.min.x) * s) * 0.5;
        pad + (x - self.min.x) * s
    }
    fn y(&self, y: f32) -> f32 {
        let s = self.scale();
        let pad = (CARD_H - (self.max.y - self.min.y) * s) * 0.5;
        CARD_H - pad - (y - self.min.y) * s
    }
}

fn esc(s: &str) -> String {
    s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;")
}

/// Parts, sensors and the ghost of what the newest change removed.
fn highlights(step: &Step) -> (HashSet<u32>, HashSet<u32>) {
    let mut parts = HashSet::new();
    let mut sensors = HashSet::new();
    let Some(parent) = &step.parent else { return (parts, sensors) };
    for p in &step.body.parts {
        if parent.part(p.id).is_none() {
            parts.insert(p.id);
        }
    }
    for c in &step.changes {
        match *c {
            BodyChange::Resize { part, .. } => {
                parts.insert(part);
            }
            BodyChange::Split { part, new_part, .. } => {
                parts.insert(part);
                parts.insert(new_part);
            }
            BodyChange::AddSensor { sensor, .. } => {
                sensors.insert(sensor);
            }
            _ => {}
        }
    }
    (parts, sensors)
}

fn shape_svg(out: &mut String, v: &View, shape: &PartShape, fill: &str, stroke: &str, extra: &str) {
    let s = v.scale();
    match *shape {
        PartShape::Capsule { a, b, radius } => {
            let w = (2.0 * radius * s).max(1.5);
            // Outline: a wider line underneath, then the fill.
            let _ = write!(
                out,
                r#"<line x1="{:.1}" y1="{:.1}" x2="{:.1}" y2="{:.1}" stroke="{stroke}" stroke-width="{:.1}" stroke-linecap="round" {extra}/>"#,
                v.x(a.x),
                v.y(a.y),
                v.x(b.x),
                v.y(b.y),
                w + 2.0
            );
            let _ = write!(
                out,
                r#"<line x1="{:.1}" y1="{:.1}" x2="{:.1}" y2="{:.1}" stroke="{fill}" stroke-width="{:.1}" stroke-linecap="round" {extra}/>"#,
                v.x(a.x),
                v.y(a.y),
                v.x(b.x),
                v.y(b.y),
                w
            );
        }
        PartShape::Circle { center, radius } => {
            let _ = write!(
                out,
                r#"<circle cx="{:.1}" cy="{:.1}" r="{:.1}" fill="{fill}" stroke="{stroke}" stroke-width="1.5" {extra}/>"#,
                v.x(center.x),
                v.y(center.y),
                (radius * s).max(1.0)
            );
        }
    }
}

fn body_svg(step: &Step, v: &View) -> String {
    let r = &step.body;
    let (hl_parts, hl_sensors) = highlights(step);
    let mut o = String::new();
    let _ = write!(
        o,
        r#"<svg viewBox="0 0 {CARD_W} {CARD_H}" width="{CARD_W}" height="{CARD_H}" xmlns="http://www.w3.org/2000/svg">"#
    );
    // Ground at the design's lowest point.
    let gy = v.y(v.ground);
    let _ = write!(o, r##"<line x1="0" y1="{gy:.1}" x2="{CARD_W}" y2="{gy:.1}" stroke="#c9c2b4" stroke-width="1"/>"##);
    // Mirror line.
    if let Some(core) = r.part(r.core) {
        let xc = v.x(core.shape.center().x);
        let _ = write!(
            o,
            r##"<line x1="{xc:.1}" y1="0" x2="{xc:.1}" y2="{CARD_H}" stroke="#d9d3c7" stroke-width="1" stroke-dasharray="3 3"/>"##
        );
    }
    // Rangefinder rays first (under the parts).
    let ray_max = 0.45 * (v.max.x - v.min.x).max(v.max.y - v.min.y);
    for s in &r.sensors {
        if let SensorSpec::Rangefinder { id, origin, angle, range, .. } = *s {
            let len = range.min(ray_max);
            let end = origin + Vec2::new(angle.cos(), angle.sin()) * len;
            let (col, w) = if hl_sensors.contains(&id) { ("#e8590c", 2.2) } else { ("#7a9cc6", 1.0) };
            let _ = write!(
                o,
                r#"<line x1="{:.1}" y1="{:.1}" x2="{:.1}" y2="{:.1}" stroke="{col}" stroke-width="{w}" stroke-dasharray="4 3"/>"#,
                v.x(origin.x),
                v.y(origin.y),
                v.x(end.x),
                v.y(end.y)
            );
        }
    }
    // Ghosts of removed parts.
    if let Some(parent) = &step.parent {
        for p in &parent.parts {
            if r.part(p.id).is_none() {
                shape_svg(&mut o, v, &p.shape, "none", "#d6336c", r#"stroke-dasharray="3 2" opacity="0.8""#);
            }
        }
        for s in &parent.sensors {
            if let SensorSpec::Rangefinder { id, origin, angle, range, .. } = *s
                && !r.sensors.iter().any(|x| x.id() == id)
            {
                let end = origin + Vec2::new(angle.cos(), angle.sin()) * range.min(ray_max);
                let _ = write!(
                    o,
                    r##"<line x1="{:.1}" y1="{:.1}" x2="{:.1}" y2="{:.1}" stroke="#d6336c" stroke-width="2" stroke-dasharray="1 3"/>"##,
                    v.x(origin.x),
                    v.y(origin.y),
                    v.x(end.x),
                    v.y(end.y)
                );
            }
        }
    }
    // Parts: wheels and other parts, the core darker, changed ones orange.
    for p in &r.parts {
        let (fill, stroke) = if hl_parts.contains(&p.id) {
            ("#ffa94d", "#d9480f")
        } else if p.id == r.core {
            ("#495d78", "#26324a")
        } else if matches!(p.shape, PartShape::Circle { .. }) {
            ("#b8c4d4", "#56667d")
        } else {
            ("#d5dde8", "#56667d")
        };
        shape_svg(&mut o, v, &p.shape, fill, stroke, "");
    }
    // Core marker.
    if let Some(core) = r.part(r.core) {
        let c = core.shape.center();
        let _ = write!(
            o,
            r##"<text x="{:.1}" y="{:.1}" font-size="10" font-weight="700" fill="#fff" text-anchor="middle" dominant-baseline="central">C</text>"##,
            v.x(c.x),
            v.y(c.y)
        );
    }
    // Contact sensors: a green square at the part's lowest point.
    for s in &r.sensors {
        if let SensorSpec::Contact { id, part } = *s
            && let Some(p) = r.part(part)
        {
            let low = match p.shape {
                PartShape::Capsule { a, b, radius } => {
                    let q = if a.y < b.y { a } else { b };
                    Vec2::new(q.x, q.y - radius)
                }
                PartShape::Circle { center, radius } => Vec2::new(center.x, center.y - radius),
            };
            let (col, size) = if hl_sensors.contains(&id) { ("#e8590c", 7.0) } else { ("#2f9e44", 5.0) };
            let _ = write!(
                o,
                r##"<rect x="{:.1}" y="{:.1}" width="{size}" height="{size}" fill="{col}" stroke="#fff" stroke-width="0.8"/>"##,
                v.x(low.x) - size * 0.5,
                v.y(low.y) - size * 0.5
            );
        }
    }
    // Hinges.
    for j in &r.joints {
        let (x, y) = (v.x(j.anchor.x), v.y(j.anchor.y));
        let new = step.parent.as_ref().is_some_and(|p| p.joint(j.id).is_none());
        let ring = if new { "#d9480f" } else { "#1b2433" };
        match j.motor {
            MotorSpec::Servo { .. } => {
                let _ = write!(
                    o,
                    r##"<circle cx="{x:.1}" cy="{y:.1}" r="3.2" fill="#fff" stroke="{ring}" stroke-width="1.6"/>"##
                );
            }
            MotorSpec::Spin { .. } => {
                let _ = write!(
                    o,
                    r##"<circle cx="{x:.1}" cy="{y:.1}" r="4" fill="#fff" stroke="{ring}" stroke-width="1.6"/><circle cx="{x:.1}" cy="{y:.1}" r="1.4" fill="{ring}"/>"##
                );
            }
            MotorSpec::Passive { .. } => {
                let _ = write!(
                    o,
                    r##"<circle cx="{x:.1}" cy="{y:.1}" r="2.4" fill="#adb5bd" stroke="{ring}" stroke-width="1"/>"##
                );
            }
        }
    }
    o.push_str("</svg>");
    o
}

fn stats_line(s: &BodyStats, d: &BodyStats, cfg: &BodySearchConfig) -> String {
    let b = cfg.budget;
    // Red near a bound the body could break (power always sits at the
    // design's when the power budget is 1, so it is never flagged).
    let flag = |x: f32, hi: f32| if x > hi * 0.98 || x < 1.0 / hi * 1.02 && hi > 1.0 { " at-limit" } else { "" };
    let mass = s.mass / d.mass;
    let w = s.width / d.width;
    let h = s.height / d.height;
    let p = if d.power > 0.0 { s.power / d.power } else { 0.0 };
    format!(
        r#"<span class="st{}">mass {:.1} kg ({mass:.2}x)</span> <span class="st{}">size {:.2}x{:.2} m ({w:.2}x, {h:.2}x)</span> <span class="st{}">power {:.0} ({p:.2}x)</span>"#,
        flag(mass, b.mass),
        s.mass,
        if w.max(h) > b.size * 0.98 { " at-limit" } else { "" },
        s.width,
        s.height,
        "",
        s.power
    )
}

fn card(step: &Step, n: usize, v: &View, design: &RobotSpec, cfg: &BodySearchConfig) -> String {
    let ds = robot_stats(design);
    let s = robot_stats(&step.body);
    let title = if step.parent.is_none() {
        "the design".to_string()
    } else {
        let words: Vec<String> = step.changes.iter().map(describe).collect();
        format!("{n}. {}", words.join("; and "))
    };
    let r = &step.body;
    format!(
        r#"<figure class="card{}">{}<figcaption><b>{}</b><br>{}<br><span class="counts">{} parts, {} joints ({} motors), {} sensors</span></figcaption></figure>"#,
        if step.parent.is_none() { " design" } else { "" },
        body_svg(step, v),
        esc(&title),
        stats_line(&s, &ds, cfg),
        r.parts.len(),
        r.joints.len(),
        r.driven_joint_count(),
        r.sensors.len()
    )
}

fn main() {
    let mut args = std::env::args().skip(1);
    let path = args.next().unwrap_or_else(|| "target/mutants.html".into());
    let chains: u64 = args.next().and_then(|s| s.parse().ok()).unwrap_or(4);
    let steps: usize = args.next().and_then(|s| s.parse().ok()).unwrap_or(8);
    let cfg = BodySearchConfig::default();

    let mut html = String::new();
    html.push_str(
        r#"<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Tobor mutants</title><style>
:root{--bg:#f7f5f0;--ink:#1b2433;--muted:#6b7280;--card:#fff;--line:#e3ded3}
body{margin:0;padding:24px 16px;background:var(--bg);color:var(--ink);font:14px/1.4 system-ui,-apple-system,"Segoe UI",sans-serif}
h1{font-size:22px;margin:0 0 4px}h2{font-size:18px;margin:32px 0 6px}
.lede{color:var(--muted);max-width:70ch;margin:0 0 12px}
.legend{display:flex;flex-wrap:wrap;gap:14px;align-items:center;font-size:12.5px;color:var(--muted);margin:8px 0 4px}
.legend svg{vertical-align:middle}
.row{display:flex;gap:10px;overflow-x:auto;padding:6px 0 10px}
.chain-label{font-size:12px;color:var(--muted);margin-top:10px}
.card{flex:0 0 auto;margin:0;background:var(--card);border:1px solid var(--line);border-radius:8px;padding:6px;width:236px}
.card.design{border-color:#495d78;box-shadow:0 0 0 1px #495d78 inset}
figcaption{font-size:11.5px;line-height:1.35;margin-top:4px}
figcaption b{font-weight:600}
.st{color:var(--muted)}.st.at-limit{color:#c92a2a;font-weight:600}
.counts{color:var(--muted)}
</style></head><body>
<h1>Structure changes on the starter robots</h1>
"#,
    );
    let _ = write!(
        html,
        r#"<p class="lede">Each row is one chain of successive changes made by <code>tobor_morph::structure::mutate</code> with the default body-search settings (mirroring on, wheels off, at most {} new parts; budgets: size at most {:.1}x the design, mass {:.2}x to {:.1}x, motor power at most {:.1}x). Every picture of a robot is drawn at the same scale. Ratios in captions are against the design; red means within 2 % of a size or mass bound. Orange marks what the newest change made or reshaped; dashed red, what it removed.</p>"#,
        cfg.max_new_parts,
        cfg.budget.size,
        1.0 / cfg.budget.mass,
        cfg.budget.mass,
        cfg.budget.power
    );
    html.push_str(
        r##"<div class="legend">
<span><svg width="34" height="14"><line x1="5" y1="7" x2="29" y2="7" stroke="#26324a" stroke-width="10" stroke-linecap="round"/><line x1="5" y1="7" x2="29" y2="7" stroke="#495d78" stroke-width="8" stroke-linecap="round"/></svg> core (C)</span>
<span><svg width="34" height="14"><line x1="5" y1="7" x2="29" y2="7" stroke="#56667d" stroke-width="8" stroke-linecap="round"/><line x1="5" y1="7" x2="29" y2="7" stroke="#d5dde8" stroke-width="6" stroke-linecap="round"/></svg> part</span>
<span><svg width="34" height="14"><line x1="5" y1="7" x2="29" y2="7" stroke="#d9480f" stroke-width="8" stroke-linecap="round"/><line x1="5" y1="7" x2="29" y2="7" stroke="#ffa94d" stroke-width="6" stroke-linecap="round"/></svg> new or changed by this step</span>
<span><svg width="34" height="14"><line x1="5" y1="7" x2="29" y2="7" stroke="#d6336c" stroke-width="6" stroke-linecap="round" stroke-dasharray="3 2" fill="none"/></svg> removed by this step</span>
<span><svg width="14" height="14"><circle cx="7" cy="7" r="3.2" fill="#fff" stroke="#1b2433" stroke-width="1.6"/></svg> servo</span>
<span><svg width="14" height="14"><circle cx="7" cy="7" r="4" fill="#fff" stroke="#1b2433" stroke-width="1.6"/><circle cx="7" cy="7" r="1.4" fill="#1b2433"/></svg> spin motor</span>
<span><svg width="14" height="14"><circle cx="7" cy="7" r="3.2" fill="#fff" stroke="#d9480f" stroke-width="1.6"/></svg> new hinge</span>
<span><svg width="34" height="14"><line x1="3" y1="7" x2="31" y2="7" stroke="#7a9cc6" stroke-dasharray="4 3"/></svg> rangefinder (ray drawn short)</span>
<span><svg width="14" height="14"><rect x="4" y="4" width="6" height="6" fill="#2f9e44"/></svg> contact sensor</span>
<span><svg width="14" height="14"><line x1="7" y1="0" x2="7" y2="14" stroke="#d9d3c7" stroke-dasharray="3 3"/></svg> mirror line</span>
</div>
"##,
    );

    for design in presets() {
        let mut rows: Vec<Vec<Step>> = Vec::new();
        for c in 0..chains {
            let mut body = design.clone();
            let mut row = Vec::new();
            for s in 0..steps {
                let seed = (c + 1) * 7919 + s as u64 * 104_729;
                let Some(m) = mutate(&design, &body, &cfg, seed) else {
                    break;
                };
                row.push(Step { parent: Some(body.clone()), body: m.robot.clone(), changes: m.changes });
                body = m.robot;
            }
            rows.push(row);
        }
        // One view for every picture of this robot.
        let mut min = Vec2::new(f32::INFINITY, f32::INFINITY);
        let mut max = Vec2::new(f32::NEG_INFINITY, f32::NEG_INFINITY);
        let mut include = |r: &RobotSpec| {
            let bb = r.bounds();
            min = Vec2::new(min.x.min(bb.min.x), min.y.min(bb.min.y));
            max = Vec2::new(max.x.max(bb.max.x), max.y.max(bb.max.y));
        };
        include(&design);
        for row in &rows {
            for s in row {
                include(&s.body);
                if let Some(p) = &s.parent {
                    include(p);
                }
            }
        }
        let pad = 0.06 * (max.x - min.x).max(max.y - min.y);
        let view = View {
            min: Vec2::new(min.x - pad, min.y - pad),
            max: Vec2::new(max.x + pad, max.y + pad),
            ground: design.bounds().min.y,
        };
        let _ = write!(html, "<h2>{}</h2>", esc(&design.name));
        let design_step = Step { body: design.clone(), parent: None, changes: Vec::new() };
        for (c, row) in rows.iter().enumerate() {
            let _ = write!(html, r#"<div class="chain-label">chain {}</div><div class="row">"#, c + 1);
            html.push_str(&card(&design_step, 0, &view, &design, &cfg));
            for (n, step) in row.iter().enumerate() {
                html.push_str(&card(step, n + 1, &view, &design, &cfg));
            }
            if row.len() < steps {
                html.push_str(r#"<p class="chain-label">no allowed change fitted</p>"#);
            }
            html.push_str("</div>");
        }
    }
    html.push_str("</body></html>\n");
    if let Some(dir) = std::path::Path::new(&path).parent() {
        let _ = std::fs::create_dir_all(dir);
    }
    std::fs::write(&path, html).expect("write the page");
    println!("wrote {path}");
}
