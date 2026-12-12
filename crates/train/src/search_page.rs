//! The self-contained HTML page of a body search (`tobor-train search`):
//! the family tree, every body drawn, the change that made it in plain
//! words, its scores over the rounds, living or retired.

use crate::gait::robot_svg;
use std::collections::BTreeMap;
use std::fmt::Write as _;
use tobor_model::{BodyChange, BodySearchSummary, BodyVariant, RobotSpec};

fn esc(s: &str) -> String {
    s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;")
}

/// One change in plain words.
pub fn change_words(c: &BodyChange) -> String {
    match c {
        BodyChange::Grow { part, onto, joint } => {
            format!("grew a new bone (part {part}) on part {onto}, with a new motor (joint {joint})")
        }
        BodyChange::Remove { part } => format!("removed part {part} with its hinge and sensors"),
        BodyChange::Split { part, new_part, joint } => {
            format!("cut bone {part} in two (new part {new_part}) with a new motor between the halves (joint {joint})")
        }
        BodyChange::CopyLimb { from, part } => format!("copied the limb that starts at part {from} (the copy starts at part {part})"),
        BodyChange::Wheel { part, onto, joint } => format!("added a wheel (part {part}) on part {onto}, on a new spinning motor (joint {joint})"),
        BodyChange::AddSensor { sensor, part } => format!("added a sensor (sensor {sensor}) on part {part}"),
        BodyChange::RemoveSensor { sensor } => format!("removed sensor {sensor}"),
        BodyChange::Resize { part, length, radius } => {
            let mut w = Vec::new();
            if (*length - 1.0).abs() > 1e-4 {
                w.push(format!("{} ×{:.2}", if *length > 1.0 { "longer" } else { "shorter" }, length));
            }
            if (*radius - 1.0).abs() > 1e-4 {
                w.push(format!("{} ×{:.2}", if *radius > 1.0 { "thicker" } else { "thinner" }, radius));
            }
            format!("made part {part} {}", w.join(" and "))
        }
    }
}

fn changes_words(v: &BodyVariant) -> String {
    if v.changes.is_empty() {
        "the design".into()
    } else {
        v.changes.iter().map(change_words).collect::<Vec<_>>().join("; ")
    }
}

/// Scores over the rounds as a small line chart (courses of the validation
/// set: share of tries × courses), the design's dashed for comparison.
fn chart(v: &BodyVariant, design: &BodyVariant, rounds: u32, n: f32) -> String {
    let (w, h, pad) = (260.0f32, 90.0f32, 6.0f32);
    let x = |r: u32| pad + (w - 2.0 * pad) * (r.saturating_sub(1)) as f32 / (rounds.max(2) - 1) as f32;
    let y = |s: f32| h - pad - (h - 2.0 * pad) * (s / n.max(1.0));
    let line = |var: &BodyVariant| {
        var.scores
            .iter()
            .map(|s| format!("{:.1},{:.1}", x(s.round), y(s.score.completion * s.score.n as f32)))
            .collect::<Vec<_>>()
            .join(" ")
    };
    let mut out = format!("<svg width=\"{w}\" height=\"{h}\" class=\"chart\">");
    let _ = write!(out, "<rect x=\"0\" y=\"0\" width=\"{w}\" height=\"{h}\" fill=\"#fafafa\" stroke=\"#ddd\"/>");
    if v.id != design.id {
        let _ = write!(out, "<polyline points=\"{}\" fill=\"none\" stroke=\"#999\" stroke-dasharray=\"3,3\"/>", line(design));
    }
    let _ = write!(out, "<polyline points=\"{}\" fill=\"none\" stroke=\"#3b6fb6\" stroke-width=\"2\"/>", line(v));
    for s in &v.scores {
        let _ = write!(
            out,
            "<circle cx=\"{:.1}\" cy=\"{:.1}\" r=\"2.5\" fill=\"#3b6fb6\"><title>round {}: {:.1} of {} (rank {})</title></circle>",
            x(s.round),
            y(s.score.completion * s.score.n as f32),
            s.round,
            s.score.completion * s.score.n as f32,
            s.score.n,
            s.rank
        );
    }
    out.push_str("</svg>");
    out
}

fn tree(out: &mut String, summary: &BodySearchSummary, robots: &BTreeMap<u32, RobotSpec>, id: u32) {
    let v = &summary.variants[id as usize];
    let status = match v.retired {
        Some(r) => format!("<span class=\"retired\">retired in round {r}</span>"),
        None => "<span class=\"living\">living</span>".into(),
    };
    let last = v
        .scores
        .last()
        .map(|s| format!(" · {:.1} of {} at {} generations, rank {}", s.score.completion * s.score.n as f32, s.score.n, s.generations, s.rank))
        .unwrap_or_default();
    let _ = write!(
        out,
        "<li><a href=\"#body-{id}\">body {id}</a> {status}{last}<br><small>{}</small>",
        esc(&changes_words(v))
    );
    if let Some(r) = robots.get(&id) {
        let _ = write!(out, "<div class=\"thumb\">{}</div>", robot_svg(r, 70.0));
    }
    let kids: Vec<u32> = summary.variants.iter().filter(|c| c.parent == Some(id) && !c.removed).map(|c| c.id).collect();
    if !kids.is_empty() {
        out.push_str("<ul>");
        for k in kids {
            tree(out, summary, robots, k);
        }
        out.push_str("</ul>");
    }
    out.push_str("</li>");
}

/// The page. `title` heads it; `robots` holds every body's robot by id.
pub fn search_html(title: &str, summary: &BodySearchSummary, robots: &BTreeMap<u32, RobotSpec>) -> String {
    let c = &summary.config;
    let design = &summary.variants[0];
    let n = summary
        .variants
        .iter()
        .flat_map(|v| v.scores.iter())
        .map(|s| s.score.n)
        .max()
        .unwrap_or(32) as f32;
    let mut h = String::new();
    let _ = write!(
        h,
        "<!doctype html><html><head><meta charset=\"utf-8\"><meta name=\"viewport\" content=\"width=device-width, initial-scale=1\"><title>{}</title><style>
body{{font:14px/1.45 system-ui,sans-serif;margin:16px;color:#222;background:#fff;max-width:1100px}}
h1{{font-size:20px}} h2{{font-size:16px;margin-top:28px}}
table{{border-collapse:collapse}} td,th{{border:1px solid #ddd;padding:3px 7px;text-align:right}} th{{background:#f3f3f3}}
td.l,th.l{{text-align:left}}
ul.tree,ul.tree ul{{list-style:none;padding-left:22px;border-left:1px dashed #ccc}} ul.tree li{{margin:6px 0}}
.thumb{{display:inline-block;vertical-align:middle}}
.living{{color:#2d7a3a;font-weight:600}} .retired{{color:#999}}
.card{{display:inline-block;vertical-align:top;width:300px;margin:8px;padding:8px;border:1px solid #ddd;border-radius:6px}}
.card.gone{{opacity:.6}}
</style></head><body>",
        esc(title)
    );
    let _ = write!(
        h,
        "<h1>{}</h1><p>{} rounds · up to {} bodies alive · {} generations per round · protected for {} comparisons · {} tries per test course · best now: body {}</p>",
        esc(title),
        summary.round,
        c.variants,
        c.stage_generations,
        c.grace,
        c.tries,
        summary.best
    );

    // Best against the design, round by round.
    h.push_str("<h2>Best body against the design</h2><table><tr><th>round</th><th>generations</th><th class=\"l\">best</th><th>best score</th><th>design score</th></tr>");
    for r in 1..=summary.round {
        let at = |v: &BodyVariant| v.scores.iter().find(|s| s.round == r).copied();
        // Removed bodies (a revert) are left out: the best of the others.
        let best = summary
            .variants
            .iter()
            .filter(|v| !v.removed)
            .filter_map(|v| at(v).map(|s| (v.id, s)))
            .min_by_key(|(_, s)| s.rank);
        let d = at(design);
        if let Some((id, s)) = best {
            let _ = write!(
                h,
                "<tr><td>{r}</td><td>{}</td><td class=\"l\"><a href=\"#body-{id}\">body {id}</a></td><td>{:.1} of {}</td><td>{}</td></tr>",
                s.generations,
                s.score.completion * s.score.n as f32,
                s.score.n,
                d.map(|d| format!("{:.1} of {}", d.score.completion * d.score.n as f32, d.score.n)).unwrap_or_default()
            );
        }
    }
    h.push_str("</table>");

    h.push_str("<h2>Family tree</h2><ul class=\"tree\">");
    tree(&mut h, summary, robots, 0);
    h.push_str("</ul>");

    h.push_str("<h2>Every body</h2><p>Scores: courses of the validation set, as the share of tries finished times the number of courses (dashed: the design).</p>");
    for v in summary.variants.iter().filter(|v| !v.removed) {
        let gone = if v.retired.is_some() { " gone" } else { "" };
        let _ = write!(h, "<div class=\"card{gone}\" id=\"body-{}\"><b>body {}</b>", v.id, v.id);
        match v.parent {
            Some(p) => {
                let _ = write!(h, " · child of <a href=\"#body-{p}\">body {p}</a>, made in round {}", v.born);
            }
            None => h.push_str(" · the design"),
        }
        let _ = write!(
            h,
            "<br>{}<br><small>{}</small><br>",
            match v.retired {
                Some(r) => format!("<span class=\"retired\">retired in round {r}</span>"),
                None => "<span class=\"living\">living</span>".into(),
            },
            esc(&changes_words(v))
        );
        if let Some(r) = robots.get(&v.id) {
            h.push_str(&robot_svg(r, 150.0));
        }
        let _ = write!(
            h,
            "<br><small>{} parts, {} joints, {} sensors · mass {:.1} kg · {:.2} × {:.2} m · motor power {:.0} · trained {} generations</small><br>",
            v.parts, v.joints, v.sensors, v.stats.mass, v.stats.width, v.stats.height, v.stats.power, v.generations
        );
        h.push_str(&chart(v, design, summary.round, n));
        if !v.scores.is_empty() {
            h.push_str("<table><tr><th>round</th><th>gens</th><th>score</th><th>always</th><th>ever</th><th>rank</th></tr>");
            for s in &v.scores {
                let k = s.score.n as f32;
                let _ = write!(
                    h,
                    "<tr><td>{}</td><td>{}</td><td>{:.1}</td><td>{:.0}</td><td>{:.0}</td><td>{}</td></tr>",
                    s.round,
                    s.generations,
                    s.score.completion * k,
                    s.score.always_completion() * k,
                    s.score.ever_completion() * k,
                    s.rank
                );
            }
            h.push_str("</table>");
        }
        h.push_str("</div>");
    }
    h.push_str("</body></html>");
    h
}
