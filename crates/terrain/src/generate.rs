//! The generator proper. Everything here works in units of robot scale; the
//! result is multiplied by the scale only at the very end, which makes the
//! geometry exactly `scale ×` a function of the scale-free inputs.

use crate::rng::{Rng, mix};
use crate::tuning::Tuning;
use tobor_model::{CourseRole, CourseSpec, GenParams, Polyline, TerrainFeature, Vec2};

/// Obstacle kinds in canonical order (everything but `Flat`).
const KINDS: [TerrainFeature; 6] = [
    TerrainFeature::Slope,
    TerrainFeature::Rough,
    TerrainFeature::Step,
    TerrainFeature::Stairs,
    TerrainFeature::Gap,
    TerrainFeature::Hurdle,
];

/// Largest total horizontal extent of a course, metres (validation allows
/// |coordinate| ≤ 2000).
const MAX_EXTENT_M: f64 = 1800.0;
/// Course length in scales is quantised to this step so that tiny rounding
/// differences in `length / scale` never change a discrete decision.
const LENGTH_QUANTUM: f64 = 1.0 / 64.0;
/// Points closer than this (in scales) are merged.
const MIN_SEGMENT: f64 = 1e-3;
/// Hard ceiling on obstacle attempts per course (also bounds point count).
const MAX_SLOTS: usize = 4096;

/// [`GenParams`] after clamping, in the scale-free form the generator uses.
#[derive(Debug, Clone, PartialEq)]
pub struct NormalizedParams {
    pub seed: u32,
    /// In [0, 1].
    pub difficulty: f32,
    /// Metres, in [0.1, 10].
    pub scale: f32,
    /// Start-to-goal distance in robot scales (quantised to 1/64).
    pub length_scales: f64,
    /// Allowed obstacle kinds, canonical order, never containing `Flat`.
    pub features: Vec<TerrainFeature>,
}

impl NormalizedParams {
    /// Clamp out-of-range params to sane values. Never panics.
    ///
    /// - difficulty: NaN → 0, then clamped to [0, 1];
    /// - scale: non-finite → 1, then clamped to [0.1, 10] (as `RobotSpec::scale`);
    /// - length: non-finite or ≤ 0 → 30 scales; then at least 3 scales and
    ///   1 m, at most 500 scales and short enough to stay inside the course
    ///   extent limit;
    /// - features: duplicates and `Flat` dropped; order is irrelevant.
    pub fn new(p: &GenParams, t: &Tuning) -> Self {
        let difficulty = if p.difficulty.is_nan() { 0.0 } else { p.difficulty.clamp(0.0, 1.0) };
        let scale = if p.scale.is_finite() { p.scale.clamp(0.1, 10.0) } else { 1.0 };
        let s = scale as f64;
        let raw = if p.length.is_finite() && p.length > 0.0 {
            p.length as f64 / s
        } else {
            30.0
        };
        let lo = 3.0f64.max(1.0 / s);
        let hi = (MAX_EXTENT_M / s - t.back_margin - t.front_margin).min(500.0).max(lo);
        let len = raw.clamp(lo, hi);
        let length_scales = ((len / LENGTH_QUANTUM).round() * LENGTH_QUANTUM).clamp(lo, hi);
        let features = KINDS.iter().copied().filter(|k| p.features.contains(k)).collect();
        NormalizedParams { seed: p.seed, difficulty, scale, length_scales, features }
    }
}

/// One placed obstacle, in metres, for inspection, labelling and tests.
#[derive(Debug, Clone, PartialEq)]
pub struct Obstacle {
    pub feature: TerrainFeature,
    /// Horizontal extent of the obstacle's geometry, metres.
    pub x_start: f32,
    pub x_end: f32,
    /// Fraction of the tuned difficulty-1 maximum, in (0, 1]:
    /// `magnitude(difficulty) × f` (see [`Tuning::magnitude_curve`]).
    pub intensity: f32,
    /// Main dimension, metres: step / riser / hurdle height, gap width, rough
    /// amplitude, or (for slopes) the rise of the first ramp.
    pub size: f32,
    /// Net change in ground height across the obstacle, metres.
    pub rise: f32,
}

/// A generated course plus the list of obstacles it contains.
#[derive(Debug, Clone, PartialEq)]
pub struct Layout {
    pub course: CourseSpec,
    pub obstacles: Vec<Obstacle>,
    pub params: NormalizedParams,
}

struct UnitObstacle {
    feature: TerrainFeature,
    x0: f64,
    x1: f64,
    intensity: f64,
    size: f64,
    rise: f64,
}

/// Ground under construction, in scales.
struct Ground {
    pts: Vec<(f64, f64)>,
    x: f64,
    h: f64,
}

impl Ground {
    fn to(&mut self, x: f64, y: f64) {
        self.pts.push((x, y));
        self.x = x;
        self.h = y;
    }
}

/// Per-course choices that shape the whole course ("style").
struct Style {
    /// Allowed kinds, shuffled; the first `active` ones are in use.
    order: Vec<TerrainFeature>,
    active: usize,
    spacing_mode: u8,
    spacing_factor: f64,
    /// How strongly magnitudes grow along the course (easier first).
    ramp: f64,
    /// Target net elevation at the goal, in scales.
    net_target: f64,
    run_up: f64,
    repeat_prob: f64,
}

pub(crate) fn layout(params: &GenParams, tuning: &Tuning) -> Layout {
    let t = tuning.sanitized();
    let p = NormalizedParams::new(params, &t);
    let d = p.difficulty as f64;
    let len = p.length_scales;
    let key = mix(0x7062_6f74_5f74_6572 ^ p.seed as u64);

    // ---- course-level style (independent of difficulty where possible) ----
    let mut crng = Rng::derive(key, 1);
    let mut order = p.features.clone();
    for i in (1..order.len()).rev() {
        let j = crng.below(i + 1);
        order.swap(i, j);
    }
    let variety = crng.range(0.75, 1.2);
    let n = order.len();
    let active = ((d * n as f64 * variety).ceil() as usize).clamp(1, n.max(1));
    let spacing_mode = crng.below(4) as u8;
    let spacing_factor = crng.range(0.8, 1.25);
    let ramp = crng.range(0.0, 0.5);
    let hmax = t.max_elevation.min(len * t.max_elevation_per_length);
    let net_u = crng.range(-1.0, 1.0);
    // Some courses end level, others climb or descend substantially.
    let net_target = if crng.chance(0.2) { 0.0 } else { net_u * hmax * d };
    let run_up = crng.range(t.run_up_min, t.run_up_max);
    let repeat_prob = crng.range(0.1, 0.4);
    let style = Style { order, active, spacing_mode, spacing_factor, ramp, net_target, run_up, repeat_prob };

    // ---- layout ----
    let mut g = Ground { pts: vec![(-t.back_margin, 0.0)], x: -t.back_margin, h: 0.0 };
    g.to(0.0, 0.0);
    let mut obstacles: Vec<UnitObstacle> = Vec::new();
    let end_limit = len - t.goal_pad;
    let mut x = style.run_up;
    let mut last_end = 0.0f64;
    let mut prev: Option<TerrainFeature> = None;
    let mut misfits = 0;

    if n > 0 && d > 0.0 {
        for slot in 0..MAX_SLOTS {
            if x >= end_limit || misfits >= 3 {
                break;
            }
            let mut r = Rng::derive(key, 1000 + slot as u64);
            // Draws common to every kind, always in the same order so a slot
            // looks alike across difficulties.
            let u_kind = r.unit();
            let u_repeat = r.unit();
            let u_mag = r.unit();
            let u_space = r.unit();
            let u_space2 = r.unit();

            let kind = match prev {
                Some(pk) if u_repeat < style.repeat_prob && style.order[..style.active].contains(&pk) => pk,
                _ => style.order[((u_kind * style.active as f64) as usize).min(style.active - 1)],
            };

            let progress = (x / len).clamp(0.0, 1.0);
            let floor = t.magnitude_floor;
            let base = floor + (1.0 - floor) * u_mag;
            let frac = (base + style.ramp * (2.0 * progress - 1.0)).clamp(floor, 1.0);
            let m = magnitude(d, t.magnitude_curve) * frac;

            // Pre-obstacle run-up for gaps.
            let mut ox = x;
            if kind == TerrainFeature::Gap {
                ox = ox.max(last_end + 1.2);
            }
            if ox >= end_limit {
                break;
            }

            let target_h = style.net_target * progress;
            let snapshot = (g.pts.len(), g.x, g.h);
            g.to(ox, g.h);
            let h0 = g.h;
            let built = build(kind, m, &mut r, &mut g, &t, hmax, target_h, d);
            let post = if kind == TerrainFeature::Gap { 1.5 } else { t.min_flat };
            match built {
                Some(size) if g.x + post <= end_limit => {
                    obstacles.push(UnitObstacle {
                        feature: kind,
                        x0: ox,
                        x1: g.x,
                        intensity: m,
                        size,
                        rise: g.h - h0,
                    });
                    last_end = g.x;
                    prev = Some(kind);
                    misfits = 0;
                    let base_sp = t.spacing_easy + (t.spacing_hard - t.spacing_easy) * d;
                    let mode_mult = match style.spacing_mode {
                        0 => 0.7 + 0.6 * u_space,
                        1 => {
                            if u_space < 0.3 { 1.8 + 1.2 * u_space2 } else { 0.4 + 0.4 * u_space2 }
                        }
                        2 => (1.5 - 0.9 * progress) * (0.8 + 0.4 * u_space),
                        _ => 0.4 + 1.5 * u_space,
                    };
                    let sp = (base_sp * style.spacing_factor * mode_mult).max(post).max(t.min_flat);
                    x = g.x + sp;
                }
                Some(_) => {
                    // Does not fit before the goal pad: undo and try another.
                    g.pts.truncate(snapshot.0);
                    g.x = snapshot.1;
                    g.h = snapshot.2;
                    misfits += 1;
                }
                None => {
                    // Too small to matter at this difficulty: leave it flat.
                    g.pts.truncate(snapshot.0);
                    g.x = snapshot.1;
                    g.h = snapshot.2;
                    let base_sp = t.spacing_easy + (t.spacing_hard - t.spacing_easy) * d;
                    x = ox + base_sp * style.spacing_factor * (0.7 + 0.6 * u_space);
                }
            }
        }
    }

    let goal_h = g.h;
    g.to(len, goal_h);
    g.to(len + t.front_margin, goal_h);
    let pts = clean(g.pts);

    // ---- to metres ----
    let s = p.scale;
    let m = |v: f64| (v as f32) * s;
    let course_pts: Vec<Vec2> = pts.iter().map(|&(x, y)| Vec2::new(m(x), m(y))).collect();
    let goal_radius = (t.goal_radius_frac * s).max(t.goal_radius_min_m);
    let dpct = (p.difficulty * 100.0).round() as u32;
    let mut fmask = 0u64;
    for (i, k) in KINDS.iter().enumerate() {
        if p.features.contains(k) {
            fmask |= 1 << i;
        }
    }
    let tag = mix(key ^ mix(p.length_scales.to_bits()) ^ mix((p.scale.to_bits() as u64) << 8 | fmask)
        ^ mix(p.difficulty.to_bits() as u64 + 77)) as u32;
    let course = CourseSpec {
        id: format!("gen-s{}-d{:03}-{:08x}", p.seed, dpct, tag),
        name: format!("Generated · seed {} · difficulty {:.2}", p.seed, p.difficulty),
        terrain: vec![Polyline { points: course_pts }],
        start: Vec2::new(m(0.0), m(0.0)),
        goal: Vec2::new(m(len), m(goal_h)),
        goal_radius,
        role: CourseRole::Train,
    };
    let obstacles = obstacles
        .into_iter()
        .map(|o| Obstacle {
            feature: o.feature,
            x_start: m(o.x0),
            x_end: m(o.x1),
            intensity: o.intensity as f32,
            size: m(o.size),
            rise: m(o.rise),
        })
        .collect();
    Layout { course, obstacles, params: p }
}

/// Obstacle magnitude at difficulty `d` as a fraction of the difficulty-1
/// maxima: `(1 − c) · d + c · d²` (see [`Tuning::magnitude_curve`]).
pub(crate) fn magnitude(d: f64, c: f64) -> f64 {
    (1.0 - c) * d + c * d * d
}

/// Decide whether an obstacle that changes height by `rise` should go up.
/// Keeps elevation inside ±`hmax` and drifts toward `target`.
fn choose_up(h: f64, rise: f64, hmax: f64, target: f64, u: f64) -> bool {
    let too_high = h + rise > hmax;
    let too_low = h - rise < -hmax;
    match (too_high, too_low) {
        (true, false) => false,
        (false, true) => true,
        (true, true) => h < 0.0,
        (false, false) => {
            let z = (target - h) / (0.5 + rise);
            u < 0.5 + 0.4 * z / (1.0 + z.abs())
        }
    }
}

fn smoothstep(t: f64) -> f64 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Value noise in [-1, 1] over lattice `vals` with cell size `cell`.
fn value_noise(vals: &[f64], cell: f64, s: f64) -> f64 {
    let f = s / cell;
    let i = f as usize;
    let a = vals.get(i).copied().unwrap_or(0.0);
    let b = vals.get(i + 1).copied().unwrap_or(a);
    a + (b - a) * smoothstep(f - i as f64)
}

/// Append one obstacle starting at the ground's current point. Returns its
/// main dimension, or `None` if it would be too small to matter.
#[allow(clippy::too_many_arguments)]
fn build(
    kind: TerrainFeature,
    m: f64,
    r: &mut Rng,
    g: &mut Ground,
    t: &Tuning,
    hmax: f64,
    target: f64,
    d: f64,
) -> Option<f64> {
    let u_dir = r.unit();
    match kind {
        TerrainFeature::Step => {
            let u_h = r.range(0.85, 1.0);
            // Decide direction with the larger (down) size so limits hold.
            let up = choose_up(g.h, t.step_up_max * m, hmax, target, u_dir);
            let hgt = if up { t.step_up_max } else { t.step_down_max } * m * u_h;
            if hgt < t.min_feature {
                return None;
            }
            let (x, h) = (g.x, g.h);
            g.to(x, if up { h + hgt } else { h - hgt });
            Some(hgt)
        }
        TerrainFeature::Stairs => {
            let n_max = 2 + ((t.stairs_steps_max - 2) as f64 * d).round() as usize;
            let n = 2 + r.below(n_max - 1);
            let riser = t.stairs_riser_max * m;
            if riser < t.min_feature {
                return None;
            }
            let tread = t.stairs_tread_easy + (t.stairs_tread_hard - t.stairs_tread_easy) * d;
            let up = choose_up(g.h, riser * n as f64, hmax, target, u_dir);
            let sign = if up { 1.0 } else { -1.0 };
            for i in 0..n {
                let ri = (riser * r.range(0.85, 1.15)).clamp(t.min_feature, t.stairs_riser_max);
                let (x, h) = (g.x, g.h);
                g.to(x, h + sign * ri);
                if i + 1 < n {
                    let ti = tread * r.range(0.8, 1.2);
                    g.to(x + ti, g.h);
                }
            }
            Some(riser)
        }
        TerrainFeature::Slope => {
            let shape = r.below(3);
            let grade = t.slope_grade_max * m;
            let l1 = r.range(t.slope_len_min, t.slope_len_max);
            let rise1 = grade * l1;
            if rise1 < t.min_feature {
                return None;
            }
            let plateau = if r.chance(0.3) { 0.0 } else { r.range(0.5, 3.0) };
            let l2 = r.range(t.slope_len_min, t.slope_len_max);
            let g2 = grade * r.range(0.6, 1.0);
            // Second leg's rise varies so hills change net elevation too.
            let rise2 = (g2 * l2).max(t.min_feature);
            let (x, h) = (g.x, g.h);
            match shape {
                0 => {
                    let up = choose_up(h, rise1, hmax, target, u_dir);
                    g.to(x + l1, if up { h + rise1 } else { h - rise1 });
                }
                _ => {
                    // Hill (up then down) or valley (down then up).
                    let up_first = if shape == 1 {
                        h + rise1 <= hmax || h - rise1 < -hmax
                    } else {
                        h - rise1 < -hmax
                    };
                    let s1 = if up_first { 1.0 } else { -1.0 };
                    let mid = h + s1 * rise1;
                    g.to(x + l1, mid);
                    if plateau > 0.0 {
                        g.to(x + l1 + plateau, mid);
                    }
                    let end = mid - s1 * rise2;
                    let end = end.clamp(-hmax, hmax);
                    if (end - mid).abs() >= t.min_feature {
                        g.to(g.x + l2, end);
                    }
                }
            }
            Some(rise1)
        }
        TerrainFeature::Rough => {
            let amp = t.rough_amp_max * m;
            if amp < t.min_feature * 0.5 {
                return None;
            }
            let l = r.range(t.rough_len_min, t.rough_len_max);
            let cell1 = r.range(0.8, 1.6);
            let cell2 = r.range(0.3, 0.5);
            let v1: Vec<f64> = (0..(l / cell1) as usize + 3).map(|_| r.range(-1.0, 1.0)).collect();
            let v2: Vec<f64> = (0..(l / cell2) as usize + 3).map(|_| r.range(-1.0, 1.0)).collect();
            let count = ((l / t.rough_spacing).round() as usize).max(2);
            let step = l / count as f64;
            let taper = (0.6f64).min(l * 0.5);
            let (x, h) = (g.x, g.h);
            for k in 1..count {
                let s = k as f64 * step + step * r.range(-0.2, 0.2);
                let env = smoothstep(s.min(l - s) / taper);
                let n = value_noise(&v1, cell1, s) + 0.5 * value_noise(&v2, cell2, s) + 0.25 * r.range(-1.0, 1.0);
                g.to(x + s, h + amp * env * (n / 1.2).clamp(-1.0, 1.0));
            }
            g.to(x + l, h);
            Some(amp)
        }
        TerrainFeature::Gap => {
            let w = t.gap_width_max * m * r.range(0.85, 1.0);
            if w < t.gap_width_min {
                return None;
            }
            let drop = if r.chance(0.5) { t.gap_landing_drop_max * m * r.unit() } else { 0.0 };
            let drop = if g.h - drop < -hmax { 0.0 } else { drop };
            let (x, h) = (g.x, g.h);
            let h2 = h - drop;
            let floor = h.min(h2) - t.pit_depth;
            g.to(x, floor);
            g.to(x + w, floor);
            g.to(x + w, h2);
            Some(w)
        }
        TerrainFeature::Hurdle => {
            let hgt = t.hurdle_height_max * m * r.range(0.85, 1.0);
            if hgt < t.min_feature {
                return None;
            }
            let shape = r.below(3);
            let (x, h) = (g.x, g.h);
            match shape {
                0 => {
                    // Wall.
                    let w = r.range(t.hurdle_width_min, t.hurdle_width_max);
                    g.to(x, h + hgt);
                    g.to(x + w, h + hgt);
                    g.to(x + w, h);
                }
                1 => {
                    // Wedge-sided block.
                    let top = r.range(0.1, 0.4);
                    let side1 = hgt * r.range(0.5, 1.5);
                    let side2 = hgt * r.range(0.5, 1.5);
                    g.to(x + side1, h + hgt);
                    g.to(x + side1 + top, h + hgt);
                    g.to(x + side1 + top + side2, h);
                }
                _ => {
                    // Round bump (a log or a mound).
                    let w = r.range(0.5, 1.2).max(hgt * 3.0);
                    let k = 10;
                    for i in 1..k {
                        let tt = i as f64 / k as f64;
                        let b = 16.0 * tt * tt * (1.0 - tt) * (1.0 - tt);
                        g.to(x + w * tt, h + hgt * b);
                    }
                    g.to(x + w, h);
                }
            }
            Some(hgt)
        }
        TerrainFeature::Flat => None,
    }
}

/// Drop near-duplicate points and interior points of straight horizontal or
/// vertical runs. Never breaks x-monotonicity.
fn clean(pts: Vec<(f64, f64)>) -> Vec<(f64, f64)> {
    let mut out: Vec<(f64, f64)> = Vec::with_capacity(pts.len());
    for p in pts {
        if let Some(&last) = out.last() {
            let dx = p.0 - last.0;
            let dy = p.1 - last.1;
            if (dx * dx + dy * dy).sqrt() < MIN_SEGMENT {
                continue;
            }
        }
        if out.len() >= 2 {
            let a = out[out.len() - 2];
            let b = out[out.len() - 1];
            let horizontal = a.1 == b.1 && b.1 == p.1;
            let vertical = a.0 == b.0 && b.0 == p.0 && (b.1 - a.1) * (p.1 - b.1) > 0.0;
            if horizontal || vertical {
                out.pop();
            }
        }
        out.push(p);
    }
    out
}
