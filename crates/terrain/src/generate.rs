//! The generator proper. Everything here works in units of robot scale; the
//! result is multiplied by the scale only at the very end, which makes the
//! geometry exactly `scale ×` a function of the scale-free inputs.

use crate::rng::{Rng, mix};
use crate::tuning::Tuning;
use std::f64::consts::PI;
use tobor_model::limits::{
    MAX_HINGE_DAMPING, MAX_MOVING_PARTS, MAX_RADIUS, MAX_SLIDE_PERIOD, MAX_SLIDE_SPEED, MIN_RADIUS, MIN_SLIDE_PERIOD,
};
use tobor_model::{
    AngleLimits, CourseRole, CourseSpec, GRAVITY, GenParams, Motion, MovingPart, MoverShape, Polyline,
    TERRAIN_HALF_THICKNESS, TerrainFeature, Vec2,
};

/// Obstacle kinds in canonical order (everything but `Flat`). The static
/// kinds come first and keep their positions (and so their bits in the
/// course id's feature mask): a feature set without moving kinds generates
/// exactly what it did before the moving kinds existed.
const KINDS: [TerrainFeature; 9] = [
    TerrainFeature::Slope,
    TerrainFeature::Rough,
    TerrainFeature::Step,
    TerrainFeature::Stairs,
    TerrainFeature::Gap,
    TerrainFeature::Hurdle,
    TerrainFeature::Platform,
    TerrainFeature::Seesaw,
    TerrainFeature::Loose,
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
    /// Main dimension, metres: step / riser / hurdle height, gap or
    /// platform-pit width, rough amplitude, (for slopes) the rise of the
    /// first ramp, (for seesaws) the height of the raised end above the
    /// ground, or (for loose objects) the tallest object's height.
    pub size: f32,
    /// Net change in ground height across the obstacle, metres.
    pub rise: f32,
    /// Ids of the course's moving parts that belong to this obstacle
    /// (`CourseSpec::movers`); empty for the static kinds. Every moving part
    /// lies, and moves, within `x_start..=x_end`.
    pub movers: Vec<u32>,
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
    /// Indices into the course's mover plans.
    movers: std::ops::Range<usize>,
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
    let mut plans: Vec<Plan> = Vec::new();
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
            if kind == TerrainFeature::Gap || kind == TerrainFeature::Platform {
                ox = ox.max(last_end + 1.2);
            }
            if ox >= end_limit {
                break;
            }

            let target_h = style.net_target * progress;
            let snapshot = (g.pts.len(), g.x, g.h);
            g.to(ox, g.h);
            let h0 = g.h;
            let built = if kind.is_moving() {
                let budget = MAX_MOVING_PARTS.saturating_sub(plans.len());
                build_moving(kind, m, &mut r, &mut g, &t, hmax, target_h, d, budget)
            } else {
                build(kind, m, &mut r, &mut g, &t, hmax, target_h, d).map(|size| (size, Vec::new()))
            };
            let post = if kind == TerrainFeature::Gap || kind == TerrainFeature::Platform { 1.5 } else { t.min_flat };
            match built {
                Some((size, new_plans)) if g.x + post <= end_limit => {
                    let first = plans.len();
                    plans.extend(new_plans);
                    obstacles.push(UnitObstacle {
                        feature: kind,
                        x0: ox,
                        x1: g.x,
                        intensity: m,
                        size,
                        rise: g.h - h0,
                        movers: first..plans.len(),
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
        movers: plans.iter().enumerate().map(|(i, pl)| pl.to_part(mover_id(i), s, &t)).collect(),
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
            movers: o.movers.map(mover_id).collect(),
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
        // The moving kinds are not generated yet.
        TerrainFeature::Flat | TerrainFeature::Platform | TerrainFeature::Seesaw | TerrainFeature::Loose => None,
    }
}

// ---------------------------------------------------------------------------
// Moving kinds
// ---------------------------------------------------------------------------

/// Id of the moving part made from plan `i` (ids are 1, 2, … in course order).
fn mover_id(i: usize) -> u32 {
    i as u32 + 1
}

fn lerp(a: f64, b: f64, t: f64) -> f64 {
    a + (b - a) * t
}

/// Arc tangent from `+ − × ÷ √` only (argument reduction to |x| ≤ tan 15°
/// and a series), so moving parts are identical on every platform like the
/// terrain. Accurate to about 1e-12.
fn atan(x: f64) -> f64 {
    if x.is_nan() {
        return 0.0;
    }
    if x < 0.0 {
        return -atan(-x);
    }
    if x > 1.0 {
        return PI / 2.0 - atan(1.0 / x);
    }
    const TAN_15: f64 = 0.267_949_192_431_122_7;
    const SQRT_3: f64 = 1.732_050_807_568_877_2;
    if x > TAN_15 {
        // atan x = 30° + atan((√3·x − 1) / (x + √3))
        return PI / 6.0 + atan((SQRT_3 * x - 1.0) / (x + SQRT_3));
    }
    let x2 = x * x;
    let mut term = x;
    let mut sum = x;
    for k in 1..12 {
        term *= -x2;
        sum += term / (2 * k + 1) as f64;
    }
    sum
}

/// Arc cosine of `x` in [−1, 1], through [`atan`].
fn acos(x: f64) -> f64 {
    let x = x.clamp(-1.0, 1.0);
    if x <= -1.0 {
        return PI;
    }
    2.0 * atan(((1.0 - x) / (1.0 + x)).sqrt())
}

/// A moving part as the generator plans it: in robot scales relative to the
/// ground polyline. [`Plan::to_part`] turns it into metres, where the
/// terrain's half-thickness (a fixed 0.02 m) and the smallest allowed radius
/// enter, so moving parts are `scale ×` their plan only up to those few
/// millimetres. Slide periods scale with `√scale` (time in τ = √(scale/g)).
#[derive(Debug, Clone)]
enum Plan {
    /// A deck sliding across a pit whose walls are at `x_near`/`x_far`, from
    /// the near rim (height `h_near`) to the far one (`h_far`).
    Platform { x_near: f64, x_far: f64, h_near: f64, h_far: f64, travel: f64, radius: f64, end_gap: f64, period_tau: f64 },
    /// A seesaw resting near end down on flat ground at height `h`, its near
    /// end's centre at `x_a`, rising at `slope` toward +x.
    Seesaw { x_a: f64, h: f64, len: f64, slope: f64, offset: f64, radius: f64, density: f32, damping_rate: f64 },
    /// A loose ball resting on flat ground at height `h`.
    Ball { x: f64, h: f64, radius: f64, density: f32 },
    /// A loose bar lying on flat ground at height `h`, end centres at `x0`
    /// and `x0 + len`.
    Bar { x0: f64, len: f64, h: f64, radius: f64, density: f32 },
}

impl Plan {
    fn to_part(&self, id: u32, scale: f32, t: &Tuning) -> MovingPart {
        let s = scale as f64;
        let lift = TERRAIN_HALF_THICKNESS as f64;
        let rad = |r: f64| (r * s).clamp(MIN_RADIUS as f64, MAX_RADIUS as f64);
        let v = |x: f64, y: f64| Vec2::new(x as f32, y as f32);
        let tau = (s / GRAVITY as f64).sqrt();
        match *self {
            Plan::Platform { x_near, x_far, h_near, h_far, travel, radius, end_gap, period_tau } => {
                let r = rad(radius);
                // Wall surfaces, then the deck's ends at each end of its run.
                let gap = end_gap * s;
                let left = x_near * s + lift + gap;
                let right_far = x_far * s - lift - gap;
                let tx = travel * s;
                let deck = (right_far - left - tx).max(2.0 * r + 1e-3 * s);
                // Top flush with the near rim's surface.
                let y = h_near * s + lift - r;
                let ty = (h_far - h_near) * s;
                let dist = (tx * tx + ty * ty).sqrt();
                let mut period = (period_tau * tau).clamp(MIN_SLIDE_PERIOD as f64, MAX_SLIDE_PERIOD as f64);
                // Stay inside the contract's speed limit, with a margin.
                period = period.max(PI * dist / (0.99 * MAX_SLIDE_SPEED as f64));
                MovingPart {
                    id,
                    shape: MoverShape::Capsule { a: v(left + r, y), b: v(left + deck - r, y), radius: r as f32 },
                    friction: t.platform_friction,
                    motion: Motion::Slide { travel: v(tx, ty), period: period as f32 },
                }
            }
            Plan::Seesaw { x_a, h, len, slope, offset, radius, density, damping_rate } => {
                let r = rad(radius);
                let l = len * s;
                let c = 1.0 / (1.0 + slope * slope).sqrt();
                let sn = slope * c;
                let a = (x_a * s, h * s + lift + r);
                let b = (a.0 + l * c, a.1 + l * sn);
                let near_arm = (0.5 + offset) * l;
                let far_arm = (0.5 - offset) * l;
                let pivot = (a.0 + near_arm * c, a.1 + near_arm * sn);
                // At rest (angle 0) the near end is on the ground. Turning
                // clockwise by α levels it, and by α + φ more its far end
                // reaches the ground: sin φ = near_arm · sin α / far_arm.
                let alpha = atan(slope);
                let q = (near_arm * sn / far_arm).min(0.95);
                let phi = atan(q / (1.0 - q * q).sqrt());
                let mass = density as f64 * (l * 2.0 * r + PI * r * r);
                let inertia = mass * (l * l / 12.0 + (offset * l) * (offset * l));
                let damping = (damping_rate * inertia / tau).min(MAX_HINGE_DAMPING as f64);
                MovingPart {
                    id,
                    shape: MoverShape::Capsule { a: v(a.0, a.1), b: v(b.0, b.1), radius: r as f32 },
                    friction: t.seesaw_friction,
                    motion: Motion::Hinge {
                        pivot: v(pivot.0, pivot.1),
                        density,
                        limits: Some(AngleLimits { min: -(alpha + phi) as f32, max: 0.0 }),
                        damping: damping as f32,
                    },
                }
            }
            Plan::Ball { x, h, radius, density } => {
                let r = rad(radius);
                MovingPart {
                    id,
                    shape: MoverShape::Circle { center: v(x * s, h * s + lift + r), radius: r as f32 },
                    friction: t.loose_friction,
                    motion: Motion::Loose { density },
                }
            }
            Plan::Bar { x0, len, h, radius, density } => {
                let r = rad(radius);
                let y = h * s + lift + r;
                MovingPart {
                    id,
                    shape: MoverShape::Capsule { a: v(x0 * s, y), b: v((x0 + len) * s, y), radius: r as f32 },
                    friction: t.loose_friction,
                    motion: Motion::Loose { density },
                }
            }
        }
    }
}

/// Append one moving obstacle starting at the ground's current point: its
/// ground and the moving parts on it, using at most `budget` parts. Returns
/// its main dimension and its parts, or `None` if it would be too small to
/// matter at this difficulty or no part is left in the budget.
#[allow(clippy::too_many_arguments)]
fn build_moving(
    kind: TerrainFeature,
    m: f64,
    r: &mut Rng,
    g: &mut Ground,
    t: &Tuning,
    hmax: f64,
    target: f64,
    d: f64,
    budget: usize,
) -> Option<(f64, Vec<Plan>)> {
    if m < t.moving_min_intensity || budget == 0 {
        return None;
    }
    // Room left flat at each end of a seesaw or a cluster, beyond the
    // furthest any part reaches.
    const MARGIN: f64 = 0.1;
    let u_dir = r.unit();
    let (x, h) = (g.x, g.h);
    match kind {
        TerrainFeature::Platform => {
            // The ride grows later than other obstacles (see
            // `Tuning::platform_curve`): `pm` equals `m` at difficulty 1 and
            // is far smaller below it, so an easy platform is a bridge.
            // (A repeated product rather than `powi`, so the result is the
            // same on every platform.)
            let md = magnitude(d, t.magnitude_curve);
            let pm = (1..t.platform_curve).fold(m, |acc, _| acc * md);
            // The same curve without the per-obstacle fraction: 1 at
            // difficulty 1 for every platform.
            let dm = (1..t.platform_curve).fold(md, |acc, _| acc * md);
            let deck = lerp(t.platform_deck_easy, t.platform_deck_hard, pm);
            let travel = lerp(t.platform_travel_min, t.platform_travel_max, pm) * r.range(0.85, 1.0);
            // A thinner deck with closer-fitting ends at the easy end: the
            // deck's rounded end and the clearance to the wall add up to a
            // dip in the walking surface at each rim. These follow the
            // difficulty alone, so at difficulty 1 every deck is as before.
            let end_gap = lerp(t.platform_end_gap_easy, t.platform_end_gap, dm);
            let radius = lerp(t.platform_radius_easy, t.platform_radius, dm);
            let width = deck + travel + 2.0 * end_gap;
            // Only as deep as the open stretch of pit makes it matter.
            let depth = (t.platform_depth_easy + t.platform_depth_per_travel * travel)
                .min(t.pit_depth)
                .max(t.platform_depth_easy)
                .max(2.0 * radius + 0.15);
            let rise_mag = t.platform_rise_max * pm * r.unit();
            let mut rise = if rise_mag < t.min_feature {
                0.0
            } else if choose_up(h, rise_mag, hmax, target, u_dir) {
                rise_mag
            } else {
                -rise_mag
            };
            if (h + rise).abs() > hmax {
                rise = 0.0;
            }
            let h2 = h + rise;
            let floor = h.min(h2) - depth;
            g.to(x, floor);
            g.to(x + width, floor);
            g.to(x + width, h2);
            // Timing, in τ. The deck moves `dist × (1 − cos)/2`: its peak
            // acceleration is 2π²·dist/P², and it is within `board_gap` of
            // the near rim for (P/π)·acos(1 − 2·board_gap/dist) each cycle.
            let dist = (travel * travel + rise * rise).sqrt();
            let accel = lerp(t.platform_accel_easy, t.platform_accel_hard, pm);
            let window = lerp(t.platform_window_easy, t.platform_window_hard, pm);
            let p_accel = PI * (2.0 * dist / accel).sqrt();
            let q = t.platform_board_gap / dist;
            let p_window = if q < 1.0 { PI * window / acos(1.0 - 2.0 * q) } else { 0.0 };
            let period_tau = p_accel.max(p_window).max(t.platform_period_min) * r.range(1.0, 1.2);
            let plan = Plan::Platform {
                x_near: x,
                x_far: x + width,
                h_near: h,
                h_far: h2,
                travel,
                radius,
                end_gap,
                period_tau,
            };
            Some((width, vec![plan]))
        }
        TerrainFeature::Seesaw => {
            let slope = t.seesaw_slope_max * m * r.range(0.85, 1.0);
            let mut len = r.range(t.seesaw_len_min, t.seesaw_len_max);
            let sn = slope / (1.0 + slope * slope).sqrt();
            if len * sn > t.seesaw_height_max {
                len = (t.seesaw_height_max / sn).max(2.0);
            }
            let c = 1.0 / (1.0 + slope * slope).sqrt();
            let offset = t.seesaw_offset;
            // The bar's near end is a step of twice its radius, so the bar is
            // thin at the easy end. Its thickness follows the difficulty
            // alone along the platform's late curve (`M(d)²` by default, 1
            // at difficulty 1, so every bar is then as thick as before), and
            // its density rises as it thins so its mass, and so how far past
            // the pivot a robot must go to tip it, stays the same.
            let md = magnitude(d, t.magnitude_curve);
            let dm = (1..t.platform_curve).fold(md, |acc, _| acc * md);
            let radius = lerp(t.seesaw_radius_easy, t.seesaw_radius, dm);
            let area = |rad: f64| len * 2.0 * rad + PI * rad * rad;
            let density = (t.seesaw_density as f64 * area(t.seesaw_radius) / area(radius)).min(2000.0) as f32;
            // Everything it can reach lies within `reach` of the pivot (the
            // near arm is the longer).
            let reach = (0.5 + offset) * len + radius;
            let px = x + MARGIN + reach;
            let x_a = px - (0.5 + offset) * len * c;
            g.to(px + reach + MARGIN, h);
            let damping_rate = lerp(t.seesaw_damping_easy, t.seesaw_damping_hard, m);
            let plan = Plan::Seesaw { x_a, h, len, slope, offset, radius, density, damping_rate };
            Some((len * sn, vec![plan]))
        }
        TerrainFeature::Loose => {
            let tallest_max = t.loose_height_max * m;
            if tallest_max < t.loose_height_min {
                return None;
            }
            // 1 at the low end, up to `loose_count_max` at difficulty 1; the
            // mean grows steadily with difficulty.
            let extra = ((t.loose_count_max - 1) as f64 * d * r.unit() + 0.5) as usize;
            let n = (1 + extra).min(t.loose_count_max).min(budget);
            let density = lerp(t.loose_density_easy as f64, t.loose_density_hard as f64, m) as f32;
            let mut plans = Vec::with_capacity(n);
            let mut cur = x + MARGIN;
            let mut tallest = 0.0f64;
            for i in 0..n {
                if i > 0 {
                    cur += r.range(t.loose_gap_min, t.loose_gap_max);
                }
                let hgt = (tallest_max * r.range(0.6, 1.0)).max(t.loose_height_min);
                let radius = 0.5 * hgt;
                tallest = tallest.max(hgt);
                if r.chance(t.loose_ball_prob) {
                    plans.push(Plan::Ball { x: cur + radius, h, radius, density });
                    cur += hgt;
                } else {
                    let len = r.range(t.loose_bar_len_min, t.loose_bar_len_max);
                    plans.push(Plan::Bar { x0: cur + radius, len, h, radius, density });
                    cur += len + hgt;
                }
            }
            g.to(cur + MARGIN, h);
            Some((tallest, plans))
        }
        _ => None,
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn series_atan_and_acos_match_std() {
        for i in -2000..=2000 {
            let x = i as f64 / 100.0;
            assert!((atan(x) - x.atan()).abs() < 1e-12, "atan({x})");
        }
        for i in -1000..=1000 {
            let x = i as f64 / 1000.0;
            assert!((acos(x) - x.acos()).abs() < 1e-7, "acos({x})");
        }
        assert_eq!(atan(f64::NAN), 0.0);
    }
}
