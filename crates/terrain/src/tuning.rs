//! Size constants of the generator, all in units of robot scale (the rest-pose
//! height, `RobotSpec::scale`) unless stated otherwise.

/// Every size the generator uses. Lengths are in **robot scales** (1.0 = the
/// robot's rest-pose height), so the same tuning means the same thing for a
/// 0.5 m rover and a 1.55 m biped.
///
/// Obstacle magnitudes are given at difficulty 1. At difficulty `d` an
/// obstacle's magnitude is `m(d) · f · max`, where `m(d) = (1 − c)·d + c·d²`
/// ([`Tuning::magnitude_curve`]) and `f` is a per-obstacle fraction in
/// `[magnitude_floor, 1]` (so not every obstacle is at the maximum), biased
/// so that easier obstacles tend to come first.
///
/// # Calibration
///
/// The maxima are set so that difficulty 1 is at or beyond the limit of the
/// most capable starter robot, measured by training it: the rover (scale
/// 0.5 m, wheels of radius 0.5 scales, a 1.8-scale wheelbase, friction 1.2)
/// climbs sheer walls up to 0.9 scales (it pins its front wheel against the
/// wall with the rear one), bridges trenches shorter than itself and climbs
/// ~50° ramps. With the previous maxima (about a fifth of these, linear in
/// `d`) it completed every validation course at difficulty 1, and also at
/// twice and 3.5 times those maxima. With these it completes 4–6 of the 8
/// hardest validation courses (gaps and the steepest ramps stop it), the dog
/// 2–4 and the biped none: the curriculum level a run reaches is a measure of
/// the body. The quadratic curve keeps the low end gentle: at difficulty 0.3
/// obstacles are at most 9 % of these maxima (about half the old difficulty
/// 1, where a walker starts to struggle).
#[derive(Debug, Clone, PartialEq)]
pub struct Tuning {
    // --- Course frame -----------------------------------------------------
    /// Flat ground behind the start (brief: at least 5).
    pub back_margin: f64,
    /// Flat ground beyond the goal (brief: at least 5).
    pub front_margin: f64,
    /// Flat run-up from the start to the first obstacle, drawn in this range
    /// (brief: at least 3).
    pub run_up_min: f64,
    pub run_up_max: f64,
    /// Obstacle-free flat ground just before the goal.
    pub goal_pad: f64,
    /// Goal radius as a fraction of scale, and its floor in metres.
    pub goal_radius_frac: f32,
    pub goal_radius_min_m: f32,

    // --- Rhythm -------------------------------------------------------------
    /// Mean flat distance between obstacles at difficulty 0 and 1. Spacing is
    /// interpolated linearly and then varied per course and per obstacle.
    pub spacing_easy: f64,
    pub spacing_hard: f64,
    /// Never less flat ground than this between two obstacles: room to land
    /// and recover.
    pub min_flat: f64,
    /// Smallest per-obstacle magnitude fraction (see the struct docs).
    pub magnitude_floor: f64,
    /// Shape of the difficulty → magnitude curve: obstacle magnitudes are
    /// `(1 − c) · d + c · d²` times the maxima. 0 = linear; 1 = quadratic,
    /// which spends more of the dial on small obstacles (where most robots
    /// live) while still reaching the maxima at difficulty 1.
    pub magnitude_curve: f64,
    /// Obstacles whose main dimension falls below this are left out (they
    /// would be imperceptible and only add degenerate segments).
    pub min_feature: f64,

    // --- Step -----------------------------------------------------------------
    /// Tallest single ledge up. 1.2 is beyond every starter robot (the
    /// rover's sheer-wall limit is 0.9; a walker manages about 0.3).
    pub step_up_max: f64,
    /// Tallest drop. Kept below `pit_depth`, so any deeper vertical face is
    /// a pit wall.
    pub step_down_max: f64,

    // --- Stairs ---------------------------------------------------------------
    /// Tallest riser. Repeated climbing is harder than one ledge, so this is
    /// below `step_up_max`.
    pub stairs_riser_max: f64,
    /// Tread depth at difficulty 0 and 1 (jittered ±20 %). 0.5 is far
    /// shorter than the rover's 1.8-scale wheelbase.
    pub stairs_tread_easy: f64,
    pub stairs_tread_hard: f64,
    /// Most steps in one flight at difficulty 1 (at least 2 always).
    pub stairs_steps_max: usize,

    // --- Slope ----------------------------------------------------------------
    /// Steepest gradient (rise over run). 1.8 ≈ 61°: beyond what friction
    /// 1.2 can climb (≈ 50°), so the steepest ramps stop even the rover.
    pub slope_grade_max: f64,
    /// Horizontal length of one ramp.
    pub slope_len_min: f64,
    pub slope_len_max: f64,

    // --- Rough ----------------------------------------------------------------
    /// Largest bump amplitude (half peak-to-peak) of rough ground. Rough
    /// patches at the old maximum (0.1) were never what stopped a robot.
    pub rough_amp_max: f64,
    /// Mean horizontal spacing of rough-ground samples (jittered ±20 %, so
    /// 0.2–0.3 at the default).
    pub rough_spacing: f64,
    /// Length of one rough patch.
    pub rough_len_min: f64,
    pub rough_len_max: f64,

    // --- Gap ------------------------------------------------------------------
    /// Widest pit. A walker's limit is about one stride (~0.6 scales for the
    /// biped); the rover bridges gaps up to roughly its length (2.8 scales),
    /// so 3 is beyond it.
    pub gap_width_max: f64,
    /// Narrower gaps are left out: a crack a few centimetres wide but deep
    /// enough to trap a foot is a nuisance, not a lesson. Gaps therefore
    /// become more frequent (not wider from zero) as difficulty rises.
    pub gap_width_min: f64,
    /// Pit depth below the lower rim. At least 1.5 so a robot that falls in
    /// cannot climb out.
    pub pit_depth: f64,
    /// The far rim may be lower than the near one by up to this much.
    pub gap_landing_drop_max: f64,

    // --- Hurdle ---------------------------------------------------------------
    /// Tallest hurdle (wall, wedge or round bump). Around the rover's wall
    /// limit; most hurdles are wedges or bumps, which are easier than walls.
    pub hurdle_height_max: f64,
    /// Width range of a wall's top.
    pub hurdle_width_min: f64,
    pub hurdle_width_max: f64,

    // --- Elevation --------------------------------------------------------------
    /// Largest allowed |elevation| relative to the start, in scales…
    pub max_elevation: f64,
    /// …and as a fraction of course length (keeps short courses sane).
    pub max_elevation_per_length: f64,
}

impl Default for Tuning {
    fn default() -> Self {
        Tuning {
            back_margin: 6.0,
            front_margin: 6.0,
            run_up_min: 3.0,
            run_up_max: 5.0,
            goal_pad: 2.0,
            goal_radius_frac: 0.6,
            goal_radius_min_m: 0.3,

            spacing_easy: 6.0,
            spacing_hard: 1.6,
            min_flat: 0.8,
            magnitude_floor: 0.35,
            magnitude_curve: 1.0,
            min_feature: 0.01,

            step_up_max: 1.2,
            step_down_max: 1.5,

            stairs_riser_max: 0.9,
            stairs_tread_easy: 1.3,
            stairs_tread_hard: 0.5,
            stairs_steps_max: 6,

            slope_grade_max: 1.8,
            slope_len_min: 2.0,
            slope_len_max: 6.0,

            rough_amp_max: 0.5,
            rough_spacing: 0.25,
            rough_len_min: 3.0,
            rough_len_max: 9.0,

            gap_width_max: 3.0,
            gap_width_min: 0.1,
            pit_depth: 2.0,
            gap_landing_drop_max: 0.15,

            hurdle_height_max: 1.25,
            hurdle_width_min: 0.15,
            hurdle_width_max: 0.5,

            max_elevation: 12.0,
            max_elevation_per_length: 0.12,
        }
    }
}

impl Tuning {
    /// A copy with every value forced into a range the generator can work
    /// with, so a careless tuning edit can never produce invalid geometry.
    pub fn sanitized(&self) -> Tuning {
        fn c(v: f64, lo: f64, hi: f64, fallback: f64) -> f64 {
            if v.is_finite() { v.clamp(lo, hi) } else { fallback }
        }
        fn cf(v: f32, lo: f32, hi: f32, fallback: f32) -> f32 {
            if v.is_finite() { v.clamp(lo, hi) } else { fallback }
        }
        let d = Tuning::default();
        let run_up_min = c(self.run_up_min, 0.5, 50.0, d.run_up_min);
        let slope_len_min = c(self.slope_len_min, 0.2, 50.0, d.slope_len_min);
        let rough_len_min = c(self.rough_len_min, 0.5, 50.0, d.rough_len_min);
        let hurdle_width_min = c(self.hurdle_width_min, 0.02, 10.0, d.hurdle_width_min);
        Tuning {
            back_margin: c(self.back_margin, 1.0, 100.0, d.back_margin),
            front_margin: c(self.front_margin, 1.0, 100.0, d.front_margin),
            run_up_min,
            run_up_max: c(self.run_up_max, run_up_min, 50.0, d.run_up_max),
            goal_pad: c(self.goal_pad, 0.0, 50.0, d.goal_pad),
            goal_radius_frac: cf(self.goal_radius_frac, 0.05, 2.0, d.goal_radius_frac),
            goal_radius_min_m: cf(self.goal_radius_min_m, 0.05, 2.0, d.goal_radius_min_m),
            spacing_easy: c(self.spacing_easy, 0.1, 100.0, d.spacing_easy),
            spacing_hard: c(self.spacing_hard, 0.1, 100.0, d.spacing_hard),
            min_flat: c(self.min_flat, 0.05, 50.0, d.min_flat),
            magnitude_floor: c(self.magnitude_floor, 0.0, 1.0, d.magnitude_floor),
            magnitude_curve: c(self.magnitude_curve, 0.0, 1.0, d.magnitude_curve),
            min_feature: c(self.min_feature, 0.002, 1.0, d.min_feature),
            step_up_max: c(self.step_up_max, 0.0, 5.0, d.step_up_max),
            step_down_max: c(self.step_down_max, 0.0, 5.0, d.step_down_max),
            stairs_riser_max: c(self.stairs_riser_max, 0.0, 2.0, d.stairs_riser_max),
            stairs_tread_easy: c(self.stairs_tread_easy, 0.1, 10.0, d.stairs_tread_easy),
            stairs_tread_hard: c(self.stairs_tread_hard, 0.1, 10.0, d.stairs_tread_hard),
            stairs_steps_max: self.stairs_steps_max.clamp(2, 40),
            slope_grade_max: c(self.slope_grade_max, 0.0, 3.0, d.slope_grade_max),
            slope_len_min,
            slope_len_max: c(self.slope_len_max, slope_len_min, 100.0, d.slope_len_max),
            rough_amp_max: c(self.rough_amp_max, 0.0, 1.0, d.rough_amp_max),
            rough_spacing: c(self.rough_spacing, 0.05, 2.0, d.rough_spacing),
            rough_len_min,
            rough_len_max: c(self.rough_len_max, rough_len_min, 100.0, d.rough_len_max),
            gap_width_max: c(self.gap_width_max, 0.0, 10.0, d.gap_width_max),
            gap_width_min: c(self.gap_width_min, 0.01, 10.0, d.gap_width_min),
            pit_depth: c(self.pit_depth, 0.5, 20.0, d.pit_depth),
            gap_landing_drop_max: c(self.gap_landing_drop_max, 0.0, 2.0, d.gap_landing_drop_max),
            hurdle_height_max: c(self.hurdle_height_max, 0.0, 5.0, d.hurdle_height_max),
            hurdle_width_min,
            hurdle_width_max: c(self.hurdle_width_max, hurdle_width_min, 10.0, d.hurdle_width_max),
            max_elevation: c(self.max_elevation, 0.0, 100.0, d.max_elevation),
            max_elevation_per_length: c(
                self.max_elevation_per_length,
                0.0,
                1.0,
                d.max_elevation_per_length,
            ),
        }
    }
}
