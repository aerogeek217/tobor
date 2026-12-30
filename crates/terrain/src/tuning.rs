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

    // --- Moving kinds (platform, seesaw, loose) ---------------------------------
    //
    // These numbers were first chosen before moving parts could be
    // simulated; those still marked GUESS have not been checked against the
    // physics since. The easy ends have been (docs/measurements.md, "Moving
    // kinds' easy ends, measured": the Walker and the rover trained on flat ground plus
    // one moving kind, 120 generations). They are reasoned from the starter
    // robots as the static kinds were measured: the rover
    // (scale 0.5 m, wheel radius 0.5 scales, 1.8-scale wheelbase, about
    // 2.8 scales long, climbs 0.9-scale walls and ~50° ramps, bridges gaps up
    // to ~2.8 scales) and the two-legged walker (stride ~0.6 scales, steps up
    // ~0.3 scales). Masses are areal: at the presets' density of 50 kg/m² the
    // walker weighs roughly 9 kg per square scale (its parts cover ~0.2 s²)
    // and the rover roughly 115 kg per square scale (wheels and chassis cover
    // ~2.3 s²). Times are in units of τ = √(scale / g), the robot's natural
    // time (a 1-scale fall takes 1.4 τ; `speed_ref` = 2 scales per τ), so a
    // platform's timing means the same to a small and a large robot. A walker
    // walks at about 0.3–0.5 scales per τ (measured 0.75–1.34 m/s at 1.55 m).
    /// Below this magnitude (`m(d) · f`, so difficulty ≈ 0.14 at the default
    /// curve) no moving obstacle is placed: they are lessons in their own
    /// right, and at the bottom of the dial the robot is still learning to
    /// walk.
    pub moving_min_intensity: f64,

    // --- Platform -----------------------------------------------------------------
    //
    // Every platform size below is interpolated by the platform's own
    // intensity `pm = m · M(d)^(platform_curve − 1)`, where `m = M(d) · f` is
    // the usual obstacle magnitude and `M(d)` the magnitude curve: at
    // difficulty 1 `pm = m` (so the hard end is what it was), below it the
    // ride grows later than other obstacles. With the default curve 2,
    // `pm ≤ d⁴`: at difficulty 0.3 at most 0.008 (a bridge whose deck moves
    // 0.05 scales), at 0.5 at most 0.06 (0.27 scales), at 0.7 at most 0.24
    // (1 scale), at 1 up to 1 (4 scales). Before this, a platform pit was
    // never gentle (it was always at least 4.1 scales wide and 2 deep, the
    // deck moving at least 0.43 scales) and the Walker fell in at difficulty
    // 0.19 (measured; see docs/measurements.md, "Generated moving
    // kinds, measured").
    // Measured with this curve: the Walker, trained on flat ground and
    // platforms, finished 18 of the 19 platform courses in the easy half of
    // its validation sets (seeds 1 and 2; before: 4 of 19; it finished all
    // 13 plain flat ones in both cases) and its curriculum reached 0.60 and
    // 0.65 (before: 0.25 and 0.20).
    /// Power of the platform's own difficulty curve (see above); 1 = the
    /// usual magnitude. An integer so the generator stays bit-exact on every
    /// platform.
    pub platform_curve: u32,
    /// Pit depth below the lower rim is `platform_depth_easy +
    /// platform_depth_per_travel · travel`, at most `pit_depth`: the pit is
    /// only as deep as its open stretch (the travel) makes it matter. Where
    /// the open stretch is narrower than a foot or a wheel nobody can fall
    /// in, and a shallow pit (0.4 at the least travel) lets a robot that
    /// steps into a crack find its footing; once the open stretch is half a
    /// scale (a walker's stride) the pit is the full 2 deep, as a gap's.
    /// GUESS: not measured on its own. In the measured runs no Walker fell
    /// into a shallow pit; every fall was at a full-depth one (difficulty
    /// 0.5 and up), so the shallow easy end at least does no harm.
    pub platform_depth_easy: f64,
    pub platform_depth_per_travel: f64,
    /// Length of the sliding deck, end to end, at difficulty 0 and 1. 3.5 is
    /// long enough for the rover with room to spare; 1.8 is the rover's
    /// wheelbase, so at difficulty 1 it only just fits (the walker needs about
    /// 0.5). GUESS: the walker may need more deck to stop and stand.
    pub platform_deck_easy: f64,
    pub platform_deck_hard: f64,
    /// How far the deck travels across the pit (the stretch of pit left open
    /// beside it), at intensity 0 and 1 (jittered −15 %). 0.02 is a crack
    /// far narrower than a walker's foot (0.17 scales long), so the easiest
    /// platform is a bridge that barely moves; 4 must be ridden. The pit is
    /// `deck + travel + 2 · end gap` wide, at least 3.5 scales: wider than
    /// any gap (3), so the deck is always needed.
    pub platform_travel_min: f64,
    pub platform_travel_max: f64,
    /// Clearance between the deck's end and the pit wall at each end of its
    /// travel (plus the terrain's 0.02 m half-thickness), and the deck's
    /// radius (half its thickness), at the easy end and at difficulty 1.
    /// Unlike the ride these follow the difficulty alone (`M(d)^curve`,
    /// at most 0.04 below difficulty 0.45), so at difficulty 1 every deck is
    /// as thick and as close-fitting as before. The deck's
    /// rounded end, the clearance and the open stretch together make a dip
    /// in the walking surface at each rim, `travel + end gap + radius` wide
    /// at the top. Measured: with 0.06 and 0.08 throughout (a dip of about
    /// 0.25 scales, 0.4 m for the Walker, wider than its foot) the Walker
    /// stalled at the far end of three near-motionless decks in the easy
    /// half of its validation set (difficulty 0.35–0.45, seed 1); hence the
    /// tighter, thinner deck at the easy end.
    pub platform_end_gap_easy: f64,
    pub platform_end_gap: f64,
    pub platform_radius_easy: f64,
    pub platform_radius: f64,
    /// The far rim may be up to this much higher or lower than the near one
    /// (difficulty 1); the deck then travels on a slant, top flush with each
    /// rim at each end.
    pub platform_rise_max: f64,
    /// Peak acceleration of the deck as a fraction of g, at difficulty 0
    /// and 1. A robot standing on it slides once this exceeds its friction
    /// coefficient (about 1), and a legged robot has to brace well before
    /// that; 0.05 g is imperceptible, 0.3 g needs a firm stance. GUESS: the
    /// rover rides the hardest decks (it failed at no platform in its
    /// validation set) and the Walker falls at every deck from difficulty
    /// about 0.6 on, so where between these anyone's limit lies is not
    /// known.
    pub platform_accel_easy: f64,
    pub platform_accel_hard: f64,
    /// Time, in τ, each cycle the deck spends within `platform_board_gap` of
    /// the near rim (the cosine motion lingers at each end), at difficulty 0
    /// and 1: the window for stepping on. 4 τ (1.6 s for the walker) is ample;
    /// 1.5 τ (0.6 s) is about one quick step. GUESS, as the acceleration.
    pub platform_window_easy: f64,
    pub platform_window_hard: f64,
    /// A deck this close to the rim counts as boardable.
    pub platform_board_gap: f64,
    /// Shortest period, in τ. A deck that travels only a few centimetres
    /// would otherwise shuttle every 4–5 τ (under 0.5 s for the smallest
    /// robots, below the contract's minimum period); 8 τ keeps it a slow
    /// sway. The two limits above give 11 τ or more once the deck travels
    /// further than `platform_board_gap`, so this never binds there.
    pub platform_period_min: f64,
    /// The period is the longer of what the two limits above need, times a
    /// random 1–1.2; it comes out at 11–21 τ (3.5–6.7 s at scale 1), so a
    /// robot that just misses the deck waits at most that long. The deck
    /// starts at the near rim and returns there every period.
    pub platform_friction: f32,

    // --- Seesaw -----------------------------------------------------------------
    /// Bar length, end centre to end centre (drawn in this range). At least
    /// the rover's length so it can sit wholly on the bar.
    pub seesaw_len_min: f64,
    pub seesaw_len_max: f64,
    /// Slope (rise over run) of the bar at rest, at difficulty 1 (jittered
    /// −15 %, times the magnitude curve). 0.6 ≈ 31°: easy for the rover's
    /// ~50° limit, near the limit of a walker on a moving plank. At
    /// difficulty 0.5 it is ~8°.
    pub seesaw_slope_max: f64,
    /// The raised end is never higher than this above the ground (the bar is
    /// shortened instead, never below 2 scales): a fall from the top must
    /// stay survivable.
    pub seesaw_height_max: f64,
    /// Bar radius (half its thickness) at the easy end and at difficulty 1.
    /// Its low end is a step of twice this. Measured: with 0.06 at every
    /// difficulty (a 0.12-scale step) the Walker trained on flat ground and
    /// seesaws (120 generations, seed 1) stalled in front of every seesaw in
    /// its validation set, even one tilted only 0.04 scales, and its
    /// curriculum never left 0.20. The bar is therefore 0.03 thick at the
    /// easy end (under 5 cm for the Walker, about the smallest static hurdle
    /// it gets over) and thickens with the difficulty alone along the
    /// platform's late curve (`M(d)^platform_curve`, so at most 0.035 thick
    /// below difficulty 0.45), reaching 0.12 for every bar at difficulty 1
    /// as before. Its density rises as it thins so its mass stays the same.
    pub seesaw_radius_easy: f64,
    pub seesaw_radius: f64,
    /// The pivot sits this fraction of the bar's length beyond its middle, so
    /// the near arm is heavier and the bar rests near end down, ready to walk
    /// up; it tips once the robot is a little past the pivot and returns when
    /// the robot has left. With `seesaw_density` 25 the robot has to be about
    /// 0.3 scales past the pivot for the walker's mass, less for the rover's.
    /// GUESS (depends on the robot's mass), though both the Walker and the
    /// rover tip and cross the bars as generated: trained on flat ground and
    /// seesaws, the Walker crossed 24 of the 26 in its validation set (seed
    /// 1), failing only at difficulty 0.94 and 1.
    pub seesaw_offset: f64,
    /// Areal density of the bar, kg/m² (the presets use 50 for robot parts).
    /// A bar 4 scales long weighs about the walker's mass at 25.
    pub seesaw_density: f32,
    /// Damping as a rate in units of 1/τ: damping = rate × (moment of inertia
    /// about the pivot) / τ, at difficulty 0 and 1. At 4 the bar takes a few τ
    /// to tip (it settles rather than slams); at 0.5 it is nearly free and
    /// slams down. Limits stop it where its far end meets the ground, and
    /// where it rests. GUESS (the Walker crosses bars at both ends of this
    /// range, see `seesaw_offset`, so neither end is at its limit). Clamped
    /// to the contract's damping maximum,
    /// which large robots (scale above ~2.5 m) reach.
    pub seesaw_damping_easy: f64,
    pub seesaw_damping_hard: f64,
    pub seesaw_friction: f32,

    // --- Loose ------------------------------------------------------------------
    /// Most objects in one cluster at difficulty 1 (1 at the low end; the
    /// mean count grows linearly with difficulty).
    pub loose_count_max: usize,
    /// Tallest object (ball diameter or lying bar thickness) at difficulty 1;
    /// each object is 60–100 % of `m(d)` times this. 0.8 is just under the
    /// rover's wall limit: a heavy bar this thick is a hurdle that may slide.
    pub loose_height_max: f64,
    /// Objects lower than this are left out (pebbles are not a lesson).
    pub loose_height_min: f64,
    /// Chance that an object is a ball rather than a bar.
    pub loose_ball_prob: f64,
    /// Length of a lying bar, end centre to end centre.
    pub loose_bar_len_min: f64,
    pub loose_bar_len_max: f64,
    /// Clear ground between neighbouring objects.
    pub loose_gap_min: f64,
    pub loose_gap_max: f64,
    /// Areal density, kg/m², at difficulty 0 and 1. At 20 every object is
    /// lighter than the walker and is simply pushed; at 120 a thick bar
    /// outweighs even the rover and must be climbed (balls still roll, but a
    /// heavy ball is hard to push uphill or out of a row). The easy end is
    /// measured: trained on flat ground and loose clusters (seed 1), the
    /// Walker finished all 16 courses in the easy half of its validation set
    /// (objects 0.04–0.13 scales, density up to ~40) and its curriculum
    /// reached 0.65; it stalls in front of objects 0.12 scales and taller,
    /// as at static hurdles of that size. The hard end (120) is a GUESS:
    /// the rover crosses it, the Walker never gets there.
    pub loose_density_easy: f32,
    pub loose_density_hard: f32,
    pub loose_friction: f32,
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

            moving_min_intensity: 0.02,

            platform_curve: 2,
            platform_depth_easy: 0.35,
            platform_depth_per_travel: 3.3,
            platform_deck_easy: 3.5,
            platform_deck_hard: 1.8,
            platform_travel_min: 0.02,
            platform_travel_max: 4.0,
            platform_end_gap_easy: 0.02,
            platform_end_gap: 0.06,
            platform_radius_easy: 0.03,
            platform_radius: 0.08,
            platform_rise_max: 0.5,
            platform_accel_easy: 0.05,
            platform_accel_hard: 0.3,
            platform_window_easy: 4.0,
            platform_window_hard: 1.5,
            platform_board_gap: 0.15,
            platform_period_min: 8.0,
            platform_friction: 1.0,

            seesaw_len_min: 3.0,
            seesaw_len_max: 5.0,
            seesaw_slope_max: 0.6,
            seesaw_height_max: 1.6,
            seesaw_radius_easy: 0.015,
            seesaw_radius: 0.06,
            seesaw_offset: 0.04,
            seesaw_density: 25.0,
            seesaw_damping_easy: 4.0,
            seesaw_damping_hard: 0.5,
            seesaw_friction: 1.0,

            loose_count_max: 5,
            loose_height_max: 0.8,
            loose_height_min: 0.04,
            loose_ball_prob: 0.5,
            loose_bar_len_min: 0.4,
            loose_bar_len_max: 1.6,
            loose_gap_min: 0.25,
            loose_gap_max: 1.0,
            loose_density_easy: 20.0,
            loose_density_hard: 120.0,
            loose_friction: 0.8,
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
        let platform_travel_min = c(self.platform_travel_min, 0.05, 20.0, d.platform_travel_min);
        let seesaw_len_min = c(self.seesaw_len_min, 2.0, 20.0, d.seesaw_len_min);
        let loose_bar_len_min = c(self.loose_bar_len_min, 0.0, 10.0, d.loose_bar_len_min);
        // At least 0.25 so that radii raised to the contract's minimum at the
        // smallest robot scale never make neighbours touch.
        let loose_gap_min = c(self.loose_gap_min, 0.25, 10.0, d.loose_gap_min);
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
            moving_min_intensity: c(self.moving_min_intensity, 0.0, 1.0, d.moving_min_intensity),
            platform_curve: self.platform_curve.clamp(1, 4),
            platform_depth_easy: c(self.platform_depth_easy, 0.3, 20.0, d.platform_depth_easy),
            platform_depth_per_travel: c(self.platform_depth_per_travel, 0.0, 100.0, d.platform_depth_per_travel),
            platform_deck_easy: c(self.platform_deck_easy, 0.5, 20.0, d.platform_deck_easy),
            platform_deck_hard: c(self.platform_deck_hard, 0.5, 20.0, d.platform_deck_hard),
            platform_travel_min,
            platform_travel_max: c(self.platform_travel_max, platform_travel_min, 20.0, d.platform_travel_max),
            platform_end_gap_easy: c(self.platform_end_gap_easy, 0.0, 1.0, d.platform_end_gap_easy),
            platform_end_gap: c(self.platform_end_gap, 0.0, 1.0, d.platform_end_gap),
            platform_radius_easy: c(self.platform_radius_easy, 0.01, 0.2, d.platform_radius_easy),
            platform_radius: c(self.platform_radius, 0.01, 0.2, d.platform_radius),
            platform_rise_max: c(self.platform_rise_max, 0.0, 2.0, d.platform_rise_max),
            platform_accel_easy: c(self.platform_accel_easy, 0.01, 2.0, d.platform_accel_easy),
            platform_accel_hard: c(self.platform_accel_hard, 0.01, 2.0, d.platform_accel_hard),
            platform_window_easy: c(self.platform_window_easy, 0.0, 20.0, d.platform_window_easy),
            platform_window_hard: c(self.platform_window_hard, 0.0, 20.0, d.platform_window_hard),
            platform_board_gap: c(self.platform_board_gap, 0.01, 1.0, d.platform_board_gap),
            platform_period_min: c(self.platform_period_min, 0.0, 30.0, d.platform_period_min),
            platform_friction: cf(self.platform_friction, 0.0, 4.0, d.platform_friction),
            seesaw_len_min,
            seesaw_len_max: c(self.seesaw_len_max, seesaw_len_min, 20.0, d.seesaw_len_max),
            seesaw_slope_max: c(self.seesaw_slope_max, 0.0, 1.5, d.seesaw_slope_max),
            seesaw_height_max: c(self.seesaw_height_max, 0.2, 10.0, d.seesaw_height_max),
            seesaw_radius_easy: c(self.seesaw_radius_easy, 0.005, 0.3, d.seesaw_radius_easy),
            seesaw_radius: c(self.seesaw_radius, 0.01, 0.3, d.seesaw_radius),
            seesaw_offset: c(self.seesaw_offset, 0.0, 0.2, d.seesaw_offset),
            seesaw_density: cf(self.seesaw_density, 1.0, 2000.0, d.seesaw_density),
            seesaw_damping_easy: c(self.seesaw_damping_easy, 0.0, 100.0, d.seesaw_damping_easy),
            seesaw_damping_hard: c(self.seesaw_damping_hard, 0.0, 100.0, d.seesaw_damping_hard),
            seesaw_friction: cf(self.seesaw_friction, 0.0, 4.0, d.seesaw_friction),
            loose_count_max: self.loose_count_max.clamp(1, 16),
            loose_height_max: c(self.loose_height_max, 0.0, 2.0, d.loose_height_max),
            loose_height_min: c(self.loose_height_min, 0.02, 2.0, d.loose_height_min),
            loose_ball_prob: c(self.loose_ball_prob, 0.0, 1.0, d.loose_ball_prob),
            loose_bar_len_min,
            loose_bar_len_max: c(self.loose_bar_len_max, loose_bar_len_min, 10.0, d.loose_bar_len_max),
            loose_gap_min,
            loose_gap_max: c(self.loose_gap_max, loose_gap_min, 10.0, d.loose_gap_max),
            loose_density_easy: cf(self.loose_density_easy, 1.0, 2000.0, d.loose_density_easy),
            loose_density_hard: cf(self.loose_density_hard, 1.0, 2000.0, d.loose_density_hard),
            loose_friction: cf(self.loose_friction, 0.0, 4.0, d.loose_friction),
        }
    }
}
