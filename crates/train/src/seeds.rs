//! Every random choice of a run, derived from `config.seed` with
//! counter-based hashes ([`tobor_brain::rng::derive_key`]). Nothing here has
//! state, so a run is a pure function of (robot, config, library) and a
//! checkpoint needs no RNG state.
//!
//! # Disjoint course-seed streams
//!
//! `GenParams::seed` is a `u32`. Training courses always have the top bit
//! **clear** and validation courses always have it **set**, so no training
//! course can ever be generated from a validation seed, whatever `config.seed`
//! or the generation number is (the streams are disjoint by construction, not
//! merely unlikely to collide).

use tobor_brain::rng::derive_key;

/// Top bit of a course seed: set for validation, clear for training.
pub const VALIDATION_BIT: u32 = 0x8000_0000;

// Stream tags, one per purpose.
const TRAIN_COURSE: u64 = 0x7261_696E; // "rain"
const VALIDATION_COURSE: u64 = 0x7661_6C69; // "vali"
const EPISODE: u64 = 0x6570_6973; // "epis"
const ES: u64 = 0x6573_6573;
const INIT: u64 = 0x696E_6974;
const SWARM: u64 = 0x7377_726D;

/// Seed of generated training course `slot` of generation `generation`
/// (0-based: the generation being run). Top bit always clear.
pub fn training_course_seed(run_seed: u32, generation: u32, slot: u32) -> u32 {
    (derive_key(&[TRAIN_COURSE, run_seed as u64, generation as u64, slot as u64]) as u32)
        & !VALIDATION_BIT
}

/// Seed of validation course `index` of a run. Top bit always set.
pub fn validation_course_seed(run_seed: u32, index: u32) -> u32 {
    (derive_key(&[VALIDATION_COURSE, run_seed as u64, index as u64]) as u32) | VALIDATION_BIT
}

// Fixed test streams: no run seed in them.
const FIXED_COURSE: u64 = 0x6669_7864; // "fixd"
const FIXED_EVAL_TRY: u64 = 0x6674_7279; // "ftry"

/// Seed of fixed test course `index`: validation course `index` of every run
/// with `TrainConfig::fixed_test_courses`, and course `index` of the standard
/// test (`EvalStats::benchmark`). It depends on nothing but `index`. Top bit
/// always set, so no training course can be generated from it, whatever the
/// run's seed (training seeds always have it clear).
pub fn fixed_test_course_seed(index: u32) -> u32 {
    (derive_key(&[FIXED_COURSE, index as u64]) as u32) | VALIDATION_BIT
}

/// Randomisation seed of try `try_index` (≥ 1) on fixed test course `index`
/// ([`fixed_test_course_seed`]): the same for every run. A stream of its own,
/// independent of every seed training uses and of [`eval_try_seed`].
pub fn fixed_eval_try_seed(index: u32, try_index: u32) -> u64 {
    derive_key(&[FIXED_EVAL_TRY, index as u64, try_index as u64])
}

/// Episode (randomization) seed of course slot `slot` in generation
/// `generation`. Shared by every individual of that generation (common
/// random numbers).
pub fn episode_seed(run_seed: u32, generation: u32, slot: u32) -> u64 {
    derive_key(&[EPISODE, run_seed as u64, generation as u64, slot as u64])
}

/// Seed of the optimiser's perturbation noise.
pub fn es_seed(run_seed: u32) -> u64 {
    derive_key(&[ES, run_seed as u64])
}

/// Seed of the initial parameters.
pub fn init_seed(run_seed: u32) -> u64 {
    derive_key(&[INIT, run_seed as u64])
}

/// Noise key of swarm-replay pair `pair` at checkpoint `generation`. For a
/// reinforcement run, robot `r` of a swarm replay draws its random nudges
/// from `swarm_key(run_seed, generation, r)`.
pub fn swarm_key(run_seed: u32, generation: u32, pair: u32) -> u64 {
    derive_key(&[SWARM, run_seed as u64, generation as u64, pair as u64])
}

// Reinforcement streams.
const ATTEMPT: u64 = 0x6174_6D70; // "atmp"
const NUDGE: u64 = 0x6E75_6467; // "nudg"
const VALUE_INIT: u64 = 0x7661_6C75; // "valu"
const SHUFFLE: u64 = 0x7368_7566; // "shuf"

/// Randomization seed of attempt `attempt` of reinforcement round
/// `generation` (0-based: the round being run).
pub fn attempt_seed(run_seed: u32, generation: u32, attempt: u32) -> u64 {
    derive_key(&[ATTEMPT, run_seed as u64, generation as u64, attempt as u64])
}

/// Key of the random nudges of attempt `attempt` of round `generation`:
/// the nudge of output `j` at tick `t` is element `t · n_outputs + j` of
/// the standard-normal stream ([`tobor_brain::rng::fill_normal`]) times
/// that output's spread.
pub fn nudge_key(run_seed: u32, generation: u32, attempt: u32) -> u64 {
    derive_key(&[NUDGE, run_seed as u64, generation as u64, attempt as u64])
}

/// Seed of the reinforcement learner's value network's initial parameters.
pub fn value_init_seed(run_seed: u32) -> u64 {
    derive_key(&[VALUE_INIT, run_seed as u64])
}

// Evaluation streams.
const EVAL_TRY: u64 = 0x6576_7472; // "evtr"
const VALIDATION_KEY: u64 = 0x766B_6579; // "vkey"
const SAVED_KEY: u64 = 0x736B_6579; // "skey"

/// Key of validation course `index` for [`eval_try_seed`].
pub fn validation_course_key(index: u32) -> u64 {
    derive_key(&[VALIDATION_KEY, index as u64])
}

/// Key of the saved course with id `id` for [`eval_try_seed`]: a stable
/// hash of the id (64-bit FNV-1a), so it does not depend on where the
/// course sits in the library, and it differs from every validation key.
pub fn saved_course_key(id: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in id.as_bytes() {
        h ^= *b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    derive_key(&[SAVED_KEY, h])
}

/// Randomisation seed of evaluation try `try_index` (≥ 1; try 0 is the
/// plain try, seed 0 with no randomisation) on the course with key
/// `course_key` ([`validation_course_key`] or [`saved_course_key`]). It
/// comes from a stream of its own, so it is independent of every seed
/// training uses (`episode_seed`, `attempt_seed`: other stream tags of the
/// same 64-bit hash).
pub fn eval_try_seed(run_seed: u32, course_key: u64, try_index: u32) -> u64 {
    derive_key(&[EVAL_TRY, run_seed as u64, course_key, try_index as u64])
}

/// Seed of the reinforcement learner's minibatch shuffles.
pub fn shuffle_seed(run_seed: u32) -> u64 {
    derive_key(&[SHUFFLE, run_seed as u64])
}
