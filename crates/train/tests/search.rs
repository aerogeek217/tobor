//! Evolving bodies, stage 2: brain inheritance, pinned runs and the search
//! loop, with a small change function of our own (the real
//! `tobor_morph::structure::mutate` is written elsewhere).

use std::path::PathBuf;
use std::sync::atomic::AtomicBool;
use tobor_brain::Mlp;
use tobor_model::*;
use tobor_morph::structure::Mutation;
use tobor_train::search::{Search, SearchCheckpoint};
use tobor_train::*;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn robot(name: &str) -> RobotSpec {
    let p = root().join(format!("presets/robots/{name}.json"));
    serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap()
}

fn config(learner: Learner) -> TrainConfig {
    let mut c = TrainConfig::default();
    c.population = 8;
    c.courses_per_gen = 2;
    c.terrain.course_length_scales = 6.0;
    c.max_episode_secs = 4.0;
    c.brain.hidden = vec![8];
    c.eval_tries = 1;
    c.learner = learner;
    c
}

fn reinforcement() -> Learner {
    Learner::Reinforcement {
        settings: ReinforcementConfig {
            attempts: 8,
            minibatch: 256,
            epochs: 1,
            value_hidden: vec![8],
            ..ReinforcementConfig::default()
        },
    }
}

fn untimed(mut s: GenStats) -> GenStats {
    s.elapsed_secs = 0.0;
    s.steps_per_sec = 0.0;
    s
}

fn core_of(r: &RobotSpec) -> &PartSpec {
    r.parts.iter().find(|p| p.id == r.core).unwrap()
}

/// A new rangefinder on the core: one new input, behaviour unchanged.
fn add_sensor(body: &RobotSpec) -> Option<Mutation> {
    let mut r = body.clone();
    let id = r.sensors.iter().map(SensorSpec::id).max().unwrap_or(0) + 1;
    let core = core_of(&r).id;
    r.sensors.push(SensorSpec::Rangefinder {
        id,
        part: core,
        origin: Vec2::new(0.3, 0.35),
        angle: -0.25,
        range: 2.0,
    });
    Some(Mutation {
        robot: r,
        changes: vec![BodyChange::AddSensor { sensor: id, part: core }],
    })
}

/// A new bone on a new servo, standing up from the middle of the core.
fn grow(body: &RobotSpec) -> Option<Mutation> {
    let mut r = body.clone();
    let part = r.parts.iter().map(|p| p.id).max().unwrap() + 1;
    let joint = r.joints.iter().map(|j| j.id).max().unwrap_or(0) + 1;
    let core = core_of(&r).clone();
    let PartShape::Capsule { a, b, .. } = core.shape else { return None };
    let mid = Vec2::new(0.5 * (a.x + b.x), 0.5 * (a.y + b.y));
    r.parts.push(PartSpec {
        id: part,
        shape: PartShape::Capsule {
            a: mid,
            b: Vec2::new(mid.x, mid.y + 0.3),
            radius: 0.04,
        },
        density: 30.0,
        friction: 0.6,
        fragile: false,
    });
    r.joints.push(JointSpec {
        id: joint,
        a: core.id,
        b: part,
        anchor: mid,
        limits: Some(AngleLimits { min: -0.5, max: 0.5 }),
        motor: MotorSpec::Servo {
            max_torque: 10.0,
            max_speed: 8.0,
        },
    });
    Some(Mutation {
        robot: r,
        changes: vec![BodyChange::Grow {
            part,
            onto: core.id,
            joint,
        }],
    })
}

/// A wheel 5 % larger.
fn resize(body: &RobotSpec) -> Option<Mutation> {
    let mut r = body.clone();
    let i = r.parts.iter().position(|p| matches!(p.shape, PartShape::Circle { .. }))?;
    let part = r.parts[i].id;
    if let PartShape::Circle { radius, .. } = &mut r.parts[i].shape {
        *radius *= 1.05;
    }
    Some(Mutation {
        robot: r,
        changes: vec![BodyChange::Resize {
            part,
            length: 1.0,
            radius: 1.05,
        }],
    })
}

/// The test change function: one of the three above, chosen by the seed,
/// within `max_new_parts`; ids and order as `mutate` guarantees.
fn test_mutate(design: &RobotSpec, body: &RobotSpec, config: &BodySearchConfig, seed: u64) -> Option<Mutation> {
    let room = body.parts.len() < design.parts.len() + config.max_new_parts as usize;
    let m = match seed % 3 {
        0 if config.changes.sensors => add_sensor(body),
        1 if config.changes.grow && room => grow(body),
        2 if config.changes.resize => resize(body),
        _ => None,
    }?;
    (!has_errors(&validate_robot(&m.robot)) && m.robot != *body).then_some(m)
}

fn sensor_only(_: &RobotSpec, body: &RobotSpec, _: &BodySearchConfig, _: u64) -> Option<Mutation> {
    add_sensor(body)
}

fn search_config() -> BodySearchConfig {
    BodySearchConfig {
        variants: 4,
        stage_generations: 2,
        grace: 1,
        tries: 2,
        budget: BodyBudget {
            size: 2.0,
            mass: 2.0,
            power: 2.0,
        },
        ..BodySearchConfig::default()
    }
}

fn outputs(b: &BrainSnapshot, obs: &[f32]) -> Vec<f32> {
    let (mlp, p) = Mlp::from_snapshot(b).unwrap();
    let mut out = vec![0.0; mlp.n_outputs()];
    mlp.forward(&p, obs, &mut out, &mut mlp.scratch());
    out
}

fn check_inheritance(learner: Learner) {
    let rover = robot("rover");
    let mut parent = Trainer::new("p", rover.clone(), config(learner), vec![]).unwrap();
    let c = AtomicBool::new(false);
    for _ in 0..3 {
        parent.step(&c).unwrap();
    }
    // Grown (new joint inputs, new output) and with one rangefinder fewer
    // (an input removed).
    let mut child_robot = grow(&add_sensor(&rover).unwrap().robot).unwrap().robot;
    let removed = child_robot.sensors.remove(0).id();
    let child = Trainer::inherit("c", child_robot, &parent, vec![]).unwrap();
    assert_eq!(child.generation(), parent.generation());
    assert_eq!(child.difficulty(), parent.difficulty());
    assert_eq!(child.reference_scale(), Some(rover.scale()));
    let pb = parent.champion();
    let cb = child.champion();
    for k in 0..20u64 {
        let mut pobs = vec![0.0f32; pb.layout.n_inputs()];
        tobor_brain::rng::fill_normal(k, 0, &mut pobs);
        // The removed input reads 0 for the parent; the child's new inputs read
        // anything (their weights are 0).
        for (i, l) in pb.layout.inputs.iter().enumerate() {
            if l.group == IoGroup::Rangefinder && l.target == Some(removed) {
                pobs[i] = 0.0;
            }
        }
        let mut cobs = vec![0.0f32; cb.layout.n_inputs()];
        tobor_brain::rng::fill_normal(k + 1000, 0, &mut cobs);
        for (i, l) in cb.layout.inputs.iter().enumerate() {
            if let Some(j) = pb.layout.inputs.iter().position(|p| p == l) {
                cobs[i] = pobs[j];
            }
        }
        let po = outputs(&pb, &pobs);
        let co = outputs(&cb, &cobs);
        for (o, l) in cb.layout.outputs.iter().enumerate() {
            match pb.layout.outputs.iter().position(|p| p == l) {
                // Equal up to summation order: inputs that move to other
                // positions are added up in another order.
                Some(j) => assert!((co[o] - po[j]).abs() < 1e-5, "surviving output {l:?}: {} vs {}", co[o], po[j]),
                None => assert_eq!(co[o], 0.0, "new output {l:?}"),
            }
        }
    }
    if let (Some(pn), Some(cn)) = (parent.nudges(), child.nudges()) {
        let fresh = match &config(reinforcement()).learner {
            Learner::Reinforcement { settings } => settings.action_noise,
            _ => unreachable!(),
        };
        for (o, l) in cb.layout.outputs.iter().enumerate() {
            match pb.layout.outputs.iter().position(|p| p == l) {
                Some(j) => assert_eq!(cn[o], pn[j]),
                None => assert!((cn[o] - fresh).abs() < 1e-5),
            }
        }
    }
    // The child trains and saves like any run, and resumes exactly.
    let mut child = child;
    child.step(&c).unwrap();
    let json = serde_json::to_string(&child.checkpoint()).unwrap();
    let r = Trainer::restore(serde_json::from_str(&json).unwrap(), vec![]).unwrap();
    assert_eq!(r.champion(), child.champion());
    assert_eq!(r.generation(), parent.generation() + 1);
}

#[test]
fn a_child_inherits_its_parents_brain_by_id_evolution() {
    check_inheritance(Learner::Evolution);
}

#[test]
fn a_child_inherits_its_parents_brain_by_id_reinforcement() {
    check_inheritance(reinforcement());
}

#[test]
fn a_change_that_cannot_affect_behaviour_keeps_the_score() {
    for learner in [Learner::Evolution, reinforcement()] {
        let rover = robot("rover");
        let mut parent = Trainer::new("p", rover.clone(), config(learner), vec![]).unwrap();
        parent.step(&AtomicBool::new(false)).unwrap();
        let child = Trainer::inherit("c", add_sensor(&rover).unwrap().robot, &parent, vec![]).unwrap();
        assert_eq!(child.validation_score(3), parent.validation_score(3));
    }
}

#[test]
fn a_pinned_run_uses_its_reference_scale_everywhere_and_keeps_it() {
    let rover = robot("rover");
    let s = 2.0 * rover.scale();
    let mut t = Trainer::new_pinned("pin", rover.clone(), config(Learner::Evolution), vec![], Some(s)).unwrap();
    assert_eq!(t.scale(), s);
    assert!(t.generation_course_params().iter().all(|p| p.scale == s));
    assert_eq!(validation_params_at(s, t.config())[5].scale, s);
    let c = AtomicBool::new(false);
    t.step(&c).unwrap();
    let e = t.evaluate();
    let cp = t.checkpoint();
    assert_eq!(cp.reference_scale(), Some(s));
    assert_eq!(cp.scale(), s);
    let mut r = Trainer::restore(serde_json::from_str(&serde_json::to_string(&cp).unwrap()).unwrap(), vec![]).unwrap();
    assert_eq!(r.scale(), s);
    assert_eq!(r.evaluate(), e);
    assert_eq!(untimed(r.step(&c).unwrap()), untimed(t.step(&c).unwrap()));
    // Pinned to its own scale it is an ordinary run; unpinned, nothing is saved.
    let mut a = Trainer::new("o", rover.clone(), config(Learner::Evolution), vec![]).unwrap();
    let mut b = Trainer::new_pinned("o", rover.clone(), config(Learner::Evolution), vec![], Some(rover.scale())).unwrap();
    assert_eq!(untimed(a.step(&c).unwrap()), untimed(b.step(&c).unwrap()));
    assert!(serde_json::to_value(a.checkpoint()).unwrap().get("reference_scale").is_none());
    assert_eq!(a.checkpoint().reference_scale(), None);
    // A replay of a pinned run uses the scale too (it changes the time limit).
    let course = tobor_terrain::generate(&validation_params_at(s, t.config())[3]);
    let brain = t.champion();
    let cfg = t.config().clone();
    let req = |scale| ReplayRequest {
        replay_id: 0,
        run_id: "pin",
        generation: 1,
        robot: &rover,
        brain: &brain,
        config: &cfg,
        sigma: 0.0,
        nudges: None,
        reference_scale: scale,
        course: &course,
        body: None,
        who: ReplayWho::Champion,
    };
    let pinned = replay(&req(Some(s))).unwrap();
    let detail = t.validation_detail();
    assert_eq!(pinned.header.robots[0].result, detail[3].1);
}

fn run_search(rounds: u32, threads: usize, learner: Learner) -> (Search, Vec<(u32, GenStats)>) {
    let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
    pool.install(|| {
        let mut s = Search::new("s", robot("rover"), config(learner), search_config(), vec![], test_mutate).unwrap();
        let mut gens = Vec::new();
        let c = AtomicBool::new(false);
        for _ in 0..rounds {
            s.round(&c, &mut |id, _, g| gens.push((id, untimed(g.clone())))).unwrap();
        }
        (s, gens)
    })
}

fn brains(s: &Search) -> Vec<(u32, BrainSnapshot)> {
    s.living().into_iter().map(|id| (id, s.trainer(id).unwrap().champion())).collect()
}

#[test]
fn the_design_trains_exactly_as_an_ordinary_run() {
    for learner in [Learner::Evolution, reinforcement()] {
        let (_, gens) = run_search(2, 4, learner.clone());
        let body0: Vec<GenStats> = gens.iter().filter(|(id, _)| *id == 0).map(|(_, g)| {
            let mut g = g.clone();
            g.run_id = String::new();
            g
        }).collect();
        let mut t = Trainer::new("o", robot("rover"), config(learner), vec![]).unwrap();
        let c = AtomicBool::new(false);
        let ordinary: Vec<GenStats> = (0..body0.len())
            .map(|_| {
                let mut g = untimed(t.step(&c).unwrap());
                g.run_id = String::new();
                g
            })
            .collect();
        assert_eq!(body0.len(), 4);
        assert_eq!(body0, ordinary);
    }
}

#[test]
fn a_search_is_the_same_on_any_number_of_threads_and_across_a_resume() {
    for learner in [Learner::Evolution, reinforcement()] {
        let (a, ga) = run_search(3, 1, learner.clone());
        let (b, gb) = run_search(3, 8, learner.clone());
        assert_eq!(a.summary(), b.summary());
        assert_eq!(brains(&a), brains(&b));
        assert_eq!(ga, gb);
        // Stopped after round 1 and resumed.
        let (s1, _) = run_search(1, 4, learner.clone());
        let json = serde_json::to_string(&s1.checkpoint()).unwrap();
        drop(s1);
        let cp: SearchCheckpoint = serde_json::from_str(&json).unwrap();
        let mut r = Search::restore(cp, vec![], test_mutate).unwrap();
        let c = AtomicBool::new(false);
        for _ in 0..2 {
            r.round(&c, &mut |_, _, _| {}).unwrap();
        }
        assert_eq!(r.summary(), a.summary());
        assert_eq!(brains(&r), brains(&a));
        assert_eq!(serde_json::to_value(r.checkpoint()).unwrap()["summary"], serde_json::to_value(a.checkpoint()).unwrap()["summary"]);
    }
}

#[test]
fn rounds_follow_the_contract() {
    let mut cfg = search_config();
    cfg.variants = 5;
    cfg.grace = 1;
    let mut s = Search::new("r", robot("rover"), config(Learner::Evolution), cfg.clone(), vec![], test_mutate).unwrap();
    assert_eq!(s.living().len(), 5, "round 0 fills every place");
    assert!(s.summary().variants[1..].iter().all(|v| v.parent == Some(0) && v.born == 0 && !v.changes.is_empty()));
    let c = AtomicBool::new(false);
    for _ in 0..5 {
        let before = s.living();
        let rep = s.round(&c, &mut |_, _, _| {}).unwrap();
        // Ranks 1..n over the bodies compared, in the contract's order.
        assert_eq!(rep.ranked.iter().map(|r| r.1.rank).collect::<Vec<_>>(), (1..=before.len() as u32).collect::<Vec<_>>());
        for w in rep.ranked.windows(2) {
            let (x, y) = (&w[0].1.score, &w[1].1.score);
            assert!(
                x.completion > y.completion
                    || (x.completion == y.completion && x.progress > y.progress)
                    || (x.completion == y.completion && x.progress == y.progress && w[0].0 < w[1].0)
            );
        }
        assert_eq!(s.summary().best, rep.ranked[0].0);
        // Never the design, never a body within its grace.
        for id in &rep.retired {
            assert_ne!(*id, 0);
            let v = &s.summary().variants[*id as usize];
            assert!(v.scores.len() as u32 > cfg.grace);
            assert_eq!(v.retired, Some(rep.round));
        }
        // At most ceil(variants / 2) after retiring, plus protected bodies
        // ranked below that line; nobody within it is retired.
        let keep = (cfg.variants as usize).div_ceil(2);
        let after_retire = before.len() - rep.retired.len();
        let protected_below = rep.ranked[keep.min(rep.ranked.len())..]
            .iter()
            .filter(|(id, _)| *id == 0 || s.summary().variants[*id as usize].scores.len() as u32 <= cfg.grace)
            .count();
        assert!(after_retire <= keep + protected_below);
        assert!(rep.ranked[..keep.min(rep.ranked.len())].iter().all(|(id, _)| !rep.retired.contains(id)));
        // Breeding fills the places again; children of survivors only.
        assert_eq!(s.living().len(), cfg.variants as usize);
        for id in &rep.born {
            let v = &s.summary().variants[*id as usize];
            assert_eq!(v.born, rep.round);
            let p = v.parent.unwrap();
            assert!(before.contains(&p) && !rep.retired.contains(&p));
            assert_eq!(v.generations, s.summary().variants[p as usize].generations);
        }
    }
    assert!(s.summary().variants[0].retired.is_none());
    assert!(s.summary().variants.iter().any(|v| v.retired.is_some()), "something was retired");
    // Every body's generations continue its parent's: all living bodies are
    // at the same training age.
    let ages: Vec<u32> = s.living().iter().map(|id| s.trainer(*id).unwrap().generation()).collect();
    assert!(ages.iter().all(|a| *a <= 10));
}

#[test]
fn a_place_stays_empty_when_no_change_fits() {
    fn never(_: &RobotSpec, _: &RobotSpec, _: &BodySearchConfig, _: u64) -> Option<Mutation> {
        None
    }
    let mut s = Search::new("e", robot("rover"), config(Learner::Evolution), search_config(), vec![], never).unwrap();
    assert_eq!(s.living(), vec![0]);
    let rep = s.round(&AtomicBool::new(false), &mut |_, _, _| {}).unwrap();
    assert_eq!(rep.ranked.len(), 1);
    assert!(rep.born.is_empty());
    // A search with only the design is an ordinary run of it.
    let mut t = Trainer::new("o", robot("rover"), config(Learner::Evolution), vec![]).unwrap();
    let c = AtomicBool::new(false);
    t.step(&c).unwrap();
    t.step(&c).unwrap();
    assert_eq!(s.trainer(0).unwrap().champion(), t.champion());
    let _ = sensor_only;
}

#[test]
fn a_child_of_an_unchanging_change_starts_with_its_parents_score() {
    let s = Search::new("u", robot("rover"), config(Learner::Evolution), search_config(), vec![], sensor_only).unwrap();
    let design = s.trainer(0).unwrap().validation_score(2);
    for id in s.living() {
        assert_eq!(s.trainer(id).unwrap().validation_score(2), design, "body {id}");
    }
}

#[test]
fn a_copies_only_search_breeds_unchanged_copies_that_start_from_their_parents() {
    use tobor_train::search::copy_mutate;
    let mut s = Search::new("c", robot("rover"), config(reinforcement()), search_config(), vec![], copy_mutate).unwrap();
    let design = robot("rover");
    let c = AtomicBool::new(false);
    // Round 0: every child is the design itself, with its brain and score.
    let score0 = s.trainer(0).unwrap().validation_score(2);
    for id in s.living() {
        assert_eq!(s.robots()[&id], design, "body {id}");
        assert_eq!(s.trainer(id).unwrap().validation_score(2), score0, "body {id}");
    }
    for _ in 0..3 {
        let rep = s.round(&c, &mut |_, _, _| {}).unwrap();
        for id in &rep.born {
            let v = &s.summary().variants[*id as usize];
            assert!(v.changes.is_empty());
            let p = v.parent.unwrap();
            assert_eq!(s.robots()[id], s.robots()[&p]);
            assert_eq!(s.trainer(*id).unwrap().champion(), s.trainer(p).unwrap().champion());
        }
    }
    assert!(s.summary().variants.len() > search_config().variants as usize, "children were bred after round 0");
    // Bodies diverge only in their brains.
    assert!(s.robots().values().all(|r| *r == design));
}

#[test]
fn step_by_step_driving_saves_and_resumes_mid_round_exactly() {
    let (whole, _) = run_search(2, 4, reinforcement());
    let mut s = Search::new("s", robot("rover"), config(reinforcement()), search_config(), vec![], test_mutate).unwrap();
    let c = AtomicBool::new(false);
    // Round 1 through the step-by-step interface.
    while let Some((id, target)) = s.next_training() {
        let t = s.trainer_mut(id).unwrap();
        while t.generation() < target {
            t.step(&c).unwrap();
        }
    }
    s.finish_round();
    // Round 2: one body and one generation of the next, then save.
    let (id, _) = s.next_training().unwrap();
    s.trainer_mut(id).unwrap().step(&c).unwrap();
    let json = serde_json::to_string(&s.checkpoint()).unwrap();
    drop(s);
    let mut r = Search::restore(serde_json::from_str(&json).unwrap(), vec![], test_mutate).unwrap();
    assert_eq!(r.next_training().map(|x| x.0), Some(id));
    r.round(&c, &mut |_, _, _| {}).unwrap();
    assert_eq!(r.summary(), whole.summary());
    assert_eq!(brains(&r), brains(&whole));
}

/// A brain of rover trained for `generations` generations, as saved.
fn trained_brain(learner: Learner, generations: u32) -> Checkpoint {
    let mut t = Trainer::new("brain", robot("rover"), config(learner), vec![]).unwrap();
    let c = AtomicBool::new(false);
    for _ in 0..generations {
        t.step(&c).unwrap();
    }
    t.checkpoint()
}

fn from_brain_rounds(cp: &Checkpoint, rounds: u32, threads: usize) -> (Search, Vec<(u32, u32)>) {
    let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
    pool.install(|| {
        let mut s = Search::from_brain("fb", cp.clone(), search_config(), vec![], test_mutate).unwrap();
        let mut gens = Vec::new();
        let c = AtomicBool::new(false);
        for _ in 0..rounds {
            s.round(&c, &mut |id, t, _| gens.push((id, t.generation()))).unwrap();
        }
        (s, gens)
    })
}

#[test]
fn a_search_from_a_brain_continues_it_as_body_0_and_counts_rounds_from_its_generation() {
    let g = 3;
    let stage = search_config().stage_generations;
    let cp = trained_brain(Learner::Evolution, g);
    let s = Search::from_brain("fb", cp.clone(), search_config(), vec![], test_mutate).unwrap();
    assert_eq!(s.summary().start_generation, g);
    assert_eq!(s.summary().variants[0].generations, g);
    assert_eq!(s.round_target(), g + stage);
    assert_eq!(s.design(), cp.robot());
    assert_eq!(s.train_config(), cp.config());
    // Body 0 is the brain's run itself: its id and its (absent) pin.
    let body0 = s.trainer(0).unwrap();
    assert_eq!(body0.run_id(), "brain");
    assert_eq!(body0.reference_scale(), None);
    assert_eq!(body0.generation(), g);
    // The first changed bodies are bred from it and inherit its age and scale.
    assert_eq!(s.living().len(), search_config().variants as usize);
    for id in s.living().into_iter().skip(1) {
        let v = &s.summary().variants[id as usize];
        assert_eq!((v.parent, v.born, v.generations), (Some(0), 0, g), "body {id}");
        let t = s.trainer(id).unwrap();
        assert_eq!(t.generation(), g);
        assert_eq!(t.reference_scale(), Some(robot("rover").scale()));
    }

    // Round 1 trains every living body from G to G + stage, one generation at a time.
    let (s, gens) = from_brain_rounds(&cp, 1, 4);
    for id in 0..search_config().variants {
        let mine: Vec<u32> = gens.iter().filter(|(b, _)| *b == id).map(|(_, x)| *x).collect();
        assert_eq!(mine, (g + 1..=g + stage).collect::<Vec<_>>(), "body {id}");
    }
    for v in s.summary().variants.iter().filter(|v| v.born == 0) {
        assert_eq!(v.scores[0].generations, g + stage, "body {}", v.id);
    }
    // Children bred after round 1 carry the training age of their parent.
    for v in s.summary().variants.iter().filter(|v| v.born == 1) {
        assert_eq!(v.generations, g + stage);
    }
    assert_eq!(s.round_target(), g + 2 * stage);
    // Body 0 trained exactly as the brain would have alone.
    let mut alone = Trainer::restore(cp, vec![]).unwrap();
    let c = AtomicBool::new(false);
    for _ in 0..stage {
        alone.step(&c).unwrap();
    }
    assert_eq!(s.trainer(0).unwrap().champion(), alone.champion());
    assert_eq!(s.trainer(0).unwrap().checkpoint().run_id(), "brain");
}

#[test]
fn a_search_from_a_brain_is_deterministic_and_resumes_exactly() {
    for learner in [Learner::Evolution, reinforcement()] {
        let cp = trained_brain(learner, 2);
        let (a, ga) = from_brain_rounds(&cp, 2, 1);
        let (b, gb) = from_brain_rounds(&cp, 2, 8);
        assert_eq!(a.summary(), b.summary());
        assert_eq!(brains(&a), brains(&b));
        assert_eq!(ga, gb);
        // Saved after round 1 and restored.
        let (s1, _) = from_brain_rounds(&cp, 1, 4);
        let json = serde_json::to_string(&s1.checkpoint()).unwrap();
        drop(s1);
        let mut r = Search::restore(serde_json::from_str(&json).unwrap(), vec![], test_mutate).unwrap();
        assert_eq!(r.summary().start_generation, 2);
        r.round(&AtomicBool::new(false), &mut |_, _, _| {}).unwrap();
        assert_eq!(r.summary(), a.summary());
        assert_eq!(brains(&r), brains(&a));
    }
}

#[test]
fn a_search_saved_before_start_generation_continues_as_before() {
    let (s, _) = run_search(1, 4, Learner::Evolution);
    let mut v = serde_json::to_value(s.checkpoint()).unwrap();
    v["summary"].as_object_mut().unwrap().remove("start_generation");
    let r = Search::restore(serde_json::from_value(v).unwrap(), vec![], test_mutate).unwrap();
    assert_eq!(r.summary().start_generation, 0);
    assert_eq!(r.round_target(), 2 * search_config().stage_generations);
    assert_eq!(r.summary(), s.summary());
}

#[test]
fn a_brain_that_tunes_its_body_cannot_start_a_search() {
    let mut cfg = config(Learner::Evolution);
    cfg.body = Some(BodyTuning::default());
    let t = Trainer::new("tuned", robot("rover"), cfg, vec![]).unwrap();
    let e = match Search::from_brain("x", t.checkpoint(), search_config(), vec![], test_mutate) {
        Err(e) => e,
        Ok(_) => panic!("a body-tuning brain was accepted"),
    };
    match e {
        TrainError::InvalidConfig(issues) => {
            assert_eq!(issues.len(), 1);
            assert!(issues[0].message.contains("tuning its body"), "{}", issues[0].message);
        }
        other => panic!("{other:?}"),
    }
}

// ---------------------------------------------------------------------------
// Reverting to a body
// ---------------------------------------------------------------------------

/// A search of `rounds` rounds with every body's newest saved state, as a
/// body's run keeps it (the last one of a retired body is at the generation
/// it was retired at).
fn run_saving(rounds: u32) -> (Search, std::collections::BTreeMap<u32, Checkpoint>) {
    let mut s = Search::new("rv", robot("rover"), config(Learner::Evolution), search_config(), vec![], test_mutate).unwrap();
    let mut saved = std::collections::BTreeMap::new();
    let c = AtomicBool::new(false);
    for _ in 0..rounds {
        s.round(&c, &mut |id, t, _| {
            saved.insert(id, t.checkpoint());
        })
        .unwrap();
    }
    (s, saved)
}

/// Every body made from `id` through `parent` links, ascending, worked out
/// the long way.
fn descendants(summary: &BodySearchSummary, id: u32) -> Vec<u32> {
    summary
        .variants
        .iter()
        .filter(|v| !v.removed && v.id != id)
        .filter(|v| {
            let mut p = v.parent;
            while let Some(q) = p {
                if q == id {
                    return true;
                }
                p = summary.variants[q as usize].parent;
            }
            false
        })
        .map(|v| v.id)
        .collect()
}

fn refusal(r: Result<Vec<u32>, TrainError>) -> String {
    match r {
        Err(TrainError::InvalidConfig(i)) => i[0].message.clone(),
        other => panic!("expected a refusal, got {other:?}"),
    }
}

/// A retired body that is not removed, with bodies made from it if there
/// is one.
fn a_retired_body(s: &Search) -> u32 {
    let retired: Vec<u32> = s.summary().variants.iter().filter(|v| v.retired.is_some() && !v.removed).map(|v| v.id).collect();
    assert!(!retired.is_empty(), "something was retired");
    *retired.iter().find(|id| !descendants(s.summary(), **id).is_empty()).unwrap_or(&retired[0])
}

#[test]
fn reverting_removes_every_body_made_from_it_and_nothing_else() {
    let (mut s, _) = run_saving(3);
    let before = s.summary().clone();
    let gone = descendants(&before, 0);
    assert!(gone.iter().any(|id| before.variants[*id as usize].parent != Some(0)), "a body made through another");
    let living_before = s.living();
    let brain0 = s.trainer(0).unwrap().champion();
    let removed = s.revert(0, None).unwrap();
    assert_eq!(removed, gone);
    let after = s.summary();
    assert_eq!(after.round, before.round);
    assert_eq!(after.variants.len(), before.variants.len());
    assert_eq!(s.robots().len(), before.variants.len(), "removed bodies keep their robots");
    assert_eq!(s.living(), vec![0]);
    for id in &removed {
        let (b, a) = (&before.variants[*id as usize], &after.variants[*id as usize]);
        assert!(a.removed);
        assert_eq!(a.retired, b.retired.or(Some(before.round)), "body {id}");
        assert!(s.trainer(*id).is_none());
        // Otherwise as it was.
        let mut a = a.clone();
        a.removed = false;
        a.retired = b.retired;
        assert_eq!(&a, b);
    }
    let mut x = after.variants[0].clone();
    assert_eq!(x.restored, Some(before.round));
    x.restored = None;
    assert_eq!(x, before.variants[0]);
    assert_eq!(s.trainer(0).unwrap().champion(), brain0);
    assert_eq!(after.best, 0);
    assert!(living_before.len() > 1);

    // A changed body: only what was made from it goes.
    let (mut s, saved) = run_saving(3);
    let before = s.summary().clone();
    let x = a_retired_body(&s);
    let gone = descendants(&before, x);
    let brains_before: Vec<_> = brains(&s).into_iter().filter(|(id, _)| !gone.contains(id)).collect();
    assert_eq!(s.revert(x, Some(saved[&x].clone())).unwrap(), gone);
    for v in &s.summary().variants {
        if gone.contains(&v.id) || v.id == x {
            continue;
        }
        assert_eq!(v, &before.variants[v.id as usize], "body {} is untouched", v.id);
    }
    let brains_after: Vec<_> = brains(&s).into_iter().filter(|(id, _)| *id != x).collect();
    assert_eq!(brains_after, brains_before);
}

#[test]
fn a_retired_body_lives_again_and_makes_up_the_generations_it_missed() {
    let (mut s, saved) = run_saving(3);
    let x = a_retired_body(&s);
    let at = s.summary().variants[x as usize].generations;
    let round = s.summary().round;
    let scores = s.summary().variants[x as usize].scores.clone();
    s.revert(x, Some(saved[&x].clone())).unwrap();
    let v = &s.summary().variants[x as usize];
    assert_eq!((v.retired, v.restored, v.removed), (None, Some(round), false));
    assert_eq!(v.scores, scores, "it keeps its scores");
    assert!(s.living().contains(&x));
    assert_eq!(s.trainer(x).unwrap().generation(), at);
    assert_eq!(s.trainer(x).unwrap().champion(), saved[&x].brain().clone());
    let target = s.round_target();
    assert!(at < target);
    let mut gens = Vec::new();
    let rep = s.round(&AtomicBool::new(false), &mut |id, t, _| {
        if id == x {
            gens.push(t.generation());
        }
    })
    .unwrap();
    assert_eq!(gens, (at + 1..=target).collect::<Vec<_>>());
    assert_eq!(rep.round, round + 1);
    let v = &s.summary().variants[x as usize];
    assert_eq!(v.scores.last().unwrap().round, round + 1);
    assert_eq!(v.scores.last().unwrap().generations, target);
    assert!(!rep.retired.contains(&x));
}

#[test]
fn a_body_reverted_to_counts_only_its_later_comparisons_toward_grace() {
    let (s, saved) = run_saving(3);
    let c = AtomicBool::new(false);
    // A retired body that, brought back without `restored`, would be
    // retired again at once (its earlier comparisons use up its grace).
    let mut shown = false;
    for x in s.summary().variants.iter().filter(|v| v.retired.is_some()).map(|v| v.id) {
        let mut cp = serde_json::to_value(s.checkpoint()).unwrap();
        let mut a = Search::restore(serde_json::from_value(cp.clone()).unwrap(), vec![], test_mutate).unwrap();
        a.revert(x, Some(saved[&x].clone())).unwrap();
        cp = serde_json::to_value(a.checkpoint()).unwrap();
        cp["summary"]["variants"][x as usize]["restored"] = serde_json::Value::Null;
        let mut b = Search::restore(serde_json::from_value(cp).unwrap(), vec![], test_mutate).unwrap();
        let ra = a.round(&c, &mut |_, _, _| {}).unwrap();
        let rb = b.round(&c, &mut |_, _, _| {}).unwrap();
        assert_eq!(ra.ranked, rb.ranked);
        assert!(!ra.retired.contains(&x), "body {x} is protected after the revert");
        if rb.retired.contains(&x) {
            assert!(a.summary().variants[x as usize].scores.len() as u32 > search_config().grace);
            shown = true;
        }
    }
    assert!(shown, "some body would have been retired again without the rule");
}

#[test]
fn the_breed_step_after_a_revert_breeds_from_the_body_reverted_to_only() {
    let (mut s, saved) = run_saving(3);
    let x = a_retired_body(&s);
    s.revert(x, Some(saved[&x].clone())).unwrap();
    let c = AtomicBool::new(false);
    let rep = s.round(&c, &mut |_, _, _| {}).unwrap();
    assert!(!rep.born.is_empty());
    for id in &rep.born {
        assert_eq!(s.summary().variants[*id as usize].parent, Some(x), "body {id}");
    }
    // The step after is ordinary again: parents drawn from every survivor.
    let mut others = false;
    for _ in 0..3 {
        let before = s.living();
        let rep = s.round(&c, &mut |_, _, _| {}).unwrap();
        for id in &rep.born {
            let p = s.summary().variants[*id as usize].parent.unwrap();
            assert!(before.contains(&p) && !rep.retired.contains(&p));
            others |= p != x;
        }
    }
    assert!(others, "a later breed step used another parent");
}

#[test]
fn best_after_a_revert_is_the_best_ranked_body_still_living() {
    let (mut s, saved) = run_saving(3);
    let x = a_retired_body(&s);
    s.revert(x, Some(saved[&x].clone())).unwrap();
    let sum = s.summary();
    let expect = sum
        .variants
        .iter()
        .filter(|v| !v.removed && v.retired.is_none())
        .filter_map(|v| v.scores.iter().find(|r| r.round == sum.round).map(|r| (r.rank, v.id)))
        .min()
        .unwrap()
        .1;
    assert_eq!(sum.best, expect);
    assert!(!sum.variants[sum.best as usize].removed);
    // Before the first round there is no comparison: 0.
    let mut s = Search::new("b", robot("rover"), config(Learner::Evolution), search_config(), vec![], test_mutate).unwrap();
    assert_eq!(s.revert(0, None).unwrap(), (1..search_config().variants).collect::<Vec<_>>());
    assert_eq!(s.summary().best, 0);
    assert_eq!(s.living(), vec![0]);
    // And the breed step of round 1 fills the places from body 0.
    let rep = s.round(&AtomicBool::new(false), &mut |_, _, _| {}).unwrap();
    assert!(rep.born.iter().all(|id| s.summary().variants[*id as usize].parent == Some(0)));
    assert_eq!(s.living().len(), search_config().variants as usize);
}

#[test]
fn a_reverted_search_saves_and_resumes_exactly() {
    let (mut s, saved) = run_saving(3);
    let x = a_retired_body(&s);
    s.revert(x, Some(saved[&x].clone())).unwrap();
    let json = serde_json::to_string(&s.checkpoint()).unwrap();
    let mut r = Search::restore(serde_json::from_str(&json).unwrap(), vec![], test_mutate).unwrap();
    assert_eq!(r.summary(), s.summary());
    assert_eq!(brains(&r), brains(&s));
    assert_eq!(r.robots(), s.robots());
    let c = AtomicBool::new(false);
    for _ in 0..2 {
        let a = s.round(&c, &mut |_, _, _| {}).unwrap();
        let b = r.round(&c, &mut |_, _, _| {}).unwrap();
        assert_eq!(a, b);
    }
    assert_eq!(r.summary(), s.summary());
    assert_eq!(brains(&r), brains(&s));
}

#[test]
fn a_revert_that_cannot_be_done_is_refused_and_changes_nothing() {
    let (mut s, saved) = run_saving(3);
    let x = a_retired_body(&s);
    let before = s.summary().clone();
    let n = before.variants.len() as u32;
    assert!(refusal(s.revert(n, None)).contains("no body"));
    // A living body with nothing made from it.
    let leaf = s.living().into_iter().find(|id| descendants(&before, *id).is_empty()).expect("a living body with no children");
    assert!(refusal(s.revert(leaf, None)).contains("nothing to take back"));
    // A retired body needs its saved brain, a living one must not get one.
    assert!(refusal(s.revert(x, None)).contains("saved brain is needed"));
    assert!(refusal(s.revert(0, Some(saved[&0].clone()))).contains("needs no saved brain"));
    // Not that body's saved brain: another run, another generation.
    let other = *saved.keys().find(|id| **id != x && **id != 0).unwrap();
    assert!(refusal(s.revert(x, Some(saved[&other].clone()))).contains("not body"));
    let mut t = Trainer::restore(saved[&x].clone(), vec![]).unwrap();
    t.step(&AtomicBool::new(false)).unwrap();
    assert!(refusal(s.revert(x, Some(t.checkpoint()))).contains("not body"));
    assert_eq!(s.summary(), &before);
    // A removed body.
    let gone = s.revert(0, None).unwrap();
    assert!(refusal(s.revert(gone[0], None)).contains("was removed"));
}

/// `s` as a separate copy, through its checkpoint.
fn copy_of(s: &Search) -> Search {
    let json = serde_json::to_string(&s.checkpoint()).unwrap();
    Search::restore(serde_json::from_str(&json).unwrap(), vec![], test_mutate).unwrap()
}

#[test]
fn a_body_reverted_to_gets_a_child_even_when_no_place_is_free() {
    let (s, saved) = run_saving(3);
    let c = AtomicBool::new(false);
    let variants = search_config().variants as usize;
    let mut shown = false;
    for x in s.summary().variants.iter().filter(|v| v.retired.is_some()).map(|v| v.id).collect::<Vec<_>>() {
        let mut a = copy_of(&s);
        a.revert(x, Some(saved[&x].clone())).unwrap();
        let mut b = copy_of(&a);
        let before = a.living().len();
        let rep = a.round(&c, &mut |_, _, _| {}).unwrap();
        // Saved and restored around it, the same.
        assert_eq!(b.round(&c, &mut |_, _, _| {}).unwrap(), rep);
        assert_eq!(b.summary(), a.summary());
        let after_retire = before - rep.retired.len();
        assert!(!rep.retired.contains(&x));
        if after_retire >= variants {
            assert_eq!(rep.born.len(), 1, "body {x}: one child, no place free");
            assert_eq!(a.summary().variants[rep.born[0] as usize].parent, Some(x));
            assert_eq!(a.living().len(), after_retire + 1);
            if after_retire == variants {
                assert_eq!(a.living().len(), variants + 1);
            }
            shown = true;
        } else {
            assert_eq!(rep.born.len(), variants - after_retire);
            assert!(rep.born.iter().all(|id| a.summary().variants[*id as usize].parent == Some(x)));
        }
        // The step after is ordinary: it fills only free places.
        let before = a.living().len();
        let rep = a.round(&c, &mut |_, _, _| {}).unwrap();
        assert_eq!(rep.born.len(), variants.saturating_sub(before - rep.retired.len()));
    }
    assert!(shown, "a revert with no free place");
}

#[test]
fn a_body_reverted_to_is_not_retired_before_its_child_is_made_even_without_grace() {
    let (s, saved) = run_saving(3);
    let c = AtomicBool::new(false);
    let keep = search_config().variants.div_ceil(2) as usize;
    let mut low = false;
    for x in s.summary().variants.iter().filter(|v| v.retired.is_some()).map(|v| v.id).collect::<Vec<_>>() {
        // The same search with no protection at all.
        let mut json = serde_json::to_value(s.checkpoint()).unwrap();
        json["summary"]["config"]["grace"] = 0.into();
        let mut a = Search::restore(serde_json::from_value(json).unwrap(), vec![], test_mutate).unwrap();
        a.revert(x, Some(saved[&x].clone())).unwrap();
        let rep = a.round(&c, &mut |_, _, _| {}).unwrap();
        low |= rep.ranked.iter().position(|r| r.0 == x).unwrap() >= keep;
        assert!(!rep.retired.contains(&x), "body {x} retired at once");
        assert!(rep.born.iter().any(|id| a.summary().variants[*id as usize].parent == Some(x)), "body {x} has no child");
        // From the comparison after that it is a body like any other.
        let rep = a.round(&c, &mut |_, _, _| {}).unwrap();
        let rank = rep.ranked.iter().position(|r| r.0 == x).unwrap();
        assert_eq!(rep.retired.contains(&x), rank >= keep);
    }
    assert!(low, "a body reverted to that ranked in the weaker half");
}

#[test]
fn every_body_reverted_to_before_a_round_gets_a_child_of_its_own() {
    let (s, saved) = run_saving(4);
    let c = AtomicBool::new(false);
    let variants = search_config().variants as usize;
    let sum = s.summary();
    let retired: Vec<u32> = sum.variants.iter().filter(|v| v.retired.is_some()).map(|v| v.id).collect();
    // Two retired bodies, neither made from the other.
    let (x, y) = retired
        .iter()
        .flat_map(|&x| retired.iter().map(move |&y| (x, y)))
        .find(|&(x, y)| x < y && !descendants(sum, x).contains(&y) && !descendants(sum, y).contains(&x))
        .expect("two retired bodies apart");
    let mut a = copy_of(&s);
    a.revert(x, Some(saved[&x].clone())).unwrap();
    a.revert(y, Some(saved[&y].clone())).unwrap();
    let mut b = copy_of(&a);
    let before = a.living().len();
    let rep = a.round(&c, &mut |_, _, _| {}).unwrap();
    assert_eq!(b.round(&c, &mut |_, _, _| {}).unwrap(), rep);
    assert!(!rep.retired.contains(&x) && !rep.retired.contains(&y));
    let free = variants.saturating_sub(before - rep.retired.len());
    assert_eq!(rep.born.len(), free.max(2));
    let parents: Vec<u32> = rep.born.iter().map(|id| a.summary().variants[*id as usize].parent.unwrap()).collect();
    // The first places one each, best-ranked first; any others among them.
    let rank = |id: u32| rep.ranked.iter().position(|r| r.0 == id).unwrap();
    let first = if rank(x) < rank(y) { [x, y] } else { [y, x] };
    assert_eq!(parents[..2], first);
    assert!(parents.iter().all(|p| *p == x || *p == y));
    assert_eq!(a.summary(), b.summary());
    assert_eq!(brains(&a), brains(&b));
}

// ---------------------------------------------------------------------------
// Keeping the bodies as they are
// ---------------------------------------------------------------------------

/// Bodies ever made, with their parents.
fn family(s: &Search) -> Vec<(u32, Option<u32>)> {
    s.summary().variants.iter().map(|v| (v.id, v.parent)).collect()
}

#[test]
fn a_held_search_trains_and_compares_but_retires_and_makes_no_body() {
    let (mut s, _) = run_search(1, 4, Learner::Evolution);
    assert!(s.evolving());
    s.set_evolving(false);
    let living = s.living();
    let all = family(&s);
    let c = AtomicBool::new(false);
    for r in 2..=4 {
        let target = s.round_target();
        let rep = s.round(&c, &mut |_, _, _| {}).unwrap();
        assert_eq!(rep.round, r);
        assert!(rep.retired.is_empty() && rep.born.is_empty());
        assert_eq!(s.living(), living);
        assert_eq!(family(&s), all);
        assert_eq!(s.summary().round, r);
        assert_eq!(s.summary().best, rep.ranked[0].0);
        assert_eq!(rep.ranked.len(), living.len());
        for id in &living {
            let v = &s.summary().variants[*id as usize];
            let last = v.scores.last().unwrap();
            assert_eq!((last.round, last.generations), (r, target));
            assert_eq!(v.generations, target);
            assert_eq!(s.trainer(*id).unwrap().generation(), target);
        }
    }
    assert!(!s.summary().evolving);
}

#[test]
fn a_search_released_after_held_rounds_retires_and_breeds_by_the_usual_rules() {
    let mut cfg = search_config();
    cfg.grace = 2;
    let mut s = Search::new("h", robot("rover"), config(Learner::Evolution), cfg.clone(), vec![], test_mutate).unwrap();
    s.set_evolving(false);
    let c = AtomicBool::new(false);
    for _ in 0..3 {
        s.round(&c, &mut |_, _, _| {}).unwrap();
    }
    assert_eq!(s.living().len(), cfg.variants as usize);
    s.set_evolving(true);
    // Three comparisons made while held count toward a grace of 2: the
    // bodies ranked below the line are retired at once.
    let before = s.living();
    let rep = s.round(&c, &mut |_, _, _| {}).unwrap();
    let keep = cfg.variants.div_ceil(2) as usize;
    let expect: Vec<u32> = rep.ranked[keep..].iter().map(|r| r.0).filter(|id| *id != 0).collect();
    let mut retired = rep.retired.clone();
    retired.sort();
    let mut expect = expect;
    expect.sort();
    assert_eq!(retired, expect);
    assert!(!retired.is_empty());
    assert_eq!(rep.born.len(), retired.len());
    for id in &rep.born {
        let p = s.summary().variants[*id as usize].parent.unwrap();
        assert!(before.contains(&p) && !rep.retired.contains(&p));
    }
}

#[test]
fn held_rounds_save_and_resume_exactly_mid_round_too() {
    let c = AtomicBool::new(false);
    let held = |s: &mut Search| {
        s.set_evolving(false);
    };
    // Uninterrupted: one ordinary round, then two held ones.
    let (mut whole, _) = run_search(1, 4, reinforcement());
    held(&mut whole);
    for _ in 0..2 {
        whole.round(&c, &mut |_, _, _| {}).unwrap();
    }
    // The same, saved after the first held round and in the middle of the
    // second, both times through JSON.
    let (mut s, _) = run_search(1, 4, reinforcement());
    held(&mut s);
    s.round(&c, &mut |_, _, _| {}).unwrap();
    let mut s = Search::restore(serde_json::from_str(&serde_json::to_string(&s.checkpoint()).unwrap()).unwrap(), vec![], test_mutate).unwrap();
    assert!(!s.evolving());
    let (id, _) = s.next_training().unwrap();
    s.trainer_mut(id).unwrap().step(&c).unwrap();
    let json = serde_json::to_string(&s.checkpoint()).unwrap();
    drop(s);
    let mut r = Search::restore(serde_json::from_str(&json).unwrap(), vec![], test_mutate).unwrap();
    assert!(!r.evolving());
    r.round(&c, &mut |_, _, _| {}).unwrap();
    assert_eq!(r.summary(), whole.summary());
    assert_eq!(brains(&r), brains(&whole));
}

#[test]
fn a_search_saved_before_evolving_existed_restores_evolving() {
    let (s, _) = run_search(1, 4, Learner::Evolution);
    let mut v = serde_json::to_value(s.checkpoint()).unwrap();
    v["summary"].as_object_mut().unwrap().remove("evolving");
    let r = Search::restore(serde_json::from_value(v).unwrap(), vec![], test_mutate).unwrap();
    assert!(r.evolving());
    assert_eq!(r.summary(), s.summary());
}

#[test]
fn a_held_round_makes_no_child_for_a_body_reverted_to_and_does_not_owe_it_later() {
    let (s, saved) = run_saving(3);
    let x = a_retired_body(&s);
    let mut a = copy_of(&s);
    a.revert(x, Some(saved[&x].clone())).unwrap();
    a.set_evolving(false);
    let c = AtomicBool::new(false);
    let living = a.living();
    let rep = a.round(&c, &mut |_, _, _| {}).unwrap();
    assert!(rep.born.is_empty() && rep.retired.is_empty());
    assert_eq!(a.living(), living);
    // Released: an ordinary step, which fills only free places.
    a.set_evolving(true);
    let before = a.living().len();
    let rep = a.round(&c, &mut |_, _, _| {}).unwrap();
    let variants = search_config().variants as usize;
    assert_eq!(rep.born.len(), variants.saturating_sub(before - rep.retired.len()));
}

// ---------------------------------------------------------------------------
// Changing the settings
// ---------------------------------------------------------------------------

/// Training settings that show in every generation: more individuals and
/// another course count.
fn changed_train() -> TrainConfig {
    let mut c = config(Learner::Evolution);
    c.population = 12;
    c.courses_per_gen = 3;
    c.fitness.finish_bonus += 1.0;
    c
}

fn settings(train: TrainConfig, search: BodySearchConfig) -> SearchSettings {
    SearchSettings { train, search }
}

/// Trains every body of the round in progress to its end through the
/// step-by-step interface; returns (body, generation, episodes) of every
/// generation trained.
fn train_round(s: &mut Search) -> Vec<(u32, u32, u32)> {
    let c = AtomicBool::new(false);
    let mut out = Vec::new();
    while let Some((id, target)) = s.next_training() {
        let t = s.trainer_mut(id).unwrap();
        while t.generation() < target {
            let g = t.step(&c).unwrap();
            out.push((id, g.generation, g.episodes));
        }
    }
    out
}

#[test]
fn a_change_mid_round_waits_for_the_round_to_end() {
    let (mut s, _) = run_search(1, 4, Learner::Evolution);
    let end = s.round_target();
    assert_eq!(end, s.summary().round_end);
    let c = AtomicBool::new(false);
    // The first body trains one generation of the round, then the request.
    let (first, _) = s.next_training().unwrap();
    let g = s.trainer_mut(first).unwrap().step(&c).unwrap();
    let mut search = search_config();
    search.stage_generations = 3;
    let new = settings(changed_train(), search.clone());
    assert!(!s.set_settings(new.clone()).unwrap(), "it waits");
    assert_eq!(s.pending_settings(), Some(&new));
    assert_eq!(s.settings(), new);
    assert_eq!(s.train_config(), &config(Learner::Evolution));
    assert_eq!(s.round_target(), end, "the round in progress keeps its length");
    // Every body of this round trains the same generations with the old
    // settings, before and after the request alike.
    let mut gens = vec![(first, g.generation, g.episodes)];
    gens.extend(train_round(&mut s));
    let old_episodes = 9 * 2;
    assert!(gens.iter().all(|x| x.2 == old_episodes), "{gens:?}");
    for id in s.living() {
        assert_eq!(s.trainer(id).unwrap().generation(), end);
        assert_eq!(s.trainer(id).unwrap().config(), &config(Learner::Evolution));
    }
    let rep = s.finish_round();
    assert!(rep.settings_changed);
    assert_eq!(rep.settings_refused, None);
    assert_eq!(s.pending_settings(), None);
    assert_eq!(s.summary().config, search);
    assert_eq!(s.train_config(), &new.train);
    // The next round has the new length, and every living body, the new
    // ones included, trains with the new settings.
    assert_eq!(s.round_target(), end + 3);
    for id in s.living() {
        assert_eq!(s.trainer(id).unwrap().config(), &new.train, "body {id}");
    }
    let gens = train_round(&mut s);
    assert!(gens.iter().all(|x| x.2 == 13 * 3), "{gens:?}");
    for id in s.living() {
        let n = gens.iter().filter(|x| x.0 == id).count();
        assert_eq!(n, 3, "body {id}");
    }
}

#[test]
fn a_change_between_rounds_holds_at_once() {
    let (mut s, _) = run_search(1, 4, Learner::Evolution);
    let start = s.round_target() - search_config().stage_generations;
    let mut search = search_config();
    search.stage_generations = 1;
    let new = settings(changed_train(), search.clone());
    assert!(s.set_settings(new.clone()).unwrap(), "it holds at once");
    assert_eq!(s.pending_settings(), None);
    assert_eq!(s.round_target(), start + 1, "the round in progress has the new length");
    assert_eq!(s.summary().round_end, start + 1);
    assert_eq!(s.summary().config, search);
    for id in s.living() {
        assert_eq!(s.trainer(id).unwrap().config(), &new.train);
    }
    let gens = train_round(&mut s);
    assert!(gens.iter().all(|x| x.2 == 13 * 3 && x.1 == start + 1));
    let rep = s.finish_round();
    assert!(!rep.settings_changed);
    // A new search takes settings at once too.
    let mut fresh = Search::new("n", robot("rover"), config(Learner::Evolution), search_config(), vec![], test_mutate).unwrap();
    assert!(fresh.set_settings(settings(changed_train(), search_config())).unwrap());
    // A fixed setting is refused, with nothing changed.
    let before = fresh.checkpoint();
    let mut bad = changed_train();
    bad.seed += 1;
    assert!(matches!(fresh.set_settings(settings(bad, search_config())), Err(TrainError::InvalidConfig(_))));
    let mut bad_search = search_config();
    bad_search.variants = 0;
    assert!(fresh.set_settings(settings(changed_train(), bad_search)).is_err());
    assert_eq!(fresh.checkpoint(), before);
}

#[test]
fn a_change_back_to_the_settings_in_force_clears_what_waits() {
    let (mut s, _) = run_search(1, 4, Learner::Evolution);
    let (id, _) = s.next_training().unwrap();
    s.trainer_mut(id).unwrap().step(&AtomicBool::new(false)).unwrap();
    assert!(!s.set_settings(settings(changed_train(), search_config())).unwrap());
    assert!(s.pending_settings().is_some());
    assert!(!s.set_settings(settings(config(Learner::Evolution), search_config())).unwrap());
    assert_eq!(s.pending_settings(), None);
    train_round(&mut s);
    assert!(!s.finish_round().settings_changed);
}

#[test]
fn fewer_variants_retire_nobody_by_themselves_and_more_are_filled() {
    let (mut s, _) = run_search(2, 4, Learner::Evolution);
    let living = s.living();
    assert_eq!(living.len(), 4);
    let mut fewer = search_config();
    fewer.variants = 2;
    s.set_settings(settings(config(Learner::Evolution), fewer)).unwrap();
    assert_eq!(s.living(), living, "nobody is retired by the change itself");
    train_round(&mut s);
    let rep = s.finish_round();
    // The retire step keeps the best ceil(2 / 2) and the protected bodies;
    // the breed step fills nothing beyond 2.
    let keep = 1;
    for (id, _) in rep.ranked.iter().skip(keep) {
        let protected = *id == 0 || s.summary().variants[*id as usize].scores.len() as u32 <= search_config().grace;
        assert_eq!(rep.retired.contains(id), !protected, "body {id}");
    }
    let survivors = s.living().len() - rep.born.len();
    assert!(!rep.retired.is_empty());
    assert_eq!(rep.born.len(), 2usize.saturating_sub(survivors));

    let mut more = search_config();
    more.variants = 6;
    s.set_settings(settings(config(Learner::Evolution), more)).unwrap();
    train_round(&mut s);
    let rep = s.finish_round();
    assert!(!rep.born.is_empty());
    assert_eq!(s.living().len(), 6);
}

#[test]
fn a_held_search_takes_new_settings_at_the_end_of_its_round() {
    let (mut s, _) = run_search(1, 4, Learner::Evolution);
    s.set_evolving(false);
    let (id, _) = s.next_training().unwrap();
    s.trainer_mut(id).unwrap().step(&AtomicBool::new(false)).unwrap();
    let mut search = search_config();
    search.stage_generations = 3;
    let new = settings(changed_train(), search);
    assert!(!s.set_settings(new.clone()).unwrap());
    let living = s.living();
    let end = s.round_target();
    train_round(&mut s);
    let rep = s.finish_round();
    assert!(rep.settings_changed && rep.retired.is_empty() && rep.born.is_empty());
    assert_eq!(s.living(), living);
    assert_eq!(s.round_target(), end + 3);
    for id in s.living() {
        assert_eq!(s.trainer(id).unwrap().config(), &new.train);
    }
}

#[test]
fn a_waiting_change_saves_and_resumes_exactly_mid_round_too() {
    let mut search = search_config();
    search.stage_generations = 3;
    let new = settings(changed_train(), search);
    let c = AtomicBool::new(false);
    let request = |s: &mut Search| {
        let (id, _) = s.next_training().unwrap();
        s.trainer_mut(id).unwrap().step(&c).unwrap();
        assert!(!s.set_settings(new.clone()).unwrap());
    };
    let reload = |s: &Search| {
        let json = serde_json::to_string(&s.checkpoint()).unwrap();
        Search::restore(serde_json::from_str(&json).unwrap(), vec![], test_mutate).unwrap()
    };
    // Uninterrupted: a round, the request one generation into the next,
    // then two rounds.
    let (mut whole, _) = run_search(1, 4, Learner::Evolution);
    request(&mut whole);
    for _ in 0..2 {
        whole.round(&c, &mut |_, _, _| {}).unwrap();
    }
    // Saved right after the request, and again in the middle of the round
    // that follows.
    let (mut s, _) = run_search(1, 4, Learner::Evolution);
    request(&mut s);
    let mut s = reload(&s);
    assert_eq!(s.pending_settings(), Some(&new));
    s.round(&c, &mut |_, _, _| {}).unwrap();
    let (id, _) = s.next_training().unwrap();
    s.trainer_mut(id).unwrap().step(&c).unwrap();
    let mut r = reload(&s);
    r.round(&c, &mut |_, _, _| {}).unwrap();
    assert_eq!(r.summary(), whole.summary());
    assert_eq!(brains(&r), brains(&whole));
    assert_eq!(r.train_config(), &new.train);
}

#[test]
fn a_search_saved_before_round_end_restores_where_its_round_ends() {
    let (s, _) = run_search(2, 4, Learner::Evolution);
    let mut v = serde_json::to_value(s.checkpoint()).unwrap();
    v["summary"].as_object_mut().unwrap().remove("round_end");
    let old: SearchCheckpoint = serde_json::from_value(v).unwrap();
    assert_eq!(old.summary().round_end, 0);
    assert_eq!(tobor_train::search::round_end_of(old.summary()), 3 * search_config().stage_generations);
    let r = Search::restore(old, vec![], test_mutate).unwrap();
    assert_eq!(r.round_target(), 3 * search_config().stage_generations);
    assert_eq!(r.summary(), s.summary());
}

#[test]
fn a_revived_body_takes_the_searchs_settings() {
    let (mut s, saved) = run_saving(3);
    let x = a_retired_body(&s);
    assert_eq!(saved[&x].config(), &config(Learner::Evolution), "a retired body keeps its settings");
    assert!(s.set_settings(settings(changed_train(), search_config())).unwrap());
    assert!(s.trainer(x).is_none());
    s.revert(x, Some(saved[&x].clone())).unwrap();
    let t = s.trainer(x).unwrap();
    assert_eq!(t.config(), &changed_train());
    assert_eq!(t.champion(), saved[&x].brain());
    assert_eq!(t.generation(), saved[&x].generation());
}

#[test]
fn the_round_in_progress_is_compared_with_its_old_tries() {
    let c = AtomicBool::new(false);
    let (mut a, _) = run_search(1, 4, Learner::Evolution);
    let (mut b, _) = run_search(1, 4, Learner::Evolution);
    let (id, _) = b.next_training().unwrap();
    b.trainer_mut(id).unwrap().step(&c).unwrap();
    let mut more = search_config();
    more.tries = 5;
    assert!(!b.set_settings(settings(config(Learner::Evolution), more.clone())).unwrap());
    a.round(&c, &mut |_, _, _| {}).unwrap();
    b.round(&c, &mut |_, _, _| {}).unwrap();
    // Scores and the retire and breed steps of that round as without the
    // change (the tree differs only in its settings).
    let mut sa = a.summary().clone();
    sa.config = more.clone();
    assert_eq!(b.summary(), &sa);
    // The next comparison uses the new tries.
    a.round(&c, &mut |_, _, _| {}).unwrap();
    b.round(&c, &mut |_, _, _| {}).unwrap();
    let round = b.summary().round;
    let mut seen = 0;
    for id in b.living() {
        let t = b.trainer(id).unwrap();
        let Some(last) = b.summary().variants[id as usize].scores.last() else { continue };
        if last.round == round {
            assert_eq!(last.score, t.validation_score(5), "body {id}");
            seen += 1;
        }
    }
    assert!(seen > 0);
}

#[test]
fn a_cancelled_comparison_changes_nothing_and_is_made_again_the_same() {
    let train = |s: &mut Search| {
        let c = AtomicBool::new(false);
        while let Some((id, target)) = s.next_training() {
            let t = s.trainer_mut(id).unwrap();
            while t.generation() < target {
                t.step(&c).unwrap();
            }
        }
    };
    let new = || Search::new("s", robot("rover"), config(Learner::Evolution), search_config(), vec![], test_mutate).unwrap();
    let (mut a, mut b) = (new(), new());
    let (raised, low) = (AtomicBool::new(true), AtomicBool::new(false));
    // The second round's end retires and breeds.
    for _ in 0..2 {
        train(&mut a);
        train(&mut b);
        let before = a.checkpoint();
        assert!(a.finish_round_until(&raised).is_none());
        assert_eq!(a.checkpoint(), before);
        let ra = a.finish_round_until(&low).unwrap();
        let rb = b.finish_round();
        assert_eq!(ra, rb);
        assert_eq!(a.summary(), b.summary());
        assert_eq!(brains(&a), brains(&b));
    }
}
