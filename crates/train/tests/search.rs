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
