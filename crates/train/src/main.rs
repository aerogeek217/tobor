//! Headless training CLI. Run with `--help` for usage.

use mimalloc::MiMalloc;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::time::Instant;
use tobor_model::{
    BodyStats, BodyTuning, CourseSpec, EndReason, EvalStats, GenStats, Learner, ReinforcementConfig, RobotSpec,
    TrainConfig,
};
use tobor_train::{Checkpoint, Trainer};

#[global_allocator]
static GLOBAL: MiMalloc = MiMalloc;

const USAGE: &str = "\
tobor-train: headless training

USAGE:
  tobor-train --robot ROBOT.json [options]
  tobor-train --resume DIR [options]
  tobor-train gait --checkpoint FILE [options]     (see gait --help)
  tobor-train body --checkpoint FILE [--out FILE]  (see body --help)
  tobor-train score --checkpoint DIR [--tries N]   (see score --help)
  tobor-train search --robot ROBOT.json --rounds N (see search --help)

OPTIONS:
  --robot PATH          robot spec (RobotSpec JSON)
  --config PATH         TrainConfig JSON; may be partial (missing fields keep defaults)
  --set KEY=JSON        override one config field, e.g. --set fitness.fall_penalty=0.5
                        or --set terrain.auto_curriculum=false (repeatable)
  --population N        shorthand for --set population=N
  --seed N              shorthand for --set seed=N
  --sigma X             shorthand for --set sigma=X
  --tune-body           also tune the body's proportions, starting from the default
                        BodyTuning (GET /api/body-defaults); change its fields with
                        --set body.FIELD=JSON, e.g. --set body.range=0.5,
                        --set body.budget.size=1.5 or --set body.locked_parts=[1,2]
                        (any --set body.FIELD alone also switches tuning on)
  --learner NAME        how the brain learns: evolution (the default) or reinforcement
                        (step by step, from feedback at every tick), starting from the
                        default ReinforcementConfig (GET /api/reinforcement-defaults);
                        change its fields with --set learner.settings.FIELD=JSON, e.g.
                        --set learner.settings.attempts=64 (any --set learner.settings.FIELD
                        alone also switches to reinforcement)
  --lr X                shorthand for --set learning_rate=X
  --courses-dir DIR     load every *.json course in DIR as the library
  --no-library          shorthand for --set use_library_courses=false
  --practice ID[,ID...] practise on exactly these library courses (by id), whatever their
                        role; every other library course is held out and scored by each
                        evaluation (shorthand for --set practice_courses=[\"ID\",...]).
                        With --set courses_per_gen=0 the run trains on them alone (no
                        generated terrain; the curriculum stays at its start difficulty)
  --generations N       stop after N generations in total
  --minutes M           stop after M minutes of wall-clock in this invocation
  --threads N           rayon worker threads (default: all)
  --out DIR             output directory (default target/train-runs/<run-id>)
  --run-id NAME         run id (default <robot-id>-s<seed>)
  --resume DIR          continue the run in DIR from its latest checkpoint
  --quiet-evals         print evaluations without per-course detail
  --warm-start FILE     start from this checkpoint's champion instead of an untrained brain
                        (same robot and brain shape; for experiments)
  --inherit-from FILE   start from this checkpoint's run the way a body-search child does:
                        --robot may differ (inputs matched by id, new ones at zero weight);
                        config, curriculum and round count carry over, --set applies to
                        the parent's config first (for experiments)
  --exp-reward KEY=JSON experimental reward terms of the reinforcement learner (repeatable;
                        not part of the contract): speed_cap=0.2, flat_finish=true,
                        contact_slip=0.1, flight_penalty=0.05, excess_cost=1,
                        contact_slip_max=1e9 (kept in its checkpoints)
  --until-practised K   stop once the champion has finished every course it practises on
                        at K evaluations in a row

OUTPUT (in --out):
  config.json, robot.json, library.json   the run's inputs
  history.jsonl                           one {\"type\":\"gen\"|\"eval\", ...} per line
  checkpoint.json                         latest checkpoint
  checkpoints/gen-NNNNNN.json             every config.checkpoint_every generations
";

struct Args {
    robot: Option<PathBuf>,
    config: Option<PathBuf>,
    sets: Vec<(String, String)>,
    courses_dir: Option<PathBuf>,
    generations: Option<u32>,
    minutes: Option<f64>,
    threads: Option<usize>,
    out: Option<PathBuf>,
    run_id: Option<String>,
    resume: Option<PathBuf>,
    quiet_evals: bool,
    until_practised: Option<u32>,
    warm_start: Option<PathBuf>,
    inherit_from: Option<PathBuf>,
    exp_reward: Vec<(String, String)>,
}

fn die(msg: impl AsRef<str>) -> ! {
    eprintln!("error: {}", msg.as_ref());
    std::process::exit(2)
}

fn parse_args() -> Args {
    let mut a = Args {
        robot: None,
        config: None,
        sets: Vec::new(),
        courses_dir: None,
        generations: None,
        minutes: None,
        threads: None,
        out: None,
        run_id: None,
        resume: None,
        quiet_evals: false,
        until_practised: None,
        warm_start: None,
        inherit_from: None,
        exp_reward: Vec::new(),
    };
    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        let mut val = || it.next().unwrap_or_else(|| die(format!("{flag} needs a value")));
        let num = |s: String| -> f64 { s.parse().unwrap_or_else(|_| die(format!("bad number {s}"))) };
        match flag.as_str() {
            "-h" | "--help" => {
                print!("{USAGE}");
                std::process::exit(0);
            }
            "--robot" => a.robot = Some(val().into()),
            "--config" => a.config = Some(val().into()),
            "--set" => {
                let s = val();
                let (k, v) = s.split_once('=').unwrap_or_else(|| die("--set needs KEY=JSON"));
                a.sets.push((k.to_string(), v.to_string()));
            }
            "--population" => a.sets.push(("population".into(), val())),
            "--seed" => a.sets.push(("seed".into(), val())),
            "--sigma" => a.sets.push(("sigma".into(), val())),
            // First, so that later --set body.FIELD overrides apply to it.
            "--tune-body" => a.sets.insert(
                0,
                ("body".into(), serde_json::to_string(&BodyTuning::default()).expect("serialisable")),
            ),
            // First, so that later --set learner.settings.FIELD overrides
            // apply to it.
            "--learner" => {
                let learner = match val().as_str() {
                    "evolution" => Learner::Evolution,
                    "reinforcement" => Learner::Reinforcement {
                        settings: ReinforcementConfig::default(),
                    },
                    other => die(format!("unknown learner {other} (evolution or reinforcement)")),
                };
                a.sets
                    .insert(0, ("learner".into(), serde_json::to_string(&learner).expect("serialisable")));
            }
            "--lr" => a.sets.push(("learning_rate".into(), val())),
            "--no-library" => a.sets.push(("use_library_courses".into(), "false".into())),
            "--practice" => {
                let ids: Vec<String> = val()
                    .split(',')
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .collect();
                if ids.is_empty() {
                    die("--practice needs at least one course id");
                }
                a.sets.push(("practice_courses".into(), serde_json::to_string(&ids).expect("serialisable")));
            }
            "--courses-dir" => a.courses_dir = Some(val().into()),
            "--generations" => a.generations = Some(num(val()) as u32),
            "--minutes" => a.minutes = Some(num(val())),
            "--threads" => a.threads = Some(num(val()) as usize),
            "--out" => a.out = Some(val().into()),
            "--run-id" => a.run_id = Some(val()),
            "--resume" => a.resume = Some(val().into()),
            "--quiet-evals" => a.quiet_evals = true,
            "--until-practised" => a.until_practised = Some(num(val()) as u32),
            "--warm-start" => a.warm_start = Some(val().into()),
            "--inherit-from" => a.inherit_from = Some(val().into()),
            "--exp-reward" => {
                let s = val();
                let (k, v) = s.split_once('=').unwrap_or_else(|| die("--exp-reward needs KEY=JSON"));
                a.exp_reward.push((k.to_string(), v.to_string()));
            }
            other => die(format!("unknown option {other} (see --help)")),
        }
    }
    a
}

fn read_json<T: serde::de::DeserializeOwned>(path: &Path) -> T {
    let text = fs::read_to_string(path)
        .unwrap_or_else(|e| die(format!("cannot read {}: {e}", path.display())));
    serde_json::from_str(&text).unwrap_or_else(|e| die(format!("cannot parse {}: {e}", path.display())))
}

fn write_json<T: serde::Serialize>(path: &Path, v: &T) {
    let text = serde_json::to_string_pretty(v).expect("serialisable");
    let tmp = path.with_extension("tmp");
    fs::write(&tmp, text)
        .and_then(|_| fs::rename(&tmp, path))
        .unwrap_or_else(|e| die(format!("cannot write {}: {e}", path.display())));
}

/// Recursively overlays `over` onto `base` (objects merge, anything else
/// replaces).
fn merge(base: &mut serde_json::Value, over: serde_json::Value) {
    match (base, over) {
        (serde_json::Value::Object(b), serde_json::Value::Object(o)) => {
            for (k, v) in o {
                match b.get_mut(&k) {
                    Some(slot) => merge(slot, v),
                    None => {
                        b.insert(k, v);
                    }
                }
            }
        }
        (b, o) => *b = o,
    }
}

fn build_config(base: TrainConfig, file: Option<&Path>, sets: &[(String, String)]) -> TrainConfig {
    let mut v = serde_json::to_value(base).expect("serialisable");
    // A partial `body` (in the file, or `--set body.FIELD`) starts from the
    // default tuning rather than from `null`.
    let default_body = || serde_json::to_value(BodyTuning::default()).expect("serialisable");
    let start_body = |v: &mut serde_json::Value| {
        if v.get("body").is_some_and(serde_json::Value::is_null) {
            v["body"] = default_body();
        }
    };
    // `learner` is a tagged enum: partial reinforcement settings (in the
    // file, or `--set learner.settings.FIELD`) start from the default
    // reinforcement settings unless the run already uses that learner.
    let start_reinforcement = |v: &mut serde_json::Value| {
        if v.get("learner").and_then(|l| l.get("type")).and_then(|t| t.as_str()) != Some("reinforcement") {
            v["learner"] = serde_json::to_value(Learner::Reinforcement {
                settings: ReinforcementConfig::default(),
            })
            .expect("serialisable");
        }
    };
    if let Some(p) = file {
        let over: serde_json::Value = read_json(p);
        if over.get("body").is_some_and(serde_json::Value::is_object) {
            start_body(&mut v);
        }
        match over.get("learner").and_then(|l| l.get("type")).and_then(|t| t.as_str()) {
            Some("reinforcement") => start_reinforcement(&mut v),
            Some(_) => v["learner"] = serde_json::Value::Null,
            None => {}
        }
        merge(&mut v, over);
    }
    for (key, raw) in sets {
        if key.starts_with("body.") {
            start_body(&mut v);
        }
        if key.starts_with("learner.settings.") {
            start_reinforcement(&mut v);
        }
        if key == "learner" {
            v["learner"] = serde_json::Value::Null;
        }
        let val: serde_json::Value = serde_json::from_str(raw)
            .unwrap_or_else(|_| serde_json::Value::String(raw.clone()));
        let mut over = val;
        for part in key.rsplit('.') {
            let mut m = serde_json::Map::new();
            m.insert(part.to_string(), over);
            over = serde_json::Value::Object(m);
        }
        merge(&mut v, over);
    }
    serde_json::from_value(v).unwrap_or_else(|e| die(format!("invalid config: {e}")))
}

fn load_courses(dir: &Path) -> Vec<CourseSpec> {
    let mut paths: Vec<PathBuf> = fs::read_dir(dir)
        .unwrap_or_else(|e| die(format!("cannot read {}: {e}", dir.display())))
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "json"))
        .collect();
    paths.sort();
    let mut out = Vec::new();
    for p in paths {
        match fs::read_to_string(&p).map(|t| serde_json::from_str::<CourseSpec>(&t)) {
            Ok(Ok(c)) => out.push(c),
            Ok(Err(e)) => eprintln!("warning: skipping {}: {e}", p.display()),
            Err(e) => eprintln!("warning: skipping {}: {e}", p.display()),
        }
    }
    out
}

/// `[a, b]` (or `none`) from course ids.
fn id_list(courses: &[&CourseSpec]) -> String {
    if courses.is_empty() {
        "none".into()
    } else {
        format!("[{}]", courses.iter().map(|c| c.id.as_str()).collect::<Vec<_>>().join(", "))
    }
}

fn end_code(e: EndReason) -> &'static str {
    match e {
        EndReason::Reached => "reached",
        EndReason::Fell => "fell",
        EndReason::Stalled => "stalled",
        EndReason::TimeUp => "time_up",
        EndReason::OutOfBounds => "oob",
    }
}

fn gen_line(s: &GenStats, sigma: f32) -> String {
    format!(
        "gen {:>5} | fit best {:>7.3} mean {:>7.3} med {:>7.3} champ {:>7.3} | champ done {:>5.1}% pop {:>5.1}% | diff {:.2} | sigma {:.4} | {:>4.0}k steps/s {:>5.0}x real | t {:>7.1}s",
        s.generation,
        s.fitness_best,
        s.fitness_mean,
        s.fitness_median,
        s.champion_fitness,
        100.0 * s.champion_completion,
        100.0 * s.population_completion,
        s.difficulty,
        sigma,
        s.steps_per_sec / 1000.0,
        if s.steps_per_sec > 0.0 { s.sim_secs as f64 * s.steps_per_sec as f64 / s.sim_steps.max(1.0) } else { 0.0 },
        s.elapsed_secs,
    )
}

/// The reinforcement learner's diagnostics after a round's line ("sigma"
/// there is the mean spread of the nudges): ticks in the batch, how well
/// the value network explained the targets (ev), mean |advantage|, the
/// feedback per attempt by term (attempt-score units), and the update's
/// approximate KL, clipped fraction, policy entropy and value loss.
fn reinforcement_line(d: &tobor_train::reinforce::RoundDiagnostics) -> String {
    let t = &d.terms;
    format!(
        " | rl {:>4.0}k ticks ev {:>5.2} |A| {:.2} | fb prog {:.3} gait -{:.3} eff -{:.4} fin {:.3} fall -{:.3} | kl {:.4} clip {:.2} ent {:>5.1} vloss {:.3} lr {:.1e} | run {:.2}s upd {:.2}s",
        d.ticks as f64 / 1000.0,
        d.explained_variance,
        d.mean_abs_advantage,
        t.progress,
        t.gait_loss,
        t.effort,
        t.finish,
        t.fall,
        d.update.approx_kl,
        d.update.clip_frac,
        d.update.entropy,
        d.update.value_loss,
        d.learning_rate,
        d.rollout_secs,
        d.update_secs,
    )
}

/// The `EVAL` line(s) of an evaluation. With one try per course the text is
/// exactly what it was before tries existed. With more tries
/// (`TrainConfig::eval_tries`) it reads
/// `EVAL  G | tries T | trained S/N = P% always A ever E | all S/N = P% always A ever E progress X | ...`
/// where `S` is the courses' share of tries finished (summed, one decimal),
/// `P` the same in percent, and `A` / `E` the courses finished at every try
/// and at one try or more; `test`, `practice` and each bin the same way; and
/// `plain ends` the end reasons of the plain try on each validation course.
/// The standard test (`EvalStats::benchmark`) for an `EVAL` line, when it is
/// not the validation set itself: share of tries finished, courses finished
/// every time and at least once.
fn benchmark_part(e: &EvalStats) -> String {
    match &e.benchmark {
        Some(b) if *b != e.validation => format!(
            " | standard test {:.1}/{} = {:>5.1}% always {} ever {} progress {:.3}",
            b.completion * b.n as f32,
            b.n,
            100.0 * b.completion,
            (b.always * b.n as f32).round() as u32,
            (b.ever * b.n as f32).round() as u32,
            b.progress
        ),
        _ => String::new(),
    }
}

fn eval_lines(e: &EvalStats, t: &Trainer, quiet: bool) -> String {
    let tries = e.validation.tries.max(1);
    if tries <= 1 {
        return eval_lines_one(e, t, quiet);
    }
    let share = |v: &tobor_model::SetScore| format!("{:.1}/{}", v.completion * v.n as f32, v.n);
    let split = |v: &tobor_model::SetScore| {
        format!(
            "always {} ever {}",
            (v.always * v.n as f32).round() as u32,
            (v.ever * v.n as f32).round() as u32
        )
    };
    let v = e.validation;
    let vt = e.validation_trained;
    let mut s = format!(
        "EVAL {:>4} | tries {} | trained {:>6} = {:>5.1}% {} | all {:>6} = {:>5.1}% {} progress {:.3}",
        e.generation,
        tries,
        share(&vt),
        100.0 * vt.completion,
        split(&vt),
        share(&v),
        100.0 * v.completion,
        split(&v),
        v.progress,
    );
    s += &benchmark_part(e);
    if let Some(ts) = e.test {
        s += &format!(
            " | test {} = {:>5.1}% {} progress {:.3}",
            share(&ts),
            100.0 * ts.completion,
            split(&ts),
            ts.progress
        );
    } else {
        s += " | test none";
    }
    if !e.practice_courses.is_empty() {
        let n = e.practice_courses.len();
        let (mut sh, mut always, mut ever) = (0.0f64, 0u32, 0u32);
        for c in &e.practice_courses {
            let (f, k) = c.tally();
            sh += f as f64 / k.max(1) as f64;
            always += (f == k && f > 0) as u32;
            ever += (f > 0) as u32;
        }
        let progress = e.practice_courses.iter().map(|c| c.result.progress as f64).sum::<f64>() / n as f64;
        s += &format!(" | practice {sh:.1}/{n} always {always} ever {ever} plain progress {progress:.3}");
    }
    s += " | bins";
    for b in &e.validation_bins {
        s += &format!(" {}", share(b));
    }
    let detail = t.validation_detail();
    let mut ends = std::collections::BTreeMap::new();
    for (_, r) in &detail {
        *ends.entry(end_code(r.end)).or_insert(0u32) += 1;
    }
    s += " | plain ends";
    for (k, n) in ends {
        s += &format!(" {k}:{n}");
    }
    if let Some(b) = &e.body {
        s += &format!(" | body {}", body_stats_line(b));
    }
    if !quiet {
        for (kind, list) in [("practice", &e.practice_courses), ("test", &e.test_courses)] {
            for c in list {
                let (f, k) = c.tally();
                s += &format!(
                    "\n     {kind} {:<24} finished {f}/{k} | plain {:<8} progress {:.3} {:>5.1}s",
                    c.course_id.as_deref().unwrap_or("?"),
                    end_code(c.result.end),
                    c.result.progress,
                    c.result.secs
                );
            }
        }
    }
    s
}

/// The `EVAL` line(s) with one try per course: the format from before tries
/// existed, unchanged.
fn eval_lines_one(e: &EvalStats, t: &Trainer, quiet: bool) -> String {
    let frac = |v: &tobor_model::SetScore| format!("{}/{}", (v.completion * v.n as f32).round() as u32, v.n);
    let v = e.validation;
    let vt = e.validation_trained;
    let mut s = format!(
        "EVAL {:>4} | trained {:>5} = {:>5.1}% | all {:>5} = {:>5.1}% progress {:.3}",
        e.generation,
        frac(&vt),
        100.0 * vt.completion,
        frac(&v),
        100.0 * v.completion,
        v.progress,
    );
    s += &benchmark_part(e);
    if let Some(ts) = e.test {
        s += &format!(" | test {} = {:>5.1}% progress {:.3}", frac(&ts), 100.0 * ts.completion, ts.progress);
    } else {
        s += " | test none";
    }
    if !e.practice_courses.is_empty() {
        let n = e.practice_courses.len();
        let done = e.practice_courses.iter().filter(|c| c.result.reached).count();
        let progress = e.practice_courses.iter().map(|c| c.result.progress as f64).sum::<f64>() / n as f64;
        s += &format!(" | practice {done}/{n} progress {progress:.3}");
    }
    s += " | bins";
    for b in &e.validation_bins {
        s += &format!(" {}", frac(b));
    }
    // End reasons, from a no-randomization re-run (deterministic, so
    // identical to the evaluation above).
    let detail = t.validation_detail();
    let mut ends = std::collections::BTreeMap::new();
    for (_, r) in &detail {
        *ends.entry(end_code(r.end)).or_insert(0u32) += 1;
    }
    s += " | ends";
    for (k, n) in ends {
        s += &format!(" {k}:{n}");
    }
    if let Some(b) = &e.body {
        s += &format!(" | body {}", body_stats_line(b));
    }
    if !quiet {
        for c in &e.practice_courses {
            s += &format!(
                "
     practice {:<24} {:<8} progress {:.3} {:>5.1}s",
                c.course_id.as_deref().unwrap_or("?"),
                end_code(c.result.end),
                c.result.progress,
                c.result.secs
            );
        }
        for c in &e.test_courses {
            s += &format!(
                "
     test {:<28} {:<8} progress {:.3} {:>5.1}s",
                c.course_id.as_deref().unwrap_or("?"),
                end_code(c.result.end),
                c.result.progress,
                c.result.secs
            );
        }
    }
    s
}

fn body_stats_line(b: &BodyStats) -> String {
    format!(
        "mass {:.2} kg, {:.3} x {:.3} m, power {:.0}, change {:.3}",
        b.mass, b.width, b.height, b.power, b.change
    )
}

/// Body stats against the design and the `n` values that moved furthest.
fn body_report(cp: &Checkpoint, body: &RobotSpec, n: usize) -> String {
    let Some(tuning) = &cp.config().body else {
        return String::new();
    };
    let morph = tobor_morph::Morph::new(cp.robot(), tuning);
    let d = morph.design_stats();
    let s = morph.stats(body);
    let mut out = format!(
        "body | {} values | design {} | tuned {} | mass x{:.3} width x{:.3} height x{:.3} power x{:.3}\n",
        morph.n_values(),
        body_stats_line(&d),
        body_stats_line(&s),
        s.mass / d.mass,
        s.width / d.width,
        s.height / d.height,
        if d.power > 0.0 { s.power / d.power } else { 1.0 },
    );
    let mut ch = morph.changes(body);
    ch.sort_by(|a, b| b.change.total_cmp(&a.change).then(a.index.cmp(&b.index)));
    out += &format!("largest changes against the design (change = |ln ratio| / ln(1 + {})):\n", tuning.range);
    for c in ch.iter().take(n) {
        let ratio = if c.design != 0.0 { format!("x{:.3}", c.tuned / c.design) } else { "-".into() };
        out += &format!(
            "  {:<28} {:>9.4} -> {:>9.4}  {:>7}  change {:.3}\n",
            c.label, c.design, c.tuned, ratio, c.change
        );
    }
    out
}

fn append_history(path: &Path, kind: &str, v: &impl serde::Serialize) {
    let mut obj = serde_json::to_value(v).expect("serialisable");
    if let serde_json::Value::Object(m) = &mut obj {
        m.insert("type".into(), serde_json::Value::String(kind.into()));
    }
    let mut f = fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .unwrap_or_else(|e| die(format!("cannot open {}: {e}", path.display())));
    writeln!(f, "{}", serde_json::to_string(&obj).expect("serialisable"))
        .unwrap_or_else(|e| die(format!("cannot write {}: {e}", path.display())));
}

/// On resume: drop history entries newer than the checkpoint.
fn truncate_history(path: &Path, generation: u32) {
    let Ok(text) = fs::read_to_string(path) else {
        return;
    };
    let kept: Vec<&str> = text
        .lines()
        .filter(|l| {
            serde_json::from_str::<serde_json::Value>(l)
                .ok()
                .and_then(|v| v.get("generation").and_then(|g| g.as_u64()))
                .is_some_and(|g| g <= generation as u64)
        })
        .collect();
    let mut out = kept.join("\n");
    if !out.is_empty() {
        out.push('\n');
    }
    fs::write(path, out).unwrap_or_else(|e| die(format!("cannot write {}: {e}", path.display())));
}

fn save_checkpoint(out: &Path, t: &Trainer) {
    let cp = t.checkpoint();
    let dir = out.join("checkpoints");
    fs::create_dir_all(&dir).unwrap_or_else(|e| die(format!("cannot create {}: {e}", dir.display())));
    write_json(&dir.join(format!("gen-{:06}.json", t.generation())), &cp);
    write_json(&out.join("checkpoint.json"), &cp);
}

const GAIT_USAGE: &str = "\
tobor-train gait: replay a checkpoint's champion and measure its gait

USAGE:
  tobor-train gait --checkpoint FILE [options]

OPTIONS:
  --checkpoint PATH     checkpoint JSON (a run's checkpoint.json or checkpoints/gen-*.json);
                        a run directory also works (uses its checkpoint.json)
  --courses-dir DIR     also measure every *.json course in DIR (default: the run's library.json)
  --html PATH           write a filmstrip (default: <checkpoint dir>/gait-gen<N>.html)
  --film LIST           comma-separated courses for the filmstrip: library ids, or vN for
                        validation course N (default: first library course, v8,v16,v24)
  --every N             frames between poses on the filmstrip track (default 12)
  --detail              also list every validation course: its obstacles (kind and size in
                        robot scales) and where a failed episode ended

Prints gait metrics for the run's validation set by difficulty quartile, overall, and per
library course, measured on the plain try of each course (no randomisation: what a replay
shows), whatever the run's eval_tries. Columns: done = completion, m/s = mean horizontal speed, v/vr = speed /
speed_ref(scale); tilt/peak/range/rate = core rotation from rest (mean |θ|, max, 5–95 %
range, RMS rate per s); height = core height above ground / rest; bounce = std of vertical
core speed (m/s); flight = ticks with nothing touching; slip = contact ticks whose contact
point slides faster than 1.5 % of speed_ref, slipv = mean contact-point speed (m/s);
strHz = touchdowns per second per foot; duty = least / most time any foot is on the ground
(1 = feet share the load, near 0 = one foot drags or stays planted while another taps); rockHz = core pitch oscillation; jerk = mean
|Δaction| per tick; sat = |action| > 0.95; limit = joint-ticks within 5 % of a limit.
";

fn gait_main(argv: Vec<String>) {
    use tobor_train::gait;
    let mut checkpoint: Option<PathBuf> = None;
    let mut courses_dir: Option<PathBuf> = None;
    let mut html: Option<PathBuf> = None;
    let mut film: Option<String> = None;
    let mut every = 12usize;
    let mut detail = false;
    let mut it = argv.into_iter();
    while let Some(flag) = it.next() {
        let mut val = || it.next().unwrap_or_else(|| die(format!("{flag} needs a value")));
        match flag.as_str() {
            "-h" | "--help" => {
                print!("{GAIT_USAGE}");
                std::process::exit(0);
            }
            "--checkpoint" => checkpoint = Some(val().into()),
            "--courses-dir" => courses_dir = Some(val().into()),
            "--html" => html = Some(val().into()),
            "--film" => film = Some(val()),
            "--every" => every = val().parse().unwrap_or_else(|_| die("bad --every")),
            "--detail" => detail = true,
            other => die(format!("unknown option {other} (see gait --help)")),
        }
    }
    let mut cp_path = checkpoint.unwrap_or_else(|| die("--checkpoint is required (see gait --help)"));
    if cp_path.is_dir() {
        cp_path = cp_path.join("checkpoint.json");
    }
    let cp: Checkpoint = read_json(&cp_path);
    let run_dir = {
        let parent = cp_path.parent().unwrap_or(Path::new("."));
        if parent.file_name().is_some_and(|n| n == "checkpoints") {
            parent.parent().unwrap_or(parent).to_path_buf()
        } else {
            parent.to_path_buf()
        }
    };
    let library: Vec<CourseSpec> = match &courses_dir {
        Some(d) => load_courses(d),
        None => {
            let p = run_dir.join("library.json");
            if p.exists() { read_json(&p) } else { Vec::new() }
        }
    };
    let design = cp.robot().clone();
    let config = cp.config().clone();
    let brain = cp.brain();
    // A pinned run (a body of a search) is measured on its reference scale.
    let scale = cp.scale();
    // A run that tunes its body is measured with the champion's body (and
    // the design's reference scale, as in training).
    let robot = cp.body().unwrap_or_else(|| design.clone());
    let robot_bp = tobor_sim::RobotBlueprint::with_reference_scale(&robot, &brain.spec, scale)
        .unwrap_or_else(|e| die(e.to_string()));

    // Validation set, then library courses.
    let vparams = tobor_train::validation_params_at(scale, &config);
    let mut courses: Vec<(String, Option<f32>, CourseSpec)> = vparams
        .iter()
        .enumerate()
        .map(|(i, p)| (format!("v{i}"), Some(p.difficulty), tobor_terrain::generate(p)))
        .collect();
    for c in &library {
        courses.push((c.id.clone(), None, c.clone()));
    }
    let max_d = config.terrain.max_difficulty.max(1e-6);
    let results: Vec<(gait::GaitAccum, gait::GaitTrace)> = {
        use rayon::prelude::*;
        courses
            .par_iter()
            .map(|(_, _, spec)| {
                let bp = tobor_sim::CourseBlueprint::new(spec).unwrap_or_else(|e| die(e.to_string()));
                let max_secs = tobor_train::episode_time_limit(&config, scale, spec);
                gait::analyze(&robot, &robot_bp, &brain, &bp, max_secs)
            })
            .collect()
    };
    let mut quart = vec![gait::GaitAccum::default(); 4];
    let mut all_val = gait::GaitAccum::default();
    let mut rows: Vec<(String, gait::GaitSummary)> = Vec::new();
    for ((_, d, _), (acc, _)) in courses.iter().zip(&results) {
        if let Some(d) = d {
            let b = ((d / max_d) * 4.0).floor().clamp(0.0, 3.0) as usize;
            quart[b].merge(acc);
            all_val.merge(acc);
        }
    }
    for (i, q) in quart.iter().enumerate() {
        rows.push((format!("validation q{}", i + 1), q.summary(scale)));
    }
    rows.push(("validation all".into(), all_val.summary(scale)));
    for ((name, d, _), (acc, _)) in courses.iter().zip(&results) {
        if d.is_none() {
            rows.push((format!("lib {name}"), acc.summary(scale)));
        }
    }
    println!(
        "gait | run {} | robot {} (scale {:.2} m, speed_ref {:.2} m/s) | generation {} | difficulty {:.2} | plain try only (no randomisation)",
        cp.run_id(),
        robot.id,
        scale,
        tobor_model::speed_ref(scale),
        cp.generation(),
        cp.difficulty()
    );
    print!("{}", gait::table(&rows));
    print!("{}", body_report(&cp, &robot, 5));
    // Where failed validation episodes ended: the first obstacle whose far
    // end is beyond the core's final position (or "open ground").
    let mut blame: std::collections::BTreeMap<String, (u32, u32)> = std::collections::BTreeMap::new();
    let tuning = tobor_terrain::Tuning::default();
    for (p, (_, tr)) in vparams.iter().zip(&results) {
        let lay = tobor_terrain::generate_layout(p, &tuning);
        for o in &lay.obstacles {
            blame.entry(format!("{:?}", o.feature).to_lowercase()).or_default().1 += 1;
        }
        if tr.result.reached {
            continue;
        }
        let x = tr.result.final_x;
        let what = lay
            .obstacles
            .iter()
            .find(|o| o.x_end + 0.3 * scale >= x)
            .map(|o| format!("{:?}", o.feature).to_lowercase())
            .unwrap_or_else(|| "open ground".into());
        blame.entry(what).or_default().0 += 1;
    }
    let mut line = String::from("validation failures at (failed / obstacles of that kind in the set):");
    for (k, (f, n)) in &blame {
        line += &format!(" {k} {f}/{n}");
    }
    println!("{line}");
    if detail {
        // One line per validation course: its obstacles in order (kind and
        // main dimension in robot scales, `^`/`v` for a net rise or drop),
        // with the one the episode ended at marked `*`.
        println!("validation courses (obstacle sizes in robot scales; * = where a failed episode ended):");
        for (i, (p, (_, tr))) in vparams.iter().zip(&results).enumerate() {
            let lay = tobor_terrain::generate_layout(p, &tuning);
            let r = &tr.result;
            let stop = if r.reached {
                None
            } else {
                lay.obstacles.iter().position(|o| o.x_end + 0.3 * scale >= r.final_x)
            };
            let mut s = format!(
                "  v{i:<2} d {:.2} {:<8} prog {:.2} |",
                p.difficulty,
                end_code(r.end),
                r.progress
            );
            for (j, o) in lay.obstacles.iter().enumerate() {
                let dir = if o.rise > 0.01 * scale {
                    "^"
                } else if o.rise < -0.01 * scale {
                    "v"
                } else {
                    ""
                };
                let mark = if stop == Some(j) { "*" } else { "" };
                let kind = format!("{:?}", o.feature).to_lowercase();
                s += &format!(" {mark}{kind}{dir}{:.2}", o.size / scale);
            }
            if !r.reached && stop.is_none() {
                s += " *open";
            }
            println!("{s}");
        }
    }

    // Filmstrip.
    let film_list: Vec<String> = match film {
        Some(f) => f.split(',').map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect(),
        None => {
            let mut v = Vec::new();
            if let Some(c) = library.first() {
                v.push(c.id.clone());
            }
            v.extend(["v8", "v16", "v24"].map(String::from));
            v
        }
    };
    let mut film_rows = Vec::new();
    for name in &film_list {
        let Some(idx) = courses.iter().position(|(n, _, _)| n == name) else {
            eprintln!("warning: no course {name} for the filmstrip");
            continue;
        };
        let (n, d, spec) = &courses[idx];
        let title = match d {
            Some(d) => format!("Validation course {n} (difficulty {d:.2})"),
            None => format!("{} ({n})", spec.name),
        };
        film_rows.push(gait::FilmRow {
            title,
            trace: &results[idx].1,
            summary: results[idx].0.summary(scale),
        });
    }
    if let Some(first) = film_rows.first() {
        println!("gait diagram, {} (3–5 s, one column per 2 ticks):", first.title);
        print!("{}", gait::ascii_diagram(&robot, first.trace, 3.0, 2.0));
    }
    let out = html.unwrap_or_else(|| run_dir.join(format!("gait-gen{}.html", cp.generation())));
    let title = format!("{} · {} · generation {}", robot.name, cp.run_id(), cp.generation());
    let page = gait::filmstrip_html(&title, &robot, &film_rows, every);
    fs::write(&out, page).unwrap_or_else(|e| die(format!("cannot write {}: {e}", out.display())));
    println!("filmstrip: {}", out.display());
}

const SCORE_USAGE: &str = "\
tobor-train score: evaluate a saved run's brain again, writing nothing into the run

USAGE:
  tobor-train score --checkpoint PATH [options]

OPTIONS:
  --checkpoint PATH     a run directory (uses its checkpoint.json) or a checkpoint JSON file
  --tries N             tries per course (default: the run's eval_tries, 1 for runs from before
                        it existed); the first try is always the plain one
  --every               score every saved generation (checkpoints/gen-*.json) in order
  --courses-dir DIR     the saved courses to score as held out / practised (default: the run's
                        library.json)
  --detail              also list each held-out and practised course

Prints one EVAL line per brain, in the same format as training, then a STANDARD line: the
brain on the standard test (32 fixed courses with the standard terrain settings, sized to the
robot, 5 tries each; the same for every run, old ones included), then the seconds it took.
";

fn score_main(argv: Vec<String>) {
    let mut checkpoint: Option<PathBuf> = None;
    let mut tries: Option<u32> = None;
    let mut every = false;
    let mut courses_dir: Option<PathBuf> = None;
    let mut detail = false;
    let mut it = argv.into_iter();
    while let Some(flag) = it.next() {
        let mut val = || it.next().unwrap_or_else(|| die(format!("{flag} needs a value")));
        match flag.as_str() {
            "-h" | "--help" => {
                print!("{SCORE_USAGE}");
                std::process::exit(0);
            }
            "--checkpoint" => checkpoint = Some(val().into()),
            "--tries" => tries = Some(val().parse().unwrap_or_else(|_| die("bad --tries"))),
            "--every" => every = true,
            "--courses-dir" => courses_dir = Some(val().into()),
            "--detail" => detail = true,
            other => die(format!("unknown option {other} (see score --help)")),
        }
    }
    let path = checkpoint.unwrap_or_else(|| die("--checkpoint is required (see score --help)"));
    let (run_dir, files): (PathBuf, Vec<PathBuf>) = if path.is_dir() {
        let files = if every {
            let mut v: Vec<PathBuf> = fs::read_dir(path.join("checkpoints"))
                .unwrap_or_else(|e| die(format!("cannot read {}: {e}", path.join("checkpoints").display())))
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| p.extension().is_some_and(|x| x == "json"))
                .collect();
            v.sort();
            v
        } else {
            vec![path.join("checkpoint.json")]
        };
        (path.clone(), files)
    } else {
        let parent = path.parent().unwrap_or(Path::new(".")).to_path_buf();
        let run_dir = if parent.file_name().is_some_and(|n| n == "checkpoints") {
            parent.parent().unwrap_or(&parent).to_path_buf()
        } else {
            parent
        };
        (run_dir, vec![path.clone()])
    };
    let library: Vec<CourseSpec> = match &courses_dir {
        Some(d) => load_courses(d),
        None => {
            let p = run_dir.join("library.json");
            if p.exists() { read_json(&p) } else { Vec::new() }
        }
    };
    for f in files {
        let cp: Checkpoint = read_json(&f);
        let mut t = Trainer::restore(cp, library.clone()).unwrap_or_else(|e| die(format!("{}: {e}", f.display())));
        if let Some(n) = tries {
            if !(1..=tobor_model::MAX_EVAL_TRIES).contains(&n) {
                die(format!("--tries must be from 1 to {}", tobor_model::MAX_EVAL_TRIES));
            }
            t.set_eval_tries(n);
        }
        let started = Instant::now();
        let e = t.evaluate();
        let secs = started.elapsed().as_secs_f64();
        println!("{}", eval_lines(&e, &t, !detail));
        if let Some(b) = &e.benchmark {
            println!(
                "STANDARD {:>4} | tries {} | all {:.1}/{} = {:>5.1}% always {} ever {} progress {:.3}{}",
                e.generation,
                b.tries,
                b.completion * b.n as f32,
                b.n,
                100.0 * b.completion,
                (b.always * b.n as f32).round() as u32,
                (b.ever * b.n as f32).round() as u32,
                b.progress,
                if *b == e.validation { " (the validation set itself)" } else { "" }
            );
        }
        println!("score | generation {} | {} tries | {:.1}s", e.generation, t.eval_tries(), secs);
    }
}

const BODY_USAGE: &str = "\
tobor-train body: write a checkpoint's champion body as a robot file

USAGE:
  tobor-train body --checkpoint FILE [--out FILE]

OPTIONS:
  --checkpoint PATH     checkpoint JSON of a run that tunes its body (a run directory also
                        works: uses its checkpoint.json)
  --out PATH            where to write the RobotSpec JSON (default: <checkpoint dir>/
                        body-gen<N>.json)
  --top N               how many of the largest changes to list (default 10)

The robot keeps the design's parts, joints and sensors (and their ids); its id gets a
'-gen<N>' suffix and its name ' (tuned, generation N)'. Prints the body's stats against the
design and the values that moved furthest.
";

fn body_main(argv: Vec<String>) {
    let mut checkpoint: Option<PathBuf> = None;
    let mut out: Option<PathBuf> = None;
    let mut top = 10usize;
    let mut it = argv.into_iter();
    while let Some(flag) = it.next() {
        let mut val = || it.next().unwrap_or_else(|| die(format!("{flag} needs a value")));
        match flag.as_str() {
            "-h" | "--help" => {
                print!("{BODY_USAGE}");
                std::process::exit(0);
            }
            "--checkpoint" => checkpoint = Some(val().into()),
            "--out" => out = Some(val().into()),
            "--top" => top = val().parse().unwrap_or_else(|_| die("bad --top")),
            other => die(format!("unknown option {other} (see body --help)")),
        }
    }
    let mut cp_path = checkpoint.unwrap_or_else(|| die("--checkpoint is required (see body --help)"));
    if cp_path.is_dir() {
        cp_path = cp_path.join("checkpoint.json");
    }
    let cp: Checkpoint = read_json(&cp_path);
    let Some(mut body) = cp.body() else {
        die("this run does not tune its body: its champion's body is the design (robot.json)")
    };
    let g = cp.generation();
    let id = format!("{}-gen{g}", body.id);
    body.id = if id.len() <= 64 { id } else { body.id.clone() };
    body.name = format!("{} (tuned, generation {g})", body.name);
    let out = out.unwrap_or_else(|| cp_path.parent().unwrap_or(Path::new(".")).join(format!("body-gen{g}.json")));
    write_json(&out, &body);
    print!("{}", body_report(&cp, &body, top));
    println!("body: {}", out.display());
}

const SEARCH_USAGE: &str = "\
tobor-train search: a body search (evolving bodies, stage 2)

USAGE:
  tobor-train search --robot ROBOT.json --rounds N --out DIR [options]
  tobor-train search --resume DIR --rounds N [--demo-changes | --copies-only]

OPTIONS:
  --robot PATH          the design (body 0)
  --courses-dir DIR     saved courses (the library, as for a run)
  --learner NAME        evolution (default) or reinforcement, as for a run
  --set KEY=JSON        a run setting, as for a run (repeatable)
  --search-set KEY=JSON a search setting (BodySearchConfig), e.g. --search-set changes.wheels=true
                        or --search-set budget.power=1.5 (repeatable)
  --variants N          shorthand for --search-set variants=N
  --stage-generations N shorthand for --search-set stage_generations=N
  --grace N             shorthand for --search-set grace=N
  --tries N             shorthand for --search-set tries=N
  --rounds N            stop when N rounds are done in total
  --out DIR             the search's folder (default target/train-runs/<robot-id>-search-s<seed>)
  --resume DIR          continue the search in DIR from its last completed round
  --threads N           rayon worker threads (default: all); the result does not depend on it
  --demo-changes        make bodies with a small stand-in change function (a sensor, a bone
                        on a servo, a thicker part) instead of tobor_morph's; for trying the
                        loop, not for real searches
  --copies-only         every child is an unchanged copy of its parent's body (brain inherited,
                        trained on): measures selection among brains without any body change;
                        experimental, give it again when resuming

OUTPUT (in the search's folder):
  search.json           everything needed to resume (summary, every body's robot, living trainers)
  summary.json          the BodySearchSummary
  search.html           the family tree, every body drawn, its change and its scores
  design.json, config.json, library.json   the inputs
  bodies/body-NNN/      one ordinary run folder per body (config, robot, library, history,
                        checkpoints): gait, score and replays work on it
";

fn search_main(argv: Vec<String>) {
    use tobor_train::search::{Search, SearchCheckpoint, copy_mutate, demo_mutate};
    use tobor_train::search_page::{change_words, search_html};
    let mut robot_path: Option<PathBuf> = None;
    let mut courses_dir: Option<PathBuf> = None;
    let mut sets: Vec<(String, String)> = Vec::new();
    let mut search_sets: Vec<(String, String)> = Vec::new();
    let mut rounds: Option<u32> = None;
    let mut out: Option<PathBuf> = None;
    let mut resume: Option<PathBuf> = None;
    let mut threads: Option<usize> = None;
    let mut demo = false;
    let mut copies = false;
    let mut it = argv.into_iter();
    while let Some(flag) = it.next() {
        let mut val = || it.next().unwrap_or_else(|| die(format!("{flag} needs a value")));
        let kv = |s: String| -> (String, String) {
            let (k, v) = s.split_once('=').unwrap_or_else(|| die("expected KEY=JSON"));
            (k.to_string(), v.to_string())
        };
        match flag.as_str() {
            "-h" | "--help" => {
                print!("{SEARCH_USAGE}");
                std::process::exit(0);
            }
            "--robot" => robot_path = Some(val().into()),
            "--courses-dir" => courses_dir = Some(val().into()),
            "--learner" => {
                let learner = match val().as_str() {
                    "evolution" => Learner::Evolution,
                    "reinforcement" => Learner::Reinforcement {
                        settings: ReinforcementConfig::default(),
                    },
                    other => die(format!("unknown learner {other} (evolution or reinforcement)")),
                };
                sets.insert(0, ("learner".into(), serde_json::to_string(&learner).expect("serialisable")));
            }
            "--set" => sets.push(kv(val())),
            "--seed" => sets.push(("seed".into(), val())),
            "--search-set" => search_sets.push(kv(val())),
            "--variants" => search_sets.push(("variants".into(), val())),
            "--stage-generations" => search_sets.push(("stage_generations".into(), val())),
            "--grace" => search_sets.push(("grace".into(), val())),
            "--tries" => search_sets.push(("tries".into(), val())),
            "--rounds" => rounds = Some(val().parse().unwrap_or_else(|_| die("bad --rounds"))),
            "--out" => out = Some(val().into()),
            "--resume" => resume = Some(val().into()),
            "--threads" => threads = Some(val().parse().unwrap_or_else(|_| die("bad --threads"))),
            "--demo-changes" => demo = true,
            "--copies-only" => copies = true,
            other => die(format!("unknown option {other} (see search --help)")),
        }
    }
    if let Some(n) = threads {
        rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .build_global()
            .unwrap_or_else(|e| die(format!("cannot start thread pool: {e}")));
    }
    let rounds = rounds.unwrap_or_else(|| die("--rounds is required (see search --help)"));
    if demo && copies {
        die("--demo-changes and --copies-only exclude each other");
    }
    let mutate: tobor_train::search::MutateFn = if demo {
        demo_mutate
    } else if copies {
        eprintln!("experimental: every child is an unchanged copy of its parent's body");
        copy_mutate
    } else {
        tobor_morph::structure::mutate
    };
    let body_dir = |dir: &Path, id: u32| dir.join("bodies").join(format!("body-{id:03}"));

    let (mut search, dir) = if let Some(dir) = resume {
        let cp: SearchCheckpoint = read_json(&dir.join("search.json"));
        let library: Vec<CourseSpec> = read_json(&dir.join("library.json"));
        let s = Search::restore(cp, library, mutate).unwrap_or_else(|e| die(e.to_string()));
        // A round that was cut short left lines past the last checkpoint.
        for id in s.living() {
            truncate_history(&body_dir(&dir, id).join("history.jsonl"), s.trainer(id).unwrap().generation());
        }
        (s, dir)
    } else {
        let rp = robot_path.unwrap_or_else(|| die("--robot is required (see search --help)"));
        let design: RobotSpec = read_json(&rp);
        let train = build_config(TrainConfig::default(), None, &sets);
        let mut sv = serde_json::to_value(tobor_model::BodySearchConfig::default()).expect("serialisable");
        for (key, raw) in &search_sets {
            let mut over: serde_json::Value =
                serde_json::from_str(raw).unwrap_or_else(|_| serde_json::Value::String(raw.clone()));
            for part in key.rsplit('.') {
                let mut m = serde_json::Map::new();
                m.insert(part.to_string(), over);
                over = serde_json::Value::Object(m);
            }
            merge(&mut sv, over);
        }
        let config: tobor_model::BodySearchConfig =
            serde_json::from_value(sv).unwrap_or_else(|e| die(format!("invalid search settings: {e}")));
        let library = courses_dir.as_deref().map(load_courses).unwrap_or_default();
        let run_id = format!("{}-search-s{}", design.id, train.seed);
        let dir = out.unwrap_or_else(|| PathBuf::from("target/train-runs").join(&run_id));
        fs::create_dir_all(&dir).unwrap_or_else(|e| die(format!("cannot create {}: {e}", dir.display())));
        write_json(&dir.join("design.json"), &design);
        write_json(&dir.join("config.json"), &train);
        write_json(&dir.join("library.json"), &library);
        let s = Search::new(&run_id, design, train, config, library.clone(), mutate).unwrap_or_else(|e| die(e.to_string()));
        for id in s.living() {
            start_body(&body_dir(&dir, id), s.trainer(id).unwrap(), s.robot(id).unwrap(), &library);
        }
        (s, dir)
    };
    let library: Vec<CourseSpec> = read_json(&dir.join("library.json"));
    let save_search = |s: &Search| {
        write_json(&dir.join("search.json"), &s.checkpoint());
        write_json(&dir.join("summary.json"), s.summary());
        let title = format!("Body search of {} ({})", s.design().name, s.design().id);
        let page = search_html(&title, s.summary(), s.robots());
        fs::write(dir.join("search.html"), page).unwrap_or_else(|e| die(format!("cannot write search.html: {e}")));
    };
    save_search(&search);
    let c = s_cfg_line(&search);
    println!("search | {} | out {}", c, dir.display());

    let cancel = AtomicBool::new(false);
    while search.summary().round < rounds {
        let eval_every = search.train_config().eval_every.max(1);
        let checkpoint_every = search.train_config().checkpoint_every.max(1);
        let dir_ref = &dir;
        let report = search
            .round(&cancel, &mut |id, t, stats| {
                let bd = body_dir(dir_ref, id);
                append_history(&bd.join("history.jsonl"), "gen", stats);
                let g = t.generation();
                if g % eval_every == 0 {
                    let e = t.evaluate();
                    append_history(&bd.join("history.jsonl"), "eval", &e);
                }
                if g % checkpoint_every == 0 {
                    save_checkpoint(&bd, t);
                }
            })
            .unwrap_or_else(|| die("cancelled"));
        let summary = search.summary();
        for (id, vs) in &report.ranked {
            let v = &summary.variants[*id as usize];
            let what = if v.changes.is_empty() {
                "the design".to_string()
            } else {
                format!("child of {}: {}", v.parent.unwrap_or(0), v.changes.iter().map(change_words).collect::<Vec<_>>().join("; "))
            };
            let s = vs.score;
            println!(
                "round {:>3} | body {:>3} | gen {:>6} | all {:.1}/{} = {:>5.1}% always {} ever {} progress {:.3} | rank {}{} | {}",
                report.round,
                id,
                vs.generations,
                s.completion * s.n as f32,
                s.n,
                100.0 * s.completion,
                (s.always * s.n as f32).round() as u32,
                (s.ever * s.n as f32).round() as u32,
                s.progress,
                vs.rank,
                if report.retired.contains(id) { " | retired" } else { "" },
                what
            );
        }
        let at = |id: u32| report.ranked.iter().find(|r| r.0 == id).map(|r| r.1);
        let (best, d) = (at(report.ranked[0].0).unwrap(), at(0).unwrap());
        println!(
            "round {:>3} summary | best body {} {:.1}/{} vs design {:.1}/{} at {} generations | living {:?} | retired {:?} | born {:?}",
            report.round,
            report.ranked[0].0,
            best.score.completion * best.score.n as f32,
            best.score.n,
            d.score.completion * d.score.n as f32,
            d.score.n,
            d.generations,
            search.living(),
            report.retired,
            report.born
        );
        for id in search.living() {
            let bd = body_dir(&dir, id);
            if report.born.contains(&id) {
                start_body(&bd, search.trainer(id).unwrap(), search.robot(id).unwrap(), &library);
            } else {
                save_checkpoint(&bd, search.trainer(id).unwrap());
            }
        }
        save_search(&search);
    }
    println!("done | {} rounds | page {}", search.summary().round, dir.join("search.html").display());
}

/// The settings of a search in one line.
fn s_cfg_line(s: &tobor_train::search::Search) -> String {
    let c = &s.summary().config;
    format!(
        "design {} | learner {:?} | {} bodies, {} generations per round, grace {}, {} tries | round {}",
        s.design().id,
        s.train_config().learner.kind(),
        c.variants,
        c.stage_generations,
        c.grace,
        c.tries,
        s.summary().round
    )
}

/// A new body's run folder, like a fresh run's: its inputs, an evaluation
/// and a checkpoint at the generation it starts from.
fn start_body(dir: &Path, t: &Trainer, robot: &RobotSpec, library: &[CourseSpec]) {
    fs::create_dir_all(dir).unwrap_or_else(|e| die(format!("cannot create {}: {e}", dir.display())));
    write_json(&dir.join("config.json"), t.config());
    write_json(&dir.join("robot.json"), robot);
    write_json(&dir.join("library.json"), &library.to_vec());
    let _ = fs::remove_file(dir.join("history.jsonl"));
    // An evaluation of the starting brain (on a copy, so the body's own
    // trainer is untouched: evaluation time counts in elapsed_secs).
    let mut copy = Trainer::restore(t.checkpoint(), library.to_vec()).unwrap_or_else(|e| die(e.to_string()));
    let e = copy.evaluate();
    append_history(&dir.join("history.jsonl"), "eval", &e);
    save_checkpoint(dir, t);
}

fn main() {
    let mut argv: Vec<String> = std::env::args().skip(1).collect();
    if argv.first().is_some_and(|a| a == "search") {
        argv.remove(0);
        search_main(argv);
        return;
    }
    if argv.first().is_some_and(|a| a == "gait") {
        argv.remove(0);
        gait_main(argv);
        return;
    }
    if argv.first().is_some_and(|a| a == "body") {
        argv.remove(0);
        body_main(argv);
        return;
    }
    if argv.first().is_some_and(|a| a == "score") {
        argv.remove(0);
        score_main(argv);
        return;
    }
    let args = parse_args();
    if let Some(n) = args.threads {
        rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .build_global()
            .unwrap_or_else(|e| die(format!("cannot start thread pool: {e}")));
    }

    let (mut trainer, out, fresh) = if let Some(dir) = &args.resume {
        let cp: Checkpoint = read_json(&dir.join("checkpoint.json"));
        let library = match &args.courses_dir {
            Some(d) => load_courses(d),
            None => {
                let p = dir.join("library.json");
                if p.exists() { read_json(&p) } else { Vec::new() }
            }
        };
        if !args.sets.is_empty() || args.config.is_some() {
            eprintln!("warning: config overrides are ignored when resuming");
        }
        let t = Trainer::restore(cp, library).unwrap_or_else(|e| die(e.to_string()));
        truncate_history(&dir.join("history.jsonl"), t.generation());
        (t, dir.clone(), false)
    } else if let Some(p) = &args.inherit_from {
        let robot_path = args.robot.as_deref().unwrap_or_else(|| die("--inherit-from needs --robot"));
        let robot: RobotSpec = read_json(robot_path);
        let mut cp: Checkpoint = read_json(p);
        if args.config.is_some() || !args.sets.is_empty() {
            let config = build_config(cp.config().clone(), args.config.as_deref(), &args.sets);
            let mut v = serde_json::to_value(&cp).expect("serialisable");
            v["config"] = serde_json::to_value(config).expect("serialisable");
            cp = serde_json::from_value(v).unwrap_or_else(|e| die(format!("--inherit-from: {e}")));
        }
        let library = match &args.courses_dir {
            Some(d) => load_courses(d),
            None => {
                let lp = p.parent().map(|d| d.join("library.json"));
                match lp {
                    Some(lp) if lp.exists() => read_json(&lp),
                    _ => Vec::new(),
                }
            }
        };
        let parent = Trainer::restore(cp, library.clone()).unwrap_or_else(|e| die(e.to_string()));
        let run_id = args.run_id.clone().unwrap_or_else(|| format!("{}-inherit", robot.id));
        let out = args
            .out
            .clone()
            .unwrap_or_else(|| PathBuf::from("target/train-runs").join(&run_id));
        fs::create_dir_all(&out).unwrap_or_else(|e| die(format!("cannot create {}: {e}", out.display())));
        let _ = fs::remove_file(out.join("history.jsonl"));
        write_json(&out.join("config.json"), parent.config());
        write_json(&out.join("robot.json"), &robot);
        write_json(&out.join("library.json"), &library);
        let mut t = Trainer::inherit(&run_id, robot, &parent, library).unwrap_or_else(|e| die(e.to_string()));
        t.set_reward_experiment(parent.reward_experiment());
        eprintln!("inherited from {} at round {}", p.display(), t.generation());
        (t, out, true)
    } else {
        let robot_path = args.robot.as_deref().unwrap_or_else(|| die("--robot is required (see --help)"));
        let robot: RobotSpec = read_json(robot_path);
        let config = build_config(TrainConfig::default(), args.config.as_deref(), &args.sets);
        let library = args.courses_dir.as_deref().map(load_courses).unwrap_or_default();
        let run_id = args
            .run_id
            .clone()
            .unwrap_or_else(|| format!("{}-s{}", robot.id, config.seed));
        let out = args
            .out
            .clone()
            .unwrap_or_else(|| PathBuf::from("target/train-runs").join(&run_id));
        fs::create_dir_all(&out).unwrap_or_else(|e| die(format!("cannot create {}: {e}", out.display())));
        let _ = fs::remove_file(out.join("history.jsonl"));
        write_json(&out.join("config.json"), &config);
        write_json(&out.join("robot.json"), &robot);
        write_json(&out.join("library.json"), &library);
        let mut t = Trainer::new(&run_id, robot, config, library).unwrap_or_else(|e| die(e.to_string()));
        if let Some(p) = &args.warm_start {
            let cp: Checkpoint = read_json(p);
            t.warm_start(&cp).unwrap_or_else(|e| die(e.to_string()));
        }
        (t, out, true)
    };
    if !args.exp_reward.is_empty() {
        let mut v = serde_json::to_value(trainer.reward_experiment()).expect("serialisable");
        for (k, j) in &args.exp_reward {
            let x: serde_json::Value = serde_json::from_str(j).unwrap_or_else(|e| die(format!("--exp-reward {k}: {e}")));
            if v.get(k).is_none() {
                die(format!("unknown --exp-reward key {k} (speed_cap, flat_finish, contact_slip, flight_penalty, excess_cost, contact_slip_max)"));
            }
            v[k] = x;
        }
        let e: tobor_train::reinforce::RewardExperiment =
            serde_json::from_value(v).unwrap_or_else(|e| die(format!("--exp-reward: {e}")));
        trainer.set_reward_experiment(e);
    }
    if !trainer.reward_experiment().is_off() {
        eprintln!("experimental reward: {:?}", trainer.reward_experiment());
        write_json(&out.join("experiment.json"), &trainer.reward_experiment());
    }

    let history = out.join("history.jsonl");
    let cfg = trainer.config().clone();
    if let Some(ids) = &cfg.practice_courses {
        let missing: Vec<&str> = ids
            .iter()
            .map(String::as_str)
            .filter(|id| !trainer.practice_courses().iter().any(|c| c.id == *id))
            .collect();
        if !missing.is_empty() {
            eprintln!(
                "warning: not practising on {} (not in the library, or invalid)",
                missing.join(", ")
            );
        }
    }
    let learner = match &cfg.learner {
        Learner::Evolution => format!(
            "pop {} sigma {} lr {} wd {}",
            cfg.population, cfg.sigma, cfg.learning_rate, cfg.weight_decay
        ),
        Learner::Reinforcement { settings: s } => format!(
            "reinforcement: attempts {} lr {} nudges {} horizon {} s lambda {} clip {} epochs {} minibatch {} value {:?}",
            s.attempts, s.learning_rate, s.action_noise, s.horizon_secs, s.gae_lambda, s.clip, s.epochs, s.minibatch, s.value_hidden
        ),
    };
    println!(
        "run {} | robot {} (scale {:.2} m, {} inputs, {} outputs) | brain {:?} clock {} Hz, {} params | {} | {} generated courses/gen x {:.0} scales, {} s limit | practise {} | held out {} | {} threads | out {}",
        trainer.run_id(),
        trainer.robot().id,
        trainer.robot().scale(),
        trainer.layout().n_inputs(),
        trainer.layout().n_outputs(),
        cfg.brain.hidden,
        cfg.brain.clock_hz,
        trainer.champion().params.len(),
        learner,
        cfg.courses_per_gen,
        cfg.terrain.course_length_scales,
        cfg.max_episode_secs,
        id_list(&trainer.practice_courses()),
        id_list(&trainer.held_out_courses()),
        rayon::current_num_threads(),
        out.display(),
    );

    if let Some(m) = trainer.morph() {
        let t = m.tuning();
        println!(
            "body | tuning {} values, range {} | pairs {:?} | loop parts {:?} | budgets size {} mass {} power {} | design {}",
            m.n_values(),
            t.range,
            m.pairs(),
            m.loop_parts(),
            t.budget.size,
            t.budget.mass,
            t.budget.power,
            body_stats_line(&m.design_stats()),
        );
    }

    if fresh {
        let e = trainer.evaluate();
        println!("{}", eval_lines(&e, &trainer, args.quiet_evals));
        append_history(&history, "eval", &e);
    }

    let started = Instant::now();
    let cancel = AtomicBool::new(false);
    let mut last_eval = trainer.generation();
    let mut last_cp = trainer.generation();
    // Evaluations in a row at which every practised course was finished.
    let mut practised_streak = 0u32;
    let all_practised = |e: &EvalStats| !e.practice_courses.is_empty() && e.practice_courses.iter().all(|c| c.result.reached);
    loop {
        if args.generations.is_some_and(|n| trainer.generation() >= n) {
            break;
        }
        if args.until_practised.is_some_and(|k| practised_streak >= k) {
            println!("every practised course finished at {practised_streak} evaluations in a row");
            break;
        }
        if args.minutes.is_some_and(|m| started.elapsed().as_secs_f64() >= m * 60.0) {
            break;
        }
        let Some(stats) = trainer.step(&cancel) else { break };
        let mut line = gen_line(&stats, trainer.sigma());
        if let Some(d) = trainer.reinforcement_diagnostics() {
            line += &reinforcement_line(&d);
        }
        println!("{line}");
        append_history(&history, "gen", &stats);
        let g = trainer.generation();
        if g % cfg.eval_every == 0 {
            let e = trainer.evaluate();
            println!("{}", eval_lines(&e, &trainer, args.quiet_evals));
            append_history(&history, "eval", &e);
            last_eval = g;
            practised_streak = if all_practised(&e) { practised_streak + 1 } else { 0 };
        }
        if g % cfg.checkpoint_every == 0 {
            save_checkpoint(&out, &trainer);
            last_cp = g;
        }
    }
    let g = trainer.generation();
    if last_eval != g {
        let e = trainer.evaluate();
        println!("{}", eval_lines(&e, &trainer, args.quiet_evals));
        append_history(&history, "eval", &e);
    }
    if last_cp != g || !out.join("checkpoint.json").exists() {
        save_checkpoint(&out, &trainer);
    }
    println!(
        "done | {} generations | difficulty {:.2} | training time {:.1}s | wall {:.1}s",
        g,
        trainer.difficulty(),
        trainer.elapsed_secs(),
        started.elapsed().as_secs_f64()
    );
}
