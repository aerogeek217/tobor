//! One robot, one brain, and one training: brings data saved before these
//! rules under them, at start-up, before the server serves anything
//! (PLAN.md, "What happens to what is already saved" under "One robot, one
//! brain" and "One training").
//!
//! - **Brains.** Ordinary runs (not bodies of a search) are grouped by
//!   robot id. The robot keeps, among the runs whose snapshot body equals
//!   its current body, the best one ([`brain_rank`]). Every other run gets a
//!   robot of its own: a new library robot with the run's snapshot body, a
//!   fresh id, named "<robot> (brain 2)", "(brain 3)", … in rank order.
//! - **Searches.** Grouped by design robot id. Body 0's run of a search is
//!   a brain too (the search's starting design), so a robot that keeps an
//!   ordinary brain keeps no search: every search of it moves to a new
//!   robot with that search's design, whose brain is the search's body 0.
//!   A robot without an ordinary brain keeps, among the searches whose
//!   design is its current body, the one with the most rounds done (ties:
//!   newest), and its body 0 is the robot's brain. The searches that leave
//!   a robot are named "<robot> (search)", "<robot> (search 2)", … in rank
//!   order, skipping names the library already has. A robot whose only
//!   brain is body 0 of its one search is the normal state: nothing moves.
//!
//! Nothing is copied or deleted: a move re-points the run or search in
//! place, file by file with atomic writes (the run's checkpoints, then its
//! `run.json`; for a search every body run, `state.json`, then
//! `search.json`). The planned moves are written to
//! `one-brain-migration.pending.json` before the first file changes, and
//! every step of a move is idempotent, so a crash in the middle is finished
//! at the next start (a move that fails is retried there; the others go
//! on). Once every robot has at most one brain and one
//! search, both for its current body, a run plans nothing and changes
//! nothing. Each move is logged and appended to `one-brain-migration.json`.

use crate::runs::same_body;
use crate::runs::storage::{RunDir, RunMeta};
use crate::searches::fresh_id;
use crate::searches::storage::{SearchDir, SearchMeta};
use crate::store::{Library, check_id, write_atomic};
use serde::{Deserialize, Serialize};
use std::cmp::Ordering;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use tobor_model::{RobotSpec, has_errors, validate_robot};

/// The log of moves, a JSON array of [`Move`], in the data directory.
pub const LOG_FILE: &str = "one-brain-migration.json";
/// The moves planned and not yet all done.
pub const PENDING_FILE: &str = "one-brain-migration.pending.json";

/// What is moved.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MoveKind {
    /// An ordinary run (a brain).
    Brain,
    /// A body search and the runs of its bodies.
    Search,
}

/// One move: run or search `item` from robot `from_id` to a new robot.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Move {
    pub kind: MoveKind,
    /// The run id or the search id.
    pub item: String,
    pub from_id: String,
    pub from_name: String,
    /// Why it moved: "not the best brain", "trained on an earlier body",
    /// "robot deleted", ….
    pub reason: String,
    pub to_id: String,
    pub to_name: String,
    /// Set when the new robot does not pass today's robot checks (it is
    /// kept anyway, so no brain is lost to a newer rule).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
    /// Unix seconds when the move was done.
    #[serde(default)]
    pub at: f64,
}

/// A planned move: the record and the robot it moves to.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct Planned {
    record: Move,
    robot: RobotSpec,
}

/// Brings `data_dir` under the rule (see the module docs). Returns the
/// moves done (empty when there was nothing to do). A move that fails is
/// logged, the others go on, and it stays in the pending file to be tried
/// again at the next start (nothing new is planned until it is done).
/// Blocking.
pub fn run(data_dir: &Path, library: &Library) -> io::Result<Vec<Move>> {
    let runs_dir = data_dir.join("runs");
    let searches_dir = data_dir.join("searches");
    let pending_path = data_dir.join(PENDING_FILE);
    let mut done = Vec::new();
    // A migration interrupted earlier: finish it first.
    if pending_path.is_file() {
        let planned: Vec<Planned> = serde_json::from_slice(&fs::read(&pending_path)?)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        eprintln!(
            "tobor-server: one robot, one brain: finishing {} move(s) left from an earlier start",
            planned.len()
        );
        if !execute(data_dir, library, &runs_dir, &searches_dir, planned, &mut done)? {
            return Ok(done);
        }
    }
    let planned = plan(library, &runs_dir, &searches_dir)?;
    if !planned.is_empty() {
        write_pending(&pending_path, &planned)?;
        execute(data_dir, library, &runs_dir, &searches_dir, planned, &mut done)?;
    }
    Ok(done)
}

fn write_pending(path: &Path, planned: &[Planned]) -> io::Result<()> {
    let mut bytes = serde_json::to_vec_pretty(planned).map_err(io::Error::other)?;
    bytes.push(b'\n');
    write_atomic(path, &bytes)
}

/// Does the planned moves (already in the pending file), logging each and
/// appending it to the log; after each, the pending file keeps what is
/// left. Returns true when every move was done (the pending file is then
/// removed).
fn execute(
    data_dir: &Path,
    library: &Library,
    runs_dir: &Path,
    searches_dir: &Path,
    planned: Vec<Planned>,
    done: &mut Vec<Move>,
) -> io::Result<bool> {
    let pending_path = data_dir.join(PENDING_FILE);
    let mut failed: Vec<Planned> = Vec::new();
    let mut left: std::collections::VecDeque<Planned> = planned.into();
    while let Some(p) = left.pop_front() {
        let r = match p.record.kind {
            MoveKind::Brain => move_run(library, &RunDir::new(runs_dir, &p.record.item), &p.robot),
            MoveKind::Search => move_search(library, runs_dir, &SearchDir::new(searches_dir, &p.record.item), &p.robot),
        };
        if let Err(e) = r {
            eprintln!(
                "tobor-server: one robot, one brain: cannot move {} to robot {} yet ({e}); it is tried again at the next start",
                p.record.item, p.robot.id
            );
            failed.push(p);
            continue;
        }
        let mut m = p.record;
        m.at = now_unix();
        eprintln!(
            "tobor-server: one robot, one brain: moved {} {} from robot {} (\"{}\") to new robot {} (\"{}\"): {}{}",
            match m.kind {
                MoveKind::Brain => "brain",
                MoveKind::Search => "body search",
            },
            m.item,
            m.from_id,
            m.from_name,
            m.to_id,
            m.to_name,
            m.reason,
            m.note.as_deref().map(|n| format!(" ({n})")).unwrap_or_default()
        );
        append_log(data_dir, &m)?;
        done.push(m);
        let rest: Vec<Planned> = failed.iter().cloned().chain(left.iter().cloned()).collect();
        if !rest.is_empty() {
            write_pending(&pending_path, &rest)?;
        }
    }
    if failed.is_empty() {
        match fs::remove_file(&pending_path) {
            Ok(()) => {}
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            Err(e) => return Err(e),
        }
        Ok(true)
    } else {
        write_pending(&pending_path, &failed)?;
        Ok(false)
    }
}

fn now_unix() -> f64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

/// Appends one move to the log file (rewritten atomically).
fn append_log(data_dir: &Path, m: &Move) -> io::Result<()> {
    let path = data_dir.join(LOG_FILE);
    let mut all: Vec<serde_json::Value> = match fs::read(&path) {
        Ok(b) => serde_json::from_slice(&b).unwrap_or_else(|e| {
            eprintln!("tobor-server: {} is not a JSON list ({e}); starting it again", path.display());
            Vec::new()
        }),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Vec::new(),
        Err(e) => return Err(e),
    };
    all.push(serde_json::to_value(m).map_err(io::Error::other)?);
    let mut bytes = serde_json::to_vec_pretty(&all).map_err(io::Error::other)?;
    bytes.push(b'\n');
    write_atomic(&path, &bytes)
}

/// Sub-directories of `dir` whose names are valid ids, sorted.
fn ids_in(dir: &Path) -> io::Result<Vec<String>> {
    let mut out = Vec::new();
    let rd = match fs::read_dir(dir) {
        Ok(rd) => rd,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(out),
        Err(e) => return Err(e),
    };
    for e in rd {
        let e = e?;
        if let Some(id) = e.file_name().to_str()
            && check_id(id)
            && e.path().is_dir()
        {
            out.push(id.to_string());
        }
    }
    out.sort();
    Ok(out)
}

/// Brains best first: measured on the standard test before unmeasured,
/// higher score first; then (ties and the unmeasured) most generations,
/// then newest.
pub fn brain_rank(a: &RunMeta, b: &RunMeta) -> Ordering {
    let (sa, sb) = (&a.summary, &b.summary);
    match (sa.benchmark, sb.benchmark) {
        (Some(x), Some(y)) => y.total_cmp(&x),
        (Some(_), None) => Ordering::Less,
        (None, Some(_)) => Ordering::Greater,
        (None, None) => Ordering::Equal,
    }
    .then_with(|| sb.generation.cmp(&sa.generation))
    .then_with(|| sb.created_at.total_cmp(&sa.created_at))
    .then_with(|| sa.id.cmp(&sb.id))
}

/// Searches best first: most rounds done, then newest.
fn search_rank(a: &SearchMeta, b: &SearchMeta) -> Ordering {
    b.info
        .round
        .cmp(&a.info.round)
        .then_with(|| b.info.created_at.total_cmp(&a.info.created_at))
        .then_with(|| a.info.id.cmp(&b.info.id))
}

/// The moves that bring the stored data under the rule.
fn plan(library: &Library, runs_dir: &Path, searches_dir: &Path) -> io::Result<Vec<Planned>> {
    let robots: HashMap<String, RobotSpec> = library.robots.list()?.into_iter().map(|r| (r.id.clone(), r)).collect();
    // Ids not to give a new robot: the library's, and every id a run or a
    // search still names (so a deleted robot's id is not handed to another
    // brain while its own brain still names it).
    let mut reserved: HashSet<String> = robots.keys().cloned().collect();

    // Robot names not to give a new robot.
    let mut names: HashSet<String> = robots.values().map(|r| r.name.clone()).collect();
    // What every run says about its place in a search.
    let mut search_of_run: HashMap<String, Option<tobor_model::SearchRef>> = HashMap::new();

    let mut brains: BTreeMap<String, Vec<RunMeta>> = BTreeMap::new();
    for id in ids_in(runs_dir)? {
        let dir = RunDir::new(runs_dir, &id);
        match dir.read_meta() {
            Ok(m) => {
                reserved.insert(m.summary.robot_id.clone());
                reserved.insert(m.robot.id.clone());
                search_of_run.insert(id.clone(), m.summary.search.clone());
                if m.summary.search.is_none() {
                    brains.entry(m.summary.robot_id.clone()).or_default().push(m);
                }
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            Err(e) => eprintln!("tobor-server: one robot, one brain: leaving run {id} alone (cannot read it: {e})"),
        }
    }
    let mut searches: BTreeMap<String, Vec<SearchMeta>> = BTreeMap::new();
    for id in ids_in(searches_dir)? {
        match SearchDir::new(searches_dir, &id).read_meta() {
            Ok(m) => {
                reserved.insert(m.design.id.clone());
                searches.entry(m.design.id.clone()).or_default().push(m);
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            Err(e) => eprintln!("tobor-server: one robot, one brain: leaving search {id} alone (cannot read it: {e})"),
        }
    }

    let mut out = Vec::new();
    let new_robot = |snapshot: &RobotSpec, name: String, reserved: &mut HashSet<String>| -> io::Result<(RobotSpec, Option<String>)> {
        let id = fresh_id(&name, &mut |id: &str| Ok(reserved.contains(id)))?;
        reserved.insert(id.clone());
        let mut robot = snapshot.clone();
        robot.id = id;
        robot.name = name;
        let issues = validate_robot(&robot);
        let note = has_errors(&issues).then(|| {
            let first = issues.iter().find(|i| i.severity == tobor_model::Severity::Error).map(|i| i.message.trim_end_matches('.').to_string()).unwrap_or_default();
            format!("this body does not pass today's robot checks ({first}); kept as it was trained")
        });
        Ok((robot, note))
    };

    // A name for the `k`-th thing (from 1) of `kind` leaving robot `base`
    // that no robot has: "Rover (search)", "Rover (search 2)", … (brains
    // count from 2: "Rover (brain 2)").
    let mut fresh_name = |base: &str, kind: &str, k: &mut u32| -> String {
        loop {
            let name = if *k == 1 { format!("{base} ({kind})") } else { format!("{base} ({kind} {k})") };
            *k += 1;
            if names.insert(name.clone()) {
                return name;
            }
        }
    };

    // Robots that keep an ordinary brain: their searches all move.
    let mut keeps_brain: HashSet<String> = HashSet::new();
    for (robot_id, mut runs) in brains {
        let lib = robots.get(&robot_id);
        runs.sort_by(brain_rank);
        let kept = lib.and_then(|r| runs.iter().position(|m| same_body(r, &m.robot)));
        if kept.is_some() {
            keeps_brain.insert(robot_id.clone());
        }
        let base = lib.map(|r| r.name.clone()).unwrap_or_else(|| runs[0].summary.robot_name.clone());
        let mut k = 2;
        for (i, m) in runs.iter().enumerate() {
            if Some(i) == kept {
                continue;
            }
            let reason = match lib {
                None => "its robot is no longer in the library",
                Some(r) if !same_body(r, &m.robot) => "trained on an earlier body of the robot",
                Some(_) => "the robot keeps a better brain",
            };
            let (robot, note) = new_robot(&m.robot, fresh_name(&base, "brain", &mut k), &mut reserved)?;
            out.push(Planned {
                record: Move {
                    kind: MoveKind::Brain,
                    item: m.summary.id.clone(),
                    from_id: robot_id.clone(),
                    from_name: m.summary.robot_name.clone(),
                    reason: reason.into(),
                    to_id: robot.id.clone(),
                    to_name: robot.name.clone(),
                    note,
                    at: 0.0,
                },
                robot,
            });
        }
    }

    for (robot_id, mut list) in searches {
        // A search whose body 0 run does not name it (the searches are
        // opened and repaired before this, so such a run names another
        // search) is left alone rather than moved away from its brain.
        list.retain(|m| {
            let body0 = m.run_of(0).and_then(|r| search_of_run.get(r));
            let ok = body0.is_none_or(|s| s.as_ref().is_some_and(|s| s.search == m.info.id && s.body == 0));
            if !ok {
                eprintln!(
                    "tobor-server: one robot, one training: leaving search {} alone (its starting design's run is not marked as its body 0)",
                    m.info.id
                );
            }
            ok
        });
        if list.is_empty() {
            continue;
        }
        let lib = robots.get(&robot_id);
        list.sort_by(search_rank);
        let own_brain = keeps_brain.contains(&robot_id);
        let kept = if own_brain {
            None
        } else {
            lib.and_then(|r| list.iter().position(|m| same_body(r, &m.design)))
        };
        let base = lib.map(|r| r.name.clone()).unwrap_or_else(|| list[0].info.robot_name.clone());
        let mut k = 1;
        for (i, m) in list.iter().enumerate() {
            if Some(i) == kept {
                continue;
            }
            let reason = match lib {
                None => "its robot is no longer in the library",
                Some(r) if !same_body(r, &m.design) => "started from an earlier body of the robot",
                Some(_) if own_brain => "the robot keeps its own brain; this search's starting design has a brain of its own",
                Some(_) => "the robot keeps a search with more rounds",
            };
            let (robot, note) = new_robot(&m.design, fresh_name(&base, "search", &mut k), &mut reserved)?;
            out.push(Planned {
                record: Move {
                    kind: MoveKind::Search,
                    item: m.info.id.clone(),
                    from_id: robot_id.clone(),
                    from_name: m.info.robot_name.clone(),
                    reason: reason.into(),
                    to_id: robot.id.clone(),
                    to_name: robot.name.clone(),
                    note,
                    at: 0.0,
                },
                robot,
            });
        }
    }
    Ok(out)
}

/// Saves `robot` in the library unless it is there already as it is.
fn ensure_robot(library: &Library, robot: &RobotSpec) -> io::Result<()> {
    if library.robots.get(&robot.id)?.as_ref() != Some(robot) {
        library.robots.put(robot)?;
    }
    Ok(())
}

/// Re-points one run's checkpoints and `run.json` at `robot` (id and name).
/// Idempotent; `run.json` last.
fn repoint_run(dir: &RunDir, robot: &RobotSpec) -> io::Result<()> {
    for g in dir.checkpoints()? {
        if let Some(cp) = dir.read_checkpoint(g)?
            && (cp.robot().id != robot.id || cp.robot().name != robot.name)
        {
            dir.write_checkpoint(&cp.renamed(cp.run_id(), &robot.id, &robot.name))?;
        }
    }
    let mut meta = dir.read_meta()?;
    if meta.summary.robot_id != robot.id
        || meta.summary.robot_name != robot.name
        || meta.robot.id != robot.id
        || meta.robot.name != robot.name
    {
        meta.summary.robot_id = robot.id.clone();
        meta.summary.robot_name = robot.name.clone();
        meta.robot.id = robot.id.clone();
        meta.robot.name = robot.name.clone();
        dir.write_meta(&meta)?;
    }
    Ok(())
}

/// Moves one brain to its new robot: the robot first, then the run.
fn move_run(library: &Library, dir: &RunDir, robot: &RobotSpec) -> io::Result<()> {
    ensure_robot(library, robot)?;
    if dir.exists() {
        repoint_run(dir, robot)?;
    }
    Ok(())
}

/// Moves one search to its new robot: the robot, every body run,
/// `state.json`, then `search.json`.
fn move_search(library: &Library, runs_dir: &Path, d: &SearchDir, robot: &RobotSpec) -> io::Result<()> {
    ensure_robot(library, robot)?;
    if !d.exists() {
        return Ok(());
    }
    let mut meta = d.read_meta()?;
    for b in &meta.bodies {
        let rd = RunDir::new(runs_dir, &b.run_id);
        if check_id(&b.run_id) && rd.exists() {
            repoint_run(&rd, robot)?;
        }
    }
    repoint_state(&d.dir.join("state.json"), robot)?;
    if meta.info.robot_id != robot.id
        || meta.info.robot_name != robot.name
        || meta.design.id != robot.id
        || meta.design.name != robot.name
    {
        meta.info.robot_id = robot.id.clone();
        meta.info.robot_name = robot.name.clone();
        meta.design.id = robot.id.clone();
        meta.design.name = robot.name.clone();
        d.write_meta(&meta)?;
    }
    Ok(())
}

/// Sets id and name of every robot in a search's `state.json` (the design,
/// every body's robot and every living body's checkpoint robot) to
/// `robot`'s. Edited as JSON so the file keeps its format exactly.
fn repoint_state(path: &PathBuf, robot: &RobotSpec) -> io::Result<()> {
    let bytes = match fs::read(path) {
        Ok(b) => b,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(e),
    };
    let mut v: serde_json::Value =
        serde_json::from_slice(&bytes).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    let mut changed = false;
    let mut set = |r: Option<&mut serde_json::Value>| {
        if let Some(serde_json::Value::Object(o)) = r {
            for (k, val) in [("id", &robot.id), ("name", &robot.name)] {
                if o.get(k).and_then(|x| x.as_str()) != Some(val.as_str()) {
                    o.insert(k.to_string(), serde_json::Value::String(val.clone()));
                    changed = true;
                }
            }
        }
    };
    set(v.get_mut("design"));
    if let Some(serde_json::Value::Array(robots)) = v.get_mut("robots") {
        for r in robots {
            set(r.get_mut("robot"));
        }
    }
    if let Some(serde_json::Value::Array(bodies)) = v.get_mut("bodies") {
        for b in bodies {
            // `(variant, checkpoint)` pairs.
            set(b.get_mut(1).and_then(|c| c.get_mut("robot")));
        }
    }
    if changed {
        write_atomic(path, &serde_json::to_vec(&v).map_err(io::Error::other)?)?;
    }
    Ok(())
}
