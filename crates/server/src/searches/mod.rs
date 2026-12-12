//! Body searches on the server (evolving bodies, stage 2; the contract is
//! the second half of `tobor_model::search`).
//!
//! Every body is an ordinary run (`crate::runs`) with `RunSummary::search`
//! set; the search adds its record under `<data-dir>/searches/<id>/` (see
//! [`storage`]). One search trains at a time, on a dedicated thread
//! ([`worker`]) that steps one body one generation at a time through
//! `tobor_train::search::Search`'s step-by-step interface, so it can
//! broadcast, checkpoint, pause and stop exactly as a run's worker does.
//! While it trains a body, that body's run is the run manager's active run
//! (so replays of the live champion, `Hello::active_run` and the run
//! messages work unchanged); while a search is running or paused, nothing
//! else may start training, and the other way round.

pub mod storage;
mod worker;

use crate::runs::storage::{HistoryEntry, RunDir, RunMeta, latest_benchmark, latest_champion_completion, latest_completions, new_run_id};
use crate::runs::{OpError, RunManager, lock, same_body, train_error};
use crate::state::Broadcast;
use crate::store::{Library, check_id};
use std::io;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc as std_mpsc;
use std::sync::{Arc, Mutex};
use storage::{BodyRun, SearchDir, SearchMeta};
use tobor_model::{
    AdoptResponse, BodySearchConfig, BodySearchSummary, CourseSpec, RobotSpec, RunStatus, RunSummary, SearchBody,
    SearchDetail, SearchInfo, SearchRef, ServerMsg, TrainConfig, has_errors, validate_robot,
};
use tobor_train::Trainer;
use tobor_train::search::{DEFAULT_MUTATE, Search, body_run_id};
use tokio::sync::{broadcast, oneshot};

pub(crate) fn now_unix() -> f64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

async fn blocking<T: Send + 'static>(f: impl FnOnce() -> Result<T, OpError> + Send + 'static) -> Result<T, OpError> {
    tokio::task::spawn_blocking(f)
        .await
        .unwrap_or_else(|e| Err(OpError::new(format!("Internal error: {e}"))))
}

/// The search's place in its round summary: best body, its score and the
/// design's at the latest comparison, bodies made and living.
pub(crate) fn fill_info(info: &mut SearchInfo, summary: &BodySearchSummary) {
    info.round = summary.round;
    info.bodies = summary.variants.len() as u32;
    info.living = summary.variants.iter().filter(|v| v.retired.is_none()).count() as u32;
    // The size of the test, from a comparison when there is one.
    if let Some(n) = summary.variants.iter().flat_map(|v| v.scores.iter()).map(|s| s.score.n).find(|n| *n > 0) {
        info.courses = n;
    } else if info.courses == 0 {
        info.courses = tobor_train::VALIDATION_COURSES;
    }
    let at = |id: u32| {
        summary
            .variants
            .get(id as usize)
            .and_then(|v| v.scores.iter().find(|s| s.round == summary.round))
            .map(|s| s.score.completion)
    };
    if summary.round == 0 {
        info.best = None;
        info.best_completion = None;
        info.design_completion = None;
    } else {
        info.best = Some(summary.best);
        info.best_completion = at(summary.best);
        info.design_completion = at(0);
    }
}

/// State shared between the search's thread and the server.
pub struct SearchShared {
    pub id: String,
    pub info: Mutex<SearchInfo>,
    /// Set to abandon the generation in flight (pause, stop).
    pub cancel: AtomicBool,
}

enum Cmd {
    Pause,
    Unpause,
    Stop(oneshot::Sender<()>),
    Library(Vec<CourseSpec>),
}

struct ActiveSearch {
    shared: Arc<SearchShared>,
    cmd: std_mpsc::Sender<Cmd>,
}

pub struct SearchManager {
    pub searches_dir: PathBuf,
    runs: Arc<RunManager>,
    library: Arc<Library>,
    broadcast: broadcast::Sender<Broadcast>,
    active: Mutex<Option<ActiveSearch>>,
}

/// A body's run: its folder, `run.json`, an evaluation and a checkpoint at
/// the generation its trainer starts from (so a replay works at once).
/// Blocking.
pub(crate) fn create_body_run(
    runs: &RunManager,
    search_id: &str,
    variant: u32,
    trainer: &mut Trainer,
    robot: &RobotSpec,
) -> io::Result<RunMeta> {
    let id = trainer.run_id().to_string();
    let dir = RunDir::new(&runs.runs_dir, &id);
    let e = trainer.evaluate();
    let summary = RunSummary {
        id: id.clone(),
        robot_id: robot.id.clone(),
        robot_name: robot.name.clone(),
        status: RunStatus::Stopped,
        generation: trainer.generation(),
        created_at: now_unix(),
        elapsed_secs: trainer.elapsed_secs(),
        difficulty: trainer.difficulty(),
        last_checkpoint: Some(trainer.generation()),
        validation_completion: Some(e.headline_completion()),
        test_completion: e.test.map(|t| t.completion),
        champion_completion: None,
        robot_current: false,
        tunes_body: false,
        learner: trainer.config().learner.kind(),
        search: Some(SearchRef {
            search: search_id.to_string(),
            body: variant,
        }),
        benchmark: e.benchmark.as_ref().map(|b| b.completion),
    };
    let mut meta = RunMeta {
        summary: summary.clone(),
        config: trainer.config().clone(),
        robot: robot.clone(),
        layout: trainer.layout().clone(),
    };
    if dir.dir.exists() {
        // Left over from a crash before the search recorded the body.
        dir.delete()?;
    }
    dir.create(&meta)?;
    dir.append(&HistoryEntry::Eval(e))?;
    dir.write_checkpoint(&trainer.checkpoint())?;
    runs.publish(&dir, &mut meta, summary);
    Ok(meta)
}

impl SearchManager {
    /// Opens the searches directory. A search that was not stopped cleanly
    /// is rolled back to its last consistent state (`state.json`) and
    /// marked stopped; see [`storage`].
    pub fn open(
        searches_dir: PathBuf,
        runs: Arc<RunManager>,
        library: Arc<Library>,
        broadcast: broadcast::Sender<Broadcast>,
    ) -> io::Result<SearchManager> {
        std::fs::create_dir_all(&searches_dir)?;
        for entry in std::fs::read_dir(&searches_dir)? {
            let entry = entry?;
            let Some(id) = entry.file_name().to_str().map(str::to_owned) else {
                continue;
            };
            if !check_id(&id) || !entry.path().is_dir() {
                continue;
            }
            if let Err(e) = recover(&runs, &SearchDir::new(&searches_dir, &id)) {
                eprintln!("tobor-server: cannot recover search {id}: {e}");
            }
        }
        Ok(SearchManager {
            searches_dir,
            runs,
            library,
            broadcast,
            active: Mutex::new(None),
        })
    }

    fn dir(&self, id: &str) -> SearchDir {
        SearchDir::new(&self.searches_dir, id)
    }

    fn known_dir(&self, id: &str) -> Result<SearchDir, OpError> {
        let d = self.dir(id);
        if check_id(id) && d.exists() {
            Ok(d)
        } else {
            Err(OpError::new(format!("No body search with id \"{id}\".")))
        }
    }

    fn active_shared(&self) -> Option<Arc<SearchShared>> {
        lock(&self.active).as_ref().map(|a| a.shared.clone())
    }

    /// `info` as reported: `robot_current` computed now (blocking).
    pub fn report(&self, mut info: SearchInfo, design: &RobotSpec) -> SearchInfo {
        info.robot_current = self.runs.robot_current(design);
        info
    }

    /// The search running or paused, as reported to clients (blocking).
    pub fn active_report(&self) -> Option<SearchInfo> {
        let s = self.active_shared()?;
        let info = lock(&s.info).clone();
        let design = self.dir(&s.id).read_meta().ok()?.design;
        Some(self.report(info, &design))
    }

    pub fn send(&self, info: SearchInfo) {
        let _ = self.broadcast.send(Broadcast::Msg(Arc::new(ServerMsg::SearchUpdate { search: info })));
    }

    /// Every stored search, newest first (blocking).
    pub fn list(&self) -> io::Result<Vec<SearchInfo>> {
        let live = self.active_shared();
        let mut out = Vec::new();
        for entry in std::fs::read_dir(&self.searches_dir)? {
            let entry = entry?;
            let Some(id) = entry.file_name().to_str().map(str::to_owned) else {
                continue;
            };
            if !check_id(&id) {
                continue;
            }
            match self.dir(&id).read_meta() {
                Ok(m) => {
                    let info = match &live {
                        Some(s) if s.id == id => lock(&s.info).clone(),
                        _ => m.info,
                    };
                    out.push(self.report(info, &m.design));
                }
                Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                Err(e) => eprintln!("tobor-server: ignoring search {id}: {e}"),
            }
        }
        out.sort_by(|a, b| b.created_at.total_cmp(&a.created_at).then_with(|| b.id.cmp(&a.id)));
        Ok(out)
    }

    /// Everything about one search; `Ok(None)` if unknown (blocking).
    pub fn detail(&self, id: &str) -> io::Result<Option<SearchDetail>> {
        let d = self.dir(id);
        if !check_id(id) || !d.exists() {
            return Ok(None);
        }
        let meta = d.read_meta()?;
        let state = d.read_state()?;
        let info = match self.active_shared() {
            Some(s) if s.id == id => lock(&s.info).clone(),
            _ => meta.info.clone(),
        };
        let bodies = state
            .robots()
            .iter()
            .filter_map(|r| {
                Some(SearchBody {
                    variant: r.variant,
                    run_id: meta.run_of(r.variant)?.to_string(),
                    robot: r.robot.clone(),
                })
            })
            .collect();
        Ok(Some(SearchDetail {
            info: self.report(info, &meta.design),
            config: meta.config,
            design: meta.design,
            summary: state.summary().clone(),
            bodies,
        }))
    }

    /// Hands the active search the current course library at its next
    /// generation boundary (no-op if none).
    pub fn library_changed(&self, courses: Vec<CourseSpec>) {
        if let Some(a) = lock(&self.active).as_ref() {
            let _ = a.cmd.send(Cmd::Library(courses));
        }
    }

    fn clear_active(&self, id: &str) {
        let mut g = lock(&self.active);
        if g.as_ref().is_some_and(|a| a.shared.id == id) {
            *g = None;
        }
    }

    fn launch(self: &Arc<Self>, search: Search, dir: SearchDir, meta: SearchMeta) -> Result<SearchInfo, OpError> {
        let shared = Arc::new(SearchShared {
            id: meta.info.id.clone(),
            info: Mutex::new(meta.info.clone()),
            cancel: AtomicBool::new(false),
        });
        let (tx, rx) = std_mpsc::channel();
        *lock(&self.active) = Some(ActiveSearch {
            shared: shared.clone(),
            cmd: tx,
        });
        self.runs.set_search(Some(shared.id.clone()));
        let ctx = worker::Ctx {
            search,
            dir,
            meta,
            shared: shared.clone(),
            cmd: rx,
            manager: self.clone(),
            runs: self.runs.clone(),
        };
        let spawned = std::thread::Builder::new()
            .name(format!("search-{}", shared.id))
            .spawn(move || worker::run(ctx));
        if let Err(e) = spawned {
            self.clear_active(&shared.id);
            self.runs.set_search(None);
            return Err(OpError::new(format!("Cannot start the search thread: {e}")));
        }
        let info = lock(&shared.info).clone();
        Ok(info)
    }

    /// Starts a new search of `design`.
    pub async fn start(
        self: &Arc<Self>,
        design: RobotSpec,
        config: TrainConfig,
        search: BodySearchConfig,
        rounds: Option<u32>,
        library: Vec<CourseSpec>,
    ) -> Result<SearchInfo, OpError> {
        let _l = self.runs.lifecycle().await;
        if let Some(e) = self.runs.busy_error() {
            return Err(e);
        }
        if rounds == Some(0) {
            return Err(OpError::new("A search must run at least one round."));
        }
        let me = self.clone();
        let (s, dir, meta) = blocking(move || {
            // A robot has at most one body search.
            if !me.searches_of(&design.id)?.is_empty() {
                return Err(OpError::new(format!(
                    "{} already has a body search. Continue it, or discard it first to start a new one.",
                    design.name
                )));
            }
            let created_at = now_unix();
            let short: String = design.id.chars().take(20).collect();
            let id = new_run_id(&me.searches_dir, &format!("{short}-search"), created_at);
            let mut s = Search::new(&id, design.clone(), config.clone(), search.clone(), library, DEFAULT_MUTATE)
                .map_err(train_error)?;
            let dir = me.dir(&id);
            dir.create()?;
            let mut bodies = Vec::new();
            for v in s.living() {
                let robot = s.robot(v).expect("a living body has a robot").clone();
                let t = s.trainer_mut(v).expect("a living body has a trainer");
                create_body_run(&me.runs, &id, v, t, &robot)?;
                bodies.push(BodyRun {
                    variant: v,
                    run_id: body_run_id(&id, v),
                });
            }
            let mut info = SearchInfo {
                id: id.clone(),
                robot_id: design.id.clone(),
                robot_name: design.name.clone(),
                status: RunStatus::Running,
                created_at,
                learner: config.learner.kind(),
                round: 0,
                training: None,
                bodies: 0,
                living: 0,
                best: None,
                best_completion: None,
                design_completion: None,
                courses: tobor_train::VALIDATION_COURSES,
                stop_at_round: rounds,
                robot_current: true,
            };
            fill_info(&mut info, s.summary());
            let meta = SearchMeta {
                info,
                config,
                design,
                search,
                stop_at_round: rounds,
                bodies,
            };
            dir.write_meta(&meta)?;
            dir.write_state(&s.checkpoint())?;
            Ok((s, dir, meta))
        })
        .await?;
        self.launch(s, dir, meta)
    }

    /// Continues a stopped search exactly where it was. `rounds`: stop by
    /// itself after this many more completed rounds.
    pub async fn resume(
        self: &Arc<Self>,
        id: &str,
        rounds: Option<u32>,
        library: Vec<CourseSpec>,
    ) -> Result<SearchInfo, OpError> {
        let _l = self.runs.lifecycle().await;
        if self.active_shared().is_some_and(|s| s.id == id) {
            return Err(OpError::new(format!("Body search {id} is already active.")));
        }
        if let Some(e) = self.runs.busy_error() {
            return Err(e);
        }
        if rounds == Some(0) {
            return Err(OpError::new("A search must run at least one round."));
        }
        let dir = self.known_dir(id)?;
        let (s, dir, meta) = blocking(move || {
            let mut meta = dir.read_meta()?;
            let state = dir.read_state()?;
            let s = Search::restore(state, library, DEFAULT_MUTATE).map_err(train_error)?;
            meta.stop_at_round = rounds.map(|n| s.summary().round + n);
            meta.info.stop_at_round = meta.stop_at_round;
            meta.info.status = RunStatus::Running;
            meta.info.training = None;
            dir.write_meta(&meta)?;
            Ok((s, dir, meta))
        })
        .await?;
        self.launch(s, dir, meta)
    }

    /// Pauses (`pause = true`) or unpauses the active search.
    pub fn set_paused(&self, id: &str, pause: bool) -> Result<(), OpError> {
        let g = lock(&self.active);
        let Some(a) = g.as_ref().filter(|a| a.shared.id == id) else {
            drop(g);
            return Err(self.not_active(id));
        };
        let status = lock(&a.shared.info).status;
        match (pause, status) {
            (true, RunStatus::Running) => {
                let _ = a.cmd.send(Cmd::Pause);
                a.shared.cancel.store(true, Ordering::SeqCst);
                Ok(())
            }
            (false, RunStatus::Paused) => {
                let _ = a.cmd.send(Cmd::Unpause);
                Ok(())
            }
            (true, _) => Err(OpError::new(format!("Body search {id} is already paused."))),
            (false, _) => Err(OpError::new(format!("Body search {id} is not paused."))),
        }
    }

    fn not_active(&self, id: &str) -> OpError {
        match self.known_dir(id) {
            Ok(_) => OpError::new(format!("Body search {id} is not running (it is stopped).")),
            Err(e) => e,
        }
    }

    /// Stops the active search, keeping its exact state (mid-round
    /// included). Returns once that is saved.
    pub async fn stop(&self, id: &str) -> Result<(), OpError> {
        let _l = self.runs.lifecycle().await;
        self.stop_locked(id).await
    }

    async fn stop_locked(&self, id: &str) -> Result<(), OpError> {
        let (tx, rx) = oneshot::channel();
        {
            let g = lock(&self.active);
            let Some(a) = g.as_ref().filter(|a| a.shared.id == id) else {
                drop(g);
                return Err(self.not_active(id));
            };
            let _ = a.cmd.send(Cmd::Stop(tx));
            a.shared.cancel.store(true, Ordering::SeqCst);
        }
        let _ = rx.await;
        Ok(())
    }

    /// Stops whatever search is active (server shutdown).
    pub async fn stop_active(&self) {
        let _l = self.runs.lifecycle().await;
        if let Some(id) = self.active_shared().map(|s| s.id.clone()) {
            let _ = self.stop_locked(&id).await;
        }
    }

    /// Deletes a stopped search and the runs of all its bodies (adopted
    /// copies are ordinary runs and stay). `Ok(false)` if unknown.
    pub async fn delete(&self, id: &str) -> Result<bool, OpError> {
        let _l = self.runs.lifecycle().await;
        if self.is_active(id) {
            return Err(OpError::new(format!(
                "Body search {id} is running or paused; stop it before deleting it."
            )));
        }
        let d = self.dir(id);
        if !check_id(id) || !d.dir.is_dir() {
            return Ok(false);
        }
        let runs_dir = self.runs.runs_dir.clone();
        blocking(move || remove_search(&runs_dir, &d).map_err(OpError::from)).await?;
        Ok(true)
    }

    /// True if search `id` is running or paused.
    pub fn is_active(&self, id: &str) -> bool {
        self.active_shared().is_some_and(|s| s.id == id)
    }

    /// The body search of robot `robot_id` (the design): at most one under
    /// the rules; a list so callers clear everything (blocking).
    pub fn searches_of(&self, robot_id: &str) -> io::Result<Vec<SearchInfo>> {
        Ok(self.list()?.into_iter().filter(|s| s.robot_id == robot_id).collect())
    }

    /// Deletes stored search `id` and its bodies' runs; the caller holds
    /// the lifecycle lock and has checked it is not active (blocking).
    pub(crate) fn remove(&self, id: &str) -> io::Result<()> {
        let d = self.dir(id);
        if check_id(id) && d.dir.is_dir() {
            remove_search(&self.runs.runs_dir, &d)?;
        }
        Ok(())
    }

    /// After a change of robot `robot_id`'s name only: brings the stored
    /// `robot_name` of its stopped search, and of that search's body runs,
    /// up to date and broadcasts `SearchUpdate` / `RunUpdate`. A search
    /// that is running or paused is left as it is (its worker owns its
    /// files): returns the ids left so (blocking).
    pub(crate) fn rename_design(&self, robot_id: &str, name: &str) -> Vec<String> {
        let mut skipped = Vec::new();
        let searches = match self.searches_of(robot_id) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("tobor-server: cannot list searches: {e}");
                return skipped;
            }
        };
        for s in searches {
            if self.is_active(&s.id) {
                skipped.push(s.id);
                continue;
            }
            let d = self.dir(&s.id);
            let mut meta = match d.read_meta() {
                Ok(m) => m,
                Err(e) => {
                    eprintln!("tobor-server: search {}: cannot read search.json: {e}", s.id);
                    continue;
                }
            };
            for b in &meta.bodies {
                let rd = RunDir::new(&self.runs.runs_dir, &b.run_id);
                if check_id(&b.run_id) && rd.read_meta().is_ok_and(|m| m.summary.robot_name != name) {
                    self.runs.rename_stored(&b.run_id, name);
                }
            }
            if meta.info.robot_name != name {
                meta.info.robot_name = name.to_string();
                if let Err(e) = d.write_meta(&meta) {
                    eprintln!("tobor-server: search {}: cannot write search.json: {e}", s.id);
                    continue;
                }
                let info = self.report(meta.info.clone(), &meta.design);
                self.send(info);
            }
        }
        skipped
    }

    /// Adopts body `variant` of search `id` (see `AdoptResponse`): works
    /// while the search runs (its body's newest checkpoint) and after.
    ///
    /// Body 0 makes the run the design robot's one brain: refused when the
    /// library no longer holds the design unchanged, and when the robot
    /// has a brain unless `replace` (then the new run is made completely
    /// first and the old brain deleted after). The error's flag is true for
    /// a conflict with what is stored (409).
    pub async fn adopt(
        &self,
        id: &str,
        variant: u32,
        name: String,
        replace: bool,
    ) -> Result<AdoptResponse, (bool, OpError)> {
        let plain = |e: OpError| (false, e);
        let d = self.known_dir(id).map_err(plain)?;
        // Body 0 changes the design robot's brain: nothing may start, stop
        // or delete runs meanwhile.
        let _l = if variant == 0 { Some(self.runs.lifecycle().await) } else { None };
        let runs = self.runs.clone();
        let library = self.library.clone();
        let (robot, run) = blocking(move || {
            let meta = d.read_meta()?;
            let run_id = meta
                .run_of(variant)
                .ok_or_else(|| OpError::new(format!("Body search {} has no body {variant}.", meta.info.id)))?
                .to_string();
            let src = RunDir::new(&runs.runs_dir, &run_id);
            let src_meta = src.read_meta()?;
            let cp = src
                .latest_checkpoint()?
                .ok_or_else(|| OpError::new(format!("Body {variant} has no checkpoint yet.")))?;
            let generation = cp.generation();
            // Body 0: the brain the design robot has now, to replace.
            let mut old_brains = Vec::new();
            // The robot: the design itself for body 0, else a new library
            // robot with this body.
            let robot = if variant == 0 {
                let design = &meta.design;
                let current = match library.robots.get(&design.id)? {
                    Some(r) if same_body(&r, design) => r,
                    Some(r) => {
                        return Ok(Err(OpError::new(format!(
                            "{} has been changed since this search started, so this brain no longer fits it. Save the body as a new robot instead.",
                            r.name
                        ))));
                    }
                    None => {
                        return Ok(Err(OpError::new(format!(
                            "{} is no longer in the library. Save the body as a new robot instead.",
                            design.name
                        ))));
                    }
                };
                old_brains = runs.brains_of(&design.id)?;
                if let Some(b) = old_brains.first() {
                    if !replace {
                        return Ok(Err(OpError::new(format!(
                            "{} already has a brain ({}). Replace it with this one, or save the body as a new robot.",
                            current.name,
                            crate::runs::generations_text(b.generation)
                        ))));
                    }
                    if old_brains.iter().any(|b| runs.is_active(&b.id)) {
                        return Ok(Err(OpError::new(format!(
                            "{}'s brain is training; stop it before replacing it.",
                            current.name
                        ))));
                    }
                }
                current
            } else {
                let name = name.trim().to_string();
                if name.is_empty() {
                    return Err(OpError::new("Give the new robot a name."));
                }
                let mut robot = src_meta.robot.clone();
                robot.id = fresh_robot_id(&library, &name)?;
                robot.name = name;
                let issues = validate_robot(&robot);
                if has_errors(&issues) {
                    return Err(OpError {
                        message: "The body is not a valid robot.".into(),
                        issues,
                    });
                }
                library.robots.put(&robot)?;
                robot
            };
            let created_at = now_unix();
            let new_id = new_run_id(&runs.runs_dir, &robot.id, created_at);
            // Built under a name no listing reads (not a valid id), then
            // renamed into place: the run appears complete or not at all.
            let building = RunDir::new(&runs.runs_dir, &format!(".adopting-{new_id}"));
            if building.dir.exists() {
                building.delete()?;
            }
            let dst = building.clone();
            let mut history = Vec::new();
            for e in src.history()?.into_iter().filter(|e| e.generation() <= generation) {
                history.push(match e {
                    HistoryEntry::Gen(mut g) => {
                        g.run_id = new_id.clone();
                        HistoryEntry::Gen(g)
                    }
                    HistoryEntry::Eval(mut v) => {
                        v.run_id = new_id.clone();
                        HistoryEntry::Eval(v)
                    }
                });
            }
            let gens: Vec<_> = history
                .iter()
                .filter_map(|e| if let HistoryEntry::Gen(g) = e { Some(g.clone()) } else { None })
                .collect();
            let evals: Vec<_> = history
                .iter()
                .filter_map(|e| if let HistoryEntry::Eval(v) = e { Some(v.clone()) } else { None })
                .collect();
            let (v, t) = latest_completions(&evals);
            let summary = RunSummary {
                id: new_id.clone(),
                robot_id: robot.id.clone(),
                robot_name: robot.name.clone(),
                status: RunStatus::Stopped,
                generation,
                created_at,
                elapsed_secs: cp.elapsed_secs(),
                difficulty: cp.difficulty(),
                last_checkpoint: Some(generation),
                validation_completion: v,
                test_completion: t,
                champion_completion: latest_champion_completion(&gens),
                robot_current: false,
                tunes_body: false,
                learner: src_meta.summary.learner,
                search: None,
                benchmark: latest_benchmark(&evals, src_meta.summary.benchmark),
            };
            let mut new_meta = RunMeta {
                summary: summary.clone(),
                config: src_meta.config.clone(),
                robot: robot.clone(),
                layout: src_meta.layout.clone(),
            };
            dst.create(&new_meta)?;
            for e in &history {
                dst.append(e)?;
            }
            for g in src.checkpoints()?.into_iter().filter(|g| *g <= generation) {
                if let Some(c) = src.read_checkpoint(g)? {
                    dst.write_checkpoint(&c.renamed(&new_id, &robot.id, &robot.name))?;
                }
            }
            let dst = RunDir::new(&runs.runs_dir, &new_id);
            std::fs::rename(&building.dir, &dst.dir)?;
            runs.publish(&dst, &mut new_meta, summary);
            // Body 0 with `replace`: the new brain is in place; the old one
            // goes.
            for b in &old_brains {
                runs.remove_dir(&b.id)?;
            }
            Ok(Ok((robot, new_meta.summary)))
        })
        .await
        .map_err(plain)?
        .map_err(|e| (true, e))?;
        Ok(AdoptResponse { robot, run })
    }
}

/// A library id for a new robot named `name`: its letters and digits
/// (lower case, `-` between words), else `robot`, with `-2`, `-3`, …
/// appended if taken.
fn fresh_robot_id(library: &Library, name: &str) -> Result<String, OpError> {
    let mut taken = |id: &str| library.robots.get(id).map(|r| r.is_some());
    Ok(fresh_id(name, &mut taken)?)
}

/// A robot id for `name` (see `fresh_robot_id`) for which `taken` says
/// false.
pub(crate) fn fresh_id(name: &str, taken: &mut impl FnMut(&str) -> io::Result<bool>) -> io::Result<String> {
    let mut base = String::new();
    for c in name.chars() {
        if c.is_ascii_alphanumeric() {
            base.push(c.to_ascii_lowercase());
        } else if !base.ends_with('-') && !base.is_empty() {
            base.push('-');
        }
    }
    let base: String = base.trim_end_matches('-').chars().take(48).collect();
    let base = if base.is_empty() || !check_id(&base) { "robot".to_string() } else { base };
    let mut id = base.clone();
    let mut n = 2;
    while taken(&id)? {
        id = format!("{base}-{n}");
        n += 1;
    }
    Ok(id)
}

/// Start-up: a search whose record does not say `Stopped` was interrupted.
/// Roll it back to `state.json`: every living body's run goes back to the
/// generation the state holds for it (history cut, later checkpoints
/// removed, the state's checkpoint written if missing), bodies made after
/// the state was saved are removed, and the search is marked stopped.
fn recover(runs: &RunManager, d: &SearchDir) -> io::Result<()> {
    let mut meta = match d.read_meta() {
        Ok(m) => m,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(e),
    };
    if meta.info.status == RunStatus::Stopped {
        return Ok(());
    }
    let state = d.read_state()?;
    let known = state.summary().variants.len() as u32;
    let mut kept = Vec::new();
    for b in std::mem::take(&mut meta.bodies) {
        let rd = RunDir::new(&runs.runs_dir, &b.run_id);
        if b.variant >= known {
            if check_id(&b.run_id) && rd.dir.is_dir() {
                rd.delete()?;
            }
            continue;
        }
        if let Some(cp) = state.body(b.variant) {
            let g = cp.generation();
            rd.truncate_history(g)?;
            for later in rd.checkpoints()?.into_iter().filter(|x| *x > g) {
                let _ = std::fs::remove_file(rd.dir.join("checkpoints").join(format!("gen-{later:06}.json")));
            }
            if rd.read_checkpoint(g)?.is_none() {
                rd.write_checkpoint(cp)?;
            }
            if let Ok(mut m) = rd.read_meta() {
                let (gens, evals) = rd.history_split()?;
                let (v, t) = latest_completions(&evals);
                let s = &mut m.summary;
                s.status = RunStatus::Stopped;
                s.generation = g;
                s.last_checkpoint = Some(g);
                s.elapsed_secs = cp.elapsed_secs();
                s.difficulty = cp.difficulty();
                s.champion_completion = latest_champion_completion(&gens);
                s.validation_completion = v;
                s.test_completion = t;
                s.benchmark = latest_benchmark(&evals, s.benchmark);
                rd.write_meta(&m)?;
            }
        } else if let Ok(mut m) = rd.read_meta()
            && m.summary.status != RunStatus::Stopped
        {
            m.summary.status = RunStatus::Stopped;
            rd.write_meta(&m)?;
        }
        kept.push(b);
    }
    meta.bodies = kept;
    meta.info.status = RunStatus::Stopped;
    meta.info.training = None;
    fill_info(&mut meta.info, state.summary());
    d.write_meta(&meta)
}

/// Deletes a search folder and the runs of all its bodies (blocking).
fn remove_search(runs_dir: &std::path::Path, d: &SearchDir) -> io::Result<()> {
    if let Ok(meta) = d.read_meta() {
        for b in &meta.bodies {
            let rd = RunDir::new(runs_dir, &b.run_id);
            if check_id(&b.run_id) && rd.dir.is_dir() {
                rd.delete()?;
            }
        }
    }
    d.delete()
}

/// True if the library still holds the design unchanged.
pub fn design_current(library: &Library, design: &RobotSpec) -> bool {
    matches!(library.robots.get(&design.id), Ok(Some(r)) if same_body(&r, design))
}
