//! Training runs: lifecycle of the single active run, storage, listing.
//!
//! One run trains at a time. Its [`tobor_train::Trainer`] lives on a
//! dedicated OS thread ([`worker`]) that blocks on the global rayon pool; the
//! async side talks to it through a command channel plus a cancel flag (so a
//! pause or stop abandons the generation in flight), and reads its live state
//! (summary, latest champion) from [`Shared`] without ever waiting for it.
//!
//! Start, resume, stop and delete are serialised by an async lifecycle lock,
//! so two of them can never race on the active slot or a run directory.
//!
//! Every summary the server reports (REST list and detail, `Hello`,
//! `RunUpdate`) goes through [`RunManager::report`], which computes
//! `RunSummary::robot_current` against the robot library at that moment.
//!
//! New settings (`PUT /runs/{id}/config`, [`RunManager::set_config`]) are
//! held in the run's record (`RunMeta::config`), which wins over a
//! checkpoint's settings when the run is resumed. The active run's worker
//! gets them through its command channel between generations and keeps the
//! newest asked for in [`Shared::config`]; a stopped run has its record and
//! then its newest checkpoint written at once.

pub mod storage;
mod worker;

use crate::state::Broadcast;
use crate::store::{Library, check_id};
use std::io;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc as std_mpsc;
use std::sync::{Arc, Mutex, MutexGuard};
use storage::{RunDir, RunMeta, latest_benchmark, latest_champion_completion, latest_completions, now_unix};
use tobor_model::{
    BrainSnapshot, CourseSpec, Issue, RobotSpec, RunDetail, RunStatus, RunSummary, Severity,
    ServerMsg, TrainConfig,
};
use tobor_train::{Checkpoint, TrainError, Trainer};
use tokio::sync::{broadcast, oneshot};

/// A failed run operation, reported to the client as `ServerMsg::Error`.
#[derive(Debug, Clone, PartialEq)]
pub struct OpError {
    pub message: String,
    pub issues: Vec<Issue>,
}

impl OpError {
    pub fn new(message: impl Into<String>) -> OpError {
        OpError {
            message: message.into(),
            issues: Vec::new(),
        }
    }
}

impl From<io::Error> for OpError {
    fn from(e: io::Error) -> Self {
        OpError::new(format!("Storage error: {e}"))
    }
}

/// Converts a trainer error, keeping only error-severity issues. An invalid
/// configuration with a single error (e.g. nothing left to practise on)
/// uses that error's text as the message.
pub fn train_error(e: TrainError) -> OpError {
    let issues: Vec<Issue> = match &e {
        TrainError::InvalidRobot(i) | TrainError::InvalidConfig(i) | TrainError::InvalidCourse(i) => {
            i.iter()
                .filter(|i| i.severity == Severity::Error)
                .cloned()
                .collect()
        }
        _ => Vec::new(),
    };
    let message = match &e {
        TrainError::InvalidRobot(_) => "The robot cannot be trained.".to_string(),
        TrainError::InvalidConfig(_) if issues.len() == 1 => issues[0].message.clone(),
        TrainError::InvalidConfig(_) => "The training settings are not valid.".to_string(),
        TrainError::InvalidCourse(_) => "The course cannot be simulated.".to_string(),
        other => {
            let s = other.to_string();
            let mut c = s.chars();
            match c.next() {
                Some(f) => f.to_uppercase().collect::<String>() + c.as_str() + ".",
                None => s,
            }
        }
    };
    OpError { message, issues }
}

/// The champion as of the last completed generation, for live replays.
#[derive(Debug, Clone)]
pub struct LiveChampion {
    pub brain: BrainSnapshot,
    pub sigma: f32,
    pub generation: u32,
    /// With body tuning: the champion's body values and body
    /// (`Trainer::champion_body_values`, `Trainer::champion_body`), and the
    /// run's body step. `None` / 1 for a fixed body.
    pub body_values: Option<Vec<f32>>,
    pub body: Option<RobotSpec>,
    pub body_step: f32,
    /// For a reinforcement run, the spread of its random nudges per output
    /// (`Trainer::nudges`): a swarm replay is the champion with nudges.
    pub nudges: Option<Vec<f32>>,
    /// The scale the run is pinned to (`Trainer::reference_scale`).
    pub reference_scale: Option<f32>,
    /// The settings the champion was trained with.
    pub config: TrainConfig,
}

/// State of the active run shared between its thread and the server.
pub struct Shared {
    pub id: String,
    pub robot: RobotSpec,
    /// The newest settings asked for (`RunDetail::config`); the trainer
    /// takes them at its next generation boundary.
    pub config: Mutex<TrainConfig>,
    pub summary: Mutex<RunSummary>,
    pub champion: Mutex<Option<Arc<LiveChampion>>>,
    /// Set to abandon the generation in flight (pause, stop).
    pub cancel: AtomicBool,
}

impl Shared {
    pub fn summary(&self) -> RunSummary {
        lock(&self.summary).clone()
    }
}

pub(crate) fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

enum Cmd {
    Pause,
    Unpause,
    /// Stop, write a final checkpoint, free the slot, then reply.
    Stop(oneshot::Sender<()>),
    Library(Vec<CourseSpec>),
    /// New settings, from the next generation.
    Config(Box<TrainConfig>),
}

/// Why [`RunManager::set_config`] refused.
#[derive(Debug)]
pub enum ConfigError {
    /// No such run.
    Unknown(OpError),
    /// The run is a body of a body search: its search's settings change it.
    Search(OpError),
    /// Invalid settings, a fixed setting changed, or storage.
    Refused(OpError),
}

/// Handle to the run currently training or paused.
pub struct ActiveRun {
    pub shared: Arc<Shared>,
    /// The run's own worker; `None` for a body of a search, which the
    /// search's worker trains (see [`crate::searches`]).
    cmd: Option<std_mpsc::Sender<Cmd>>,
}

/// The error for a command on a run that belongs to a body search. Body 0's
/// run is the robot's brain: it trains only as part of the search.
pub fn owned_by_search(run_id: &str, search: &tobor_model::SearchRef) -> OpError {
    if search.body == 0 {
        return OpError::new(format!(
            "This brain is the starting design of body search {}, so it trains only as part of it. Resume the body search to train it, or Discard the body search to train the brain alone.",
            search.search
        ));
    }
    OpError::new(format!(
        "Run {run_id} is body {} of body search {}; the search trains and stops it. Use Save as to make it a robot of its own.",
        search.body, search.search
    ))
}

/// True if `summary` is a robot's brain: an ordinary run, or body 0 of a
/// body search (see "One robot, one training" in `tobor_model::protocol`).
pub fn is_brain(summary: &RunSummary) -> bool {
    summary.search.as_ref().is_none_or(|r| r.body == 0)
}

pub struct RunManager {
    pub runs_dir: PathBuf,
    /// The robot library, for `RunSummary::robot_current`.
    library: Arc<Library>,
    active: Mutex<Option<ActiveRun>>,
    lifecycle: tokio::sync::Mutex<()>,
    broadcast: broadcast::Sender<Broadcast>,
    /// The body search that is running or paused, if any (one thing trains
    /// at a time: see [`crate::searches`]).
    search: Mutex<Option<String>>,
}

async fn blocking<T: Send + 'static>(
    f: impl FnOnce() -> Result<T, OpError> + Send + 'static,
) -> Result<T, OpError> {
    tokio::task::spawn_blocking(f)
        .await
        .unwrap_or_else(|e| Err(OpError::new(format!("Internal error: {e}"))))
}

impl RunManager {
    /// Opens the runs directory. Runs that were not stopped cleanly (the
    /// process died while training) are rolled back to their last checkpoint
    /// and marked `Stopped`, so they can be resumed.
    pub fn open(
        runs_dir: PathBuf,
        broadcast: broadcast::Sender<Broadcast>,
        library: Arc<Library>,
    ) -> io::Result<RunManager> {
        std::fs::create_dir_all(&runs_dir)?;
        for entry in std::fs::read_dir(&runs_dir)? {
            let entry = entry?;
            let Some(id) = entry.file_name().to_str().map(str::to_owned) else {
                continue;
            };
            if !check_id(&id) || !entry.path().is_dir() {
                continue;
            }
            let dir = RunDir::new(&runs_dir, &id);
            if let Err(e) = recover(&dir) {
                eprintln!("tobor-server: cannot recover run {id}: {e}");
            }
        }
        Ok(RunManager {
            runs_dir,
            library,
            active: Mutex::new(None),
            lifecycle: tokio::sync::Mutex::new(()),
            broadcast,
            search: Mutex::new(None),
        })
    }

    /// The lock that serialises starting, resuming, stopping and deleting
    /// runs and searches.
    pub(crate) async fn lifecycle(&self) -> tokio::sync::MutexGuard<'_, ()> {
        self.lifecycle.lock().await
    }

    /// Marks body search `id` as the thing that trains (`None`: none).
    pub(crate) fn set_search(&self, id: Option<String>) {
        *lock(&self.search) = id;
    }

    /// The body search that is running or paused, if any.
    pub fn active_search(&self) -> Option<String> {
        lock(&self.search).clone()
    }

    /// Makes `shared` (a body of the active search) the active run, or
    /// clears the active run when `None`. Commands to it are refused (the
    /// search owns it).
    pub(crate) fn set_search_body(&self, shared: Option<Arc<Shared>>) {
        *lock(&self.active) = shared.map(|shared| ActiveRun { shared, cmd: None });
    }

    /// The error if `id` is a stored run that belongs to a body search.
    fn search_owned(&self, id: &str) -> Option<OpError> {
        if !check_id(id) {
            return None;
        }
        let meta = self.dir(id).read_meta().ok()?;
        meta.summary.search.as_ref().map(|s| owned_by_search(id, s))
    }

    fn dir(&self, id: &str) -> RunDir {
        RunDir::new(&self.runs_dir, id)
    }

    fn active_shared(&self) -> Option<Arc<Shared>> {
        lock(&self.active).as_ref().map(|a| a.shared.clone())
    }

    /// The run currently training or paused, if any. `robot_current` is
    /// not computed: use [`Self::active_report`] for anything sent to a
    /// client.
    pub fn active_summary(&self) -> Option<RunSummary> {
        self.active_shared().map(|s| s.summary())
    }

    /// The active run's summary as reported to clients (blocking: reads
    /// the robot library).
    pub fn active_report(&self) -> Option<RunSummary> {
        self.active_shared()
            .map(|s| self.report(s.summary(), &s.robot))
    }

    /// `summary` as reported to clients: `robot_current` computed against
    /// the robot library now (blocking: reads one robot file).
    pub fn report(&self, mut summary: RunSummary, snapshot: &RobotSpec) -> RunSummary {
        summary.robot_current = self.robot_current(snapshot);
        summary
    }

    /// True while the library holds a robot with the snapshot's id whose
    /// body (everything but its name) equals the snapshot.
    pub fn robot_current(&self, snapshot: &RobotSpec) -> bool {
        if !check_id(&snapshot.id) {
            return false;
        }
        match self.library.robots.get(&snapshot.id) {
            Ok(Some(r)) => same_body(&r, snapshot),
            Ok(None) => false,
            Err(e) => {
                eprintln!("tobor-server: cannot read robot {}: {e}", snapshot.id);
                false
            }
        }
    }

    /// Reported summaries of every stored run of robot `robot_id`
    /// (blocking).
    pub fn robot_runs(&self, robot_id: &str) -> io::Result<Vec<RunSummary>> {
        Ok(self
            .list()?
            .into_iter()
            .filter(|s| s.robot_id == robot_id)
            .collect())
    }

    /// The brain of robot `robot_id`: its runs that are ordinary or body 0
    /// of a body search ([`is_brain`]), newest first. The rules keep this to
    /// at most one; a list so that callers clear everything if older data
    /// ever held more (blocking).
    pub fn brains_of(&self, robot_id: &str) -> io::Result<Vec<RunSummary>> {
        Ok(self
            .robot_runs(robot_id)?
            .into_iter()
            .filter(is_brain)
            .collect())
    }

    /// True if run `id` is the active run (training or paused).
    pub fn is_active(&self, id: &str) -> bool {
        self.active_shared().is_some_and(|s| s.id == id)
    }

    /// Deletes stored run `id`'s folder; the caller holds the lifecycle
    /// lock and has checked that the run is not active (blocking).
    pub(crate) fn remove_dir(&self, id: &str) -> io::Result<()> {
        let dir = self.dir(id);
        if check_id(id) && dir.dir.is_dir() {
            dir.delete()?;
        }
        Ok(())
    }

    /// After a change of robot `robot_id`'s name only: brings
    /// `RunSummary::robot_name` of its brain up to date and broadcasts
    /// `RunUpdate`. The active run gets the name in its live summary, which
    /// its worker writes with its next update. A brain that is body 0 of a
    /// search is left to the search (`SearchManager::rename_design`), which
    /// renames every body (blocking).
    pub(crate) fn rename_brain(&self, robot_id: &str, name: &str) {
        let brains = match self.brains_of(robot_id) {
            Ok(b) => b,
            Err(e) => {
                eprintln!("tobor-server: cannot list runs: {e}");
                return;
            }
        };
        for b in brains.into_iter().filter(|b| b.robot_name != name && b.search.is_none()) {
            if let Some(shared) = self.active_shared().filter(|s| s.id == b.id) {
                lock(&shared.summary).robot_name = name.to_string();
                if let Some(run) = self.active_report() {
                    let _ = self.broadcast.send(Broadcast::Msg(Arc::new(ServerMsg::RunUpdate { run })));
                }
                continue;
            }
            self.rename_stored(&b.id, name);
        }
    }

    /// Sets `robot_name` in stopped run `id`'s summary and broadcasts
    /// `RunUpdate` (blocking).
    pub(crate) fn rename_stored(&self, id: &str, name: &str) {
        let dir = self.dir(id);
        match dir.read_meta() {
            Ok(mut meta) => {
                let mut summary = meta.summary.clone();
                summary.robot_name = name.to_string();
                self.publish(&dir, &mut meta, summary);
            }
            Err(e) => eprintln!("tobor-server: run {id}: cannot read run.json: {e}"),
        }
    }

    /// After robot `robot_id` was saved or deleted: broadcasts a `RunUpdate`
    /// for each of its runs whose `robot_current` differs from `before`
    /// (from [`Self::robot_runs`] taken before the change). Blocking.
    pub fn robot_changed(&self, robot_id: &str, before: &[RunSummary]) {
        let after = match self.robot_runs(robot_id) {
            Ok(a) => a,
            Err(e) => {
                eprintln!("tobor-server: cannot list runs: {e}");
                return;
            }
        };
        for run in after {
            let was = before.iter().find(|b| b.id == run.id).map(|b| b.robot_current);
            if was != Some(run.robot_current) {
                let _ = self
                    .broadcast
                    .send(Broadcast::Msg(Arc::new(ServerMsg::RunUpdate { run })));
            }
        }
    }

    /// Live champion + snapshot of the active run, if `id` is active.
    pub fn live(&self, id: &str) -> Option<(Arc<Shared>, Option<Arc<LiveChampion>>)> {
        let s = self.active_shared().filter(|s| s.id == id)?;
        let c = lock(&s.champion).clone();
        Some((s, c))
    }

    /// Hands the active run the current library at its next generation
    /// boundary (no-op if nothing is training).
    pub fn library_changed(&self, courses: Vec<CourseSpec>) {
        if let Some(cmd) = lock(&self.active).as_ref().and_then(|a| a.cmd.as_ref()) {
            let _ = cmd.send(Cmd::Library(courses));
        }
    }

    /// Clears the active slot if it still holds run `id` (called by the
    /// worker as it exits).
    fn clear_active(&self, id: &str) {
        let mut g = lock(&self.active);
        if g.as_ref().is_some_and(|a| a.shared.id == id) {
            *g = None;
        }
    }

    /// Why nothing new may start training now, if something already does:
    /// an ordinary run, or a body search (one thing trains at a time).
    pub(crate) fn busy_error(&self) -> Option<OpError> {
        if let Some(id) = self.active_search() {
            return Some(OpError::new(format!(
                "Body search {id} is running or paused; stop it before starting anything else."
            )));
        }
        self.active_summary().map(|s| {
            OpError::new(format!(
                "Run {} is {}; stop it before starting another.",
                s.id,
                if s.status == RunStatus::Paused { "paused" } else { "training" }
            ))
        })
    }

    fn launch(
        self: &Arc<Self>,
        trainer: Trainer,
        dir: RunDir,
        meta: RunMeta,
        fresh: bool,
    ) -> Result<RunSummary, OpError> {
        let shared = Arc::new(Shared {
            id: meta.summary.id.clone(),
            robot: meta.robot.clone(),
            config: Mutex::new(meta.config.clone()),
            summary: Mutex::new(meta.summary.clone()),
            champion: Mutex::new(None),
            cancel: AtomicBool::new(false),
        });
        let (tx, rx) = std_mpsc::channel();
        *lock(&self.active) = Some(ActiveRun {
            shared: shared.clone(),
            cmd: Some(tx),
        });
        let ctx = worker::Ctx {
            trainer,
            dir,
            meta,
            shared: shared.clone(),
            cmd: rx,
            manager: self.clone(),
            broadcast: self.broadcast.clone(),
            fresh,
        };
        let spawned = std::thread::Builder::new()
            .name(format!("train-{}", shared.id))
            .spawn(move || worker::run(ctx));
        if let Err(e) = spawned {
            self.clear_active(&shared.id);
            return Err(OpError::new(format!("Cannot start the training thread: {e}")));
        }
        Ok(shared.summary())
    }

    /// Starts a new run of `robot` with `config` and `library`.
    pub async fn start(
        self: &Arc<Self>,
        robot: RobotSpec,
        config: TrainConfig,
        library: Vec<CourseSpec>,
    ) -> Result<RunSummary, OpError> {
        let _l = self.lifecycle.lock().await;
        if let Some(e) = self.busy_error() {
            return Err(e);
        }
        let runs_dir = self.runs_dir.clone();
        let me = self.clone();
        let (trainer, dir, meta) = blocking(move || {
            // One robot, one brain.
            if let Some(b) = me.brains_of(&robot.id)?.first() {
                return Err(has_brain_error(&robot.name, b));
            }
            let created_at = now_unix();
            let id = storage::new_run_id(&runs_dir, &robot.id, created_at);
            let trainer = Trainer::new(&id, robot.clone(), config.clone(), library)
                .map_err(train_error)?;
            let summary = RunSummary {
                learner: config.learner.kind(),
                id: id.clone(),
                robot_id: robot.id.clone(),
                robot_name: robot.name.clone(),
                status: RunStatus::Running,
                generation: 0,
                created_at,
                elapsed_secs: 0.0,
                difficulty: trainer.difficulty(),
                last_checkpoint: None,
                validation_completion: None,
                test_completion: None,
                champion_completion: None,
                // Recomputed whenever the summary is reported.
                robot_current: true,
                tunes_body: config.body.is_some(),
                search: None,
                benchmark: None,
                settings_changes: 0,
            };
            let meta = RunMeta {
                summary,
                layout: trainer.layout().clone(),
                config,
                robot,
                config_changes: Vec::new(),
                last_eval: None,
            };
            let dir = RunDir::new(&runs_dir, &id);
            dir.create(&meta)?;
            Ok((trainer, dir, meta))
        })
        .await?;
        self.launch(trainer, dir, meta, true)
    }

    /// Continues a stopped run from its newest checkpoint.
    pub async fn resume(
        self: &Arc<Self>,
        id: &str,
        library: Vec<CourseSpec>,
    ) -> Result<RunSummary, OpError> {
        let _l = self.lifecycle.lock().await;
        if let Some(e) = self.search_owned(id) {
            return Err(e);
        }
        if let Some(e) = self.active_search().and(self.busy_error()) {
            return Err(e);
        }
        if let Some(s) = self.active_summary() {
            return Err(if s.id == id {
                OpError::new(format!("Run {id} is already active."))
            } else {
                self.busy_error().unwrap()
            });
        }
        let dir = self.known_dir(id)?;
        let (trainer, dir, meta) = blocking(move || {
            let mut meta = dir.read_meta()?;
            let cp = dir
                .latest_checkpoint()?
                .ok_or_else(|| OpError::new("This run has no checkpoint to resume from."))?;
            let generation = cp.generation();
            let mut trainer = Trainer::restore(cp, library).map_err(train_error)?;
            let (gens, evals) = dir.truncate_history_split(generation)?;
            meta.truncate_changes(generation);
            // The record's settings win: they may be newer than the
            // checkpoint's.
            if *trainer.config() != meta.config {
                trainer.set_config(meta.config.clone()).map_err(train_error)?;
                meta.record_change(generation);
            }
            let (v, t) = latest_completions(&evals);
            let s = &mut meta.summary;
            s.champion_completion = latest_champion_completion(&gens);
            s.status = RunStatus::Running;
            s.generation = generation;
            s.elapsed_secs = trainer.elapsed_secs();
            s.difficulty = trainer.difficulty();
            s.last_checkpoint = Some(generation);
            s.validation_completion = v;
            s.test_completion = t;
            s.benchmark = latest_benchmark(&evals, s.benchmark);
            dir.write_meta(&meta)?;
            Ok((trainer, dir, meta))
        })
        .await?;
        self.launch(trainer, dir, meta, false)
    }

    fn known_dir(&self, id: &str) -> Result<RunDir, OpError> {
        let dir = self.dir(id);
        if check_id(id) && dir.exists() {
            Ok(dir)
        } else {
            Err(OpError::new(format!("No run with id \"{id}\".")))
        }
    }

    fn not_active(&self, id: &str) -> OpError {
        match self.known_dir(id) {
            Ok(_) => OpError::new(format!("Run {id} is not training (it is stopped).")),
            Err(e) => e,
        }
    }

    /// Pauses (`pause = true`) or unpauses the active run.
    pub fn set_paused(&self, id: &str, pause: bool) -> Result<(), OpError> {
        let g = lock(&self.active);
        let Some(a) = g.as_ref().filter(|a| a.shared.id == id) else {
            drop(g);
            return Err(self.search_owned(id).unwrap_or_else(|| self.not_active(id)));
        };
        let Some(cmd) = a.cmd.as_ref() else {
            let s = a.shared.summary();
            return Err(match &s.search {
                Some(r) => owned_by_search(id, r),
                None => OpError::new(format!("Run {id} is not training on its own.")),
            });
        };
        let status = a.shared.summary().status;
        match (pause, status) {
            (true, RunStatus::Running) => {
                let _ = cmd.send(Cmd::Pause);
                // After the command, so the worker finds it when the
                // abandoned generation returns.
                a.shared.cancel.store(true, Ordering::SeqCst);
                Ok(())
            }
            (false, RunStatus::Paused) => {
                let _ = cmd.send(Cmd::Unpause);
                Ok(())
            }
            (true, _) => Err(OpError::new(format!("Run {id} is already paused."))),
            (false, _) => Err(OpError::new(format!("Run {id} is not paused."))),
        }
    }

    /// Stops the active run: abandons the generation in flight, writes a
    /// final checkpoint of the exact current state and frees the slot.
    /// Returns once all of that is done.
    pub async fn stop(&self, id: &str) -> Result<(), OpError> {
        let _l = self.lifecycle.lock().await;
        self.stop_locked(id).await
    }

    async fn stop_locked(&self, id: &str) -> Result<(), OpError> {
        let (tx, rx) = oneshot::channel();
        {
            let g = lock(&self.active);
            let Some(a) = g.as_ref().filter(|a| a.shared.id == id) else {
                drop(g);
                return Err(self.search_owned(id).unwrap_or_else(|| self.not_active(id)));
            };
            let Some(cmd) = a.cmd.as_ref() else {
                let s = a.shared.summary();
                return Err(match &s.search {
                    Some(r) => owned_by_search(id, r),
                    None => OpError::new(format!("Run {id} is not training on its own.")),
                });
            };
            let _ = cmd.send(Cmd::Stop(tx));
            a.shared.cancel.store(true, Ordering::SeqCst);
        }
        // Err = the worker died; it has cleared the slot itself.
        let _ = rx.await;
        Ok(())
    }

    /// Stops the active ordinary run (server shutdown). A body of a search
    /// is left to the search manager.
    pub async fn stop_active(&self) {
        let _l = self.lifecycle.lock().await;
        let own = lock(&self.active)
            .as_ref()
            .filter(|a| a.cmd.is_some())
            .map(|a| a.shared.id.clone());
        if let Some(id) = own {
            let _ = self.stop_locked(&id).await;
        }
    }

    /// Writes `summary` as reported now into run `id`'s `run.json` and
    /// broadcasts `RunUpdate` (for a search's bodies, which have no worker
    /// of their own). Blocking.
    pub(crate) fn publish(&self, dir: &RunDir, meta: &mut RunMeta, summary: RunSummary) {
        meta.summary = self.report(summary, &meta.robot);
        if let Err(e) = dir.write_meta(meta) {
            eprintln!("tobor-server: run {}: cannot write run.json: {e}", meta.summary.id);
        }
        let _ = self.broadcast.send(Broadcast::Msg(Arc::new(ServerMsg::RunUpdate {
            run: meta.summary.clone(),
        })));
    }

    /// Broadcasts `RunUpdate` for stored run `meta` as reported now, without
    /// writing it (blocking).
    pub(crate) fn announce(&self, meta: &RunMeta) {
        let run = self.report(meta.summary.clone(), &meta.robot);
        let _ = self.broadcast.send(Broadcast::Msg(Arc::new(ServerMsg::RunUpdate { run })));
    }

    /// Every stored run, newest first; the active run with its live summary.
    pub fn list(&self) -> io::Result<Vec<RunSummary>> {
        let live = self.active_shared();
        let robots: std::collections::HashMap<String, RobotSpec> = self
            .library
            .robots
            .list()?
            .into_iter()
            .map(|r| (r.id.clone(), r))
            .collect();
        let current = |snapshot: &RobotSpec| {
            robots
                .get(&snapshot.id)
                .is_some_and(|r| same_body(r, snapshot))
        };
        let mut out = Vec::new();
        for entry in std::fs::read_dir(&self.runs_dir)? {
            let entry = entry?;
            let Some(id) = entry.file_name().to_str().map(str::to_owned) else {
                continue;
            };
            if !check_id(&id) {
                continue;
            }
            match &live {
                Some(s) if s.id == id => {
                    let mut summary = s.summary();
                    summary.robot_current = current(&s.robot);
                    out.push(summary);
                }
                _ => match self.dir(&id).read_meta() {
                    Ok(m) => {
                        let mut summary = m.summary;
                        summary.robot_current = current(&m.robot);
                        out.push(summary);
                    }
                    Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                    Err(e) => eprintln!("tobor-server: ignoring run {id}: {e}"),
                },
            }
        }
        out.sort_by(|a, b| {
            b.created_at
                .total_cmp(&a.created_at)
                .then_with(|| b.id.cmp(&a.id))
        });
        Ok(out)
    }

    /// Full detail of one run; `Ok(None)` if unknown. `id` must pass
    /// `store::check_id`.
    pub fn detail(&self, id: &str) -> io::Result<Option<RunDetail>> {
        let dir = self.dir(id);
        if !dir.exists() {
            return Ok(None);
        }
        // Read the live summary first: the worker updates history and
        // checkpoints before the summary, so everything the summary (and
        // every broadcast so far) mentions is on disk.
        let live = self.active_summary().filter(|s| s.id == id);
        let meta = dir.read_meta()?;
        let (gens, evals) = dir.history_split()?;
        let checkpoints = dir.checkpoints()?;
        let config = match self.active_shared().filter(|s| s.id == id) {
            Some(s) => lock(&s.config).clone(),
            None => meta.config,
        };
        let summary = match live {
            Some(s) => s,
            None => {
                let mut s = meta.summary;
                s.champion_completion = latest_champion_completion(&gens);
                s
            }
        };
        // The newest champion body: the live champion's while this run is
        // active (training or paused), otherwise its last checkpoint's.
        let body = if config.body.is_none() {
            None
        } else {
            let live_body = self
                .live(id)
                .and_then(|(_, champ)| champ)
                .map(|c| c.body.clone());
            match live_body {
                Some(b) => b,
                None => dir.latest_checkpoint()?.and_then(|cp| cp.body()),
            }
        };
        Ok(Some(RunDetail {
            summary: self.report(summary, &meta.robot),
            config,
            robot: meta.robot,
            body,
            layout: meta.layout,
            gens,
            evals,
            checkpoints,
            config_changes: meta.config_changes,
        }))
    }

    /// `PUT /runs/{id}/config`: the settings run `id` trains with from now
    /// on (see "Changing the settings" in `tobor_model::protocol`), checked
    /// against its record (`tobor_train::check_config_change`) and against
    /// `library` (something to practise on). The active run's worker takes
    /// them at its next generation boundary and records where
    /// (`RunMeta::config_changes`); a stopped run has its record written,
    /// then its newest checkpoint, at once. Then `RunUpdate` goes out.
    /// Returns the detail as it now is, `config` the new settings.
    pub async fn set_config(
        self: &Arc<Self>,
        id: &str,
        new: TrainConfig,
        library: Vec<CourseSpec>,
    ) -> Result<RunDetail, ConfigError> {
        let _l = self.lifecycle.lock().await;
        let dir = self.known_dir(id).map_err(ConfigError::Unknown)?;
        let me = self.clone();
        let id = id.to_string();
        tokio::task::spawn_blocking(move || -> Result<RunDetail, ConfigError> {
            let refused = |e: OpError| ConfigError::Refused(e);
            let mut meta = dir.read_meta().map_err(|e| refused(e.into()))?;
            if let Some(r) = &meta.summary.search {
                return Err(ConfigError::Search(OpError::new(format!(
                    "Run {id} is body {} of body search {}: change the body search's settings instead.",
                    r.body, r.search
                ))));
            }
            tobor_train::check_config_change(&meta.config, &new).map_err(|e| refused(train_error(e)))?;
            tobor_train::check_practice_courses(&new, &library).map_err(|e| refused(train_error(e)))?;
            let handed = {
                let g = lock(&me.active);
                match g.as_ref().filter(|a| a.shared.id == id) {
                    Some(a) => {
                        *lock(&a.shared.config) = new.clone();
                        if let Some(cmd) = &a.cmd {
                            let _ = cmd.send(Cmd::Config(Box::new(new.clone())));
                        }
                        true
                    }
                    None => false,
                }
            };
            if handed {
                if let Some(run) = me.active_report() {
                    let _ = me.broadcast.send(Broadcast::Msg(Arc::new(ServerMsg::RunUpdate { run })));
                }
            } else if new != meta.config {
                // Record first: its settings win when the run is resumed.
                let cp = dir.latest_checkpoint().map_err(|e| refused(e.into()))?;
                let changed = match &cp {
                    Some(cp) => Some(cp.with_config(new.clone()).map_err(|e| refused(train_error(e)))?),
                    None => None,
                };
                meta.config = new;
                if let Some(cp) = &changed {
                    meta.record_change(cp.generation());
                }
                dir.write_meta(&meta).map_err(|e| refused(e.into()))?;
                if let Some(cp) = &changed {
                    dir.write_checkpoint(cp).map_err(|e| refused(e.into()))?;
                }
                me.announce(&meta);
            } else {
                me.announce(&meta);
            }
            me.detail(&id)
                .map_err(|e| refused(e.into()))?
                .ok_or_else(|| ConfigError::Unknown(OpError::new(format!("No run with id \"{id}\"."))))
        })
        .await
        .unwrap_or_else(|e| Err(ConfigError::Refused(OpError::new(format!("Internal error: {e}")))))
    }

    /// Deletes a stopped ordinary run. `Ok(false)` if unknown; `Err` if it
    /// is active or belongs to a body search (body 0's run is deleted with
    /// its search: `SearchManager::reset_brain`).
    pub async fn delete(&self, id: &str) -> Result<bool, OpError> {
        let _l = self.lifecycle.lock().await;
        self.delete_locked(id).await
    }

    /// [`Self::delete`] with the lifecycle lock held.
    pub(crate) async fn delete_locked(&self, id: &str) -> Result<bool, OpError> {
        if let Some(e) = self.search_owned(id) {
            return Err(e);
        }
        if self.active_summary().is_some_and(|s| s.id == id) {
            return Err(OpError::new(format!(
                "Run {id} is active; stop it before deleting it."
            )));
        }
        let dir = self.dir(id);
        if !check_id(id) || !dir.dir.is_dir() {
            return Ok(false);
        }
        blocking(move || dir.delete().map_err(OpError::from)).await?;
        Ok(true)
    }

    /// `POST /runs/{id}/benchmark`: scores the run's newest saved brain on
    /// the standard test and keeps the completion in its summary
    /// (`RunSummary::benchmark`); the history is left alone. Works for a
    /// stopped run and for a body of a body search that is not training
    /// right now. `Ok(None)` if the run is unknown; `Err((true, _))` while
    /// the run trains (its next evaluation measures it), `Err((false, _))`
    /// for anything else.
    pub async fn benchmark(self: &Arc<Self>, id: &str) -> Result<Option<RunSummary>, (bool, OpError)> {
        let _l = self.lifecycle.lock().await;
        if self.active_summary().is_some_and(|s| s.id == id) {
            return Err((
                true,
                OpError::new(format!(
                    "Run {id} is training; its next evaluation measures it on the standard test."
                )),
            ));
        }
        let dir = self.dir(id);
        if !check_id(id) || !dir.dir.is_dir() {
            return Ok(None);
        }
        // A body of the search that is running or paused: its worker owns
        // the run's files, and the body's next evaluation measures it.
        if let Some(active) = self.active_search()
            && dir.read_meta().is_ok_and(|m| m.summary.search.is_some_and(|r| r.search == active))
        {
            return Err((
                true,
                OpError::new(format!(
                    "Run {id} is part of body search {active}, which is running or paused; its next evaluation measures it on the standard test."
                )),
            ));
        }
        let me = self.clone();
        blocking(move || {
            let mut meta = dir.read_meta()?;
            let cp = dir
                .latest_checkpoint()?
                .ok_or_else(|| OpError::new("This run has no saved brain to score yet."))?;
            let library = me.library.courses.list()?;
            let mut trainer = Trainer::restore(cp, library).map_err(train_error)?;
            let score = trainer.benchmark();
            let mut summary = meta.summary.clone();
            summary.benchmark = Some(score.completion);
            me.publish(&dir, &mut meta, summary);
            Ok(Some(meta.summary.clone()))
        })
        .await
        .map_err(|e| (false, e))
    }

    /// A checkpoint of a stored run (any status); `Ok(None)` if the run or
    /// the generation is unknown.
    pub fn checkpoint(&self, id: &str, generation: Option<u32>) -> Result<Checkpoint, OpError> {
        let dir = self.known_dir(id)?;
        let cp = match generation {
            Some(g) => dir.read_checkpoint(g)?,
            None => dir.latest_checkpoint()?,
        };
        cp.ok_or_else(|| match generation {
            Some(g) => OpError::new(format!("Run {id} has no checkpoint at generation {g}.")),
            None => OpError::new(format!("Run {id} has no checkpoint yet.")),
        })
    }
}

/// `TrainStart` for a robot that already has a brain.
pub fn has_brain_error(robot_name: &str, brain: &RunSummary) -> OpError {
    let gens = generations_text(brain.generation);
    if brain.search.is_some() {
        return OpError::new(format!(
            "{robot_name} already has a brain ({gens}), and it trains as part of its body search. Resume the body search to train it more, or Reset the brain first to train a new one."
        ));
    }
    OpError::new(format!(
        "{robot_name} already has a brain ({gens}). Train it more to continue it, or reset its brain first to train a new one."
    ))
}

/// "1 generation", "12 generations".
pub fn generations_text(n: u32) -> String {
    if n == 1 { "1 generation".into() } else { format!("{n} generations") }
}

/// Startup: a run whose `run.json` does not say `Stopped` was interrupted.
/// Roll it back to its newest checkpoint.
fn recover(dir: &RunDir) -> io::Result<()> {
    let mut meta = match dir.read_meta() {
        Ok(m) => m,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(e),
    };
    if meta.summary.status == RunStatus::Stopped {
        // Runs stored before `champion_completion` existed: fill it in once
        // from the history.
        if meta.summary.champion_completion.is_none() && meta.summary.generation > 0 {
            let (gens, _) = dir.history_split()?;
            if let Some(c) = latest_champion_completion(&gens) {
                meta.summary.champion_completion = Some(c);
                dir.write_meta(&meta)?;
            }
        }
        return Ok(());
    }
    let cp = dir.latest_checkpoint()?;
    let generation = cp.as_ref().map(|c| c.generation()).unwrap_or(0);
    dir.truncate_history(generation)?;
    // A change recorded after the checkpoint is recorded again, at the
    // checkpoint, when the record's settings take hold at the resume.
    meta.truncate_changes(generation);
    let (gens, evals) = dir.history_split()?;
    let (v, t) = latest_completions(&evals);
    let s = &mut meta.summary;
    s.champion_completion = latest_champion_completion(&gens);
    s.status = RunStatus::Stopped;
    s.generation = generation;
    s.last_checkpoint = cp.as_ref().map(|c| c.generation());
    if let Some(c) = &cp {
        s.elapsed_secs = c.elapsed_secs();
        s.difficulty = c.difficulty();
    }
    s.validation_completion = v;
    s.test_completion = t;
    s.benchmark = latest_benchmark(&evals, s.benchmark);
    dir.write_meta(&meta)
}

/// Equal robots apart from their names (`RunSummary::robot_current`).
pub fn same_body(a: &RobotSpec, b: &RobotSpec) -> bool {
    // Destructured so a new RobotSpec field cannot be silently ignored.
    let RobotSpec {
        id,
        name: _,
        parts,
        joints,
        sensors,
        core,
    } = a;
    *id == b.id && *parts == b.parts && *joints == b.joints && *sensors == b.sensors && *core == b.core
}
