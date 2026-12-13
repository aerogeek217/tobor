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
//!
//! Body 0's run is the robot's brain ("One robot, one training" in
//! `tobor_model::protocol`). A search started on a robot that has a brain
//! continues that run as body 0 (same id, history and checkpoints); one
//! started on a robot without a brain makes it. So a body's run is always
//! found through the search's record ([`SearchMeta::run_of`]), never derived
//! from the search's id.
//!
//! Whether a search changes its bodies (`BodySearchSummary::evolving`,
//! [`SearchManager::set_evolving`]) is held in the record's
//! `SearchInfo::evolving`: that is the value a resume hands the search, and
//! `state.json` follows it. A running search reads it from its shared info
//! right before each round is finished.
//!
//! The settings a search goes on with (`PUT /searches/{id}/config`,
//! [`SearchManager::set_settings`]) are held the same way: the record's
//! `SearchMeta::config` and `SearchMeta::search` are the newest asked for
//! and win over `state.json` at a resume and a revert. A running search's
//! thread gets them from [`SearchShared::settings`] between generations and
//! hands them to `Search::set_settings`, which decides when they take hold;
//! a stopped search has the record and then `state.json` written at once.
//! When training settings take hold for a living body, its run's record
//! gets them and the generation ([`hand_to_runs`]).
//!
//! Start-up repairs delete trained data only on positive evidence:
//!
//! - Discard ([`SearchManager::delete`]) keeps body 0's run as an ordinary
//!   run. It first writes a marker in the search's folder
//!   ([`storage::DISCARD_MARKER`]), then makes body 0's run ordinary, then
//!   deletes the changed bodies' runs, then the folder. Start-up finishes a
//!   Discard only where the marker is.
//! - A start writes the changed bodies' runs, `state.json`, flags the
//!   brain's run as body 0, and writes `search.json` last. A start cut short
//!   leaves a folder without a record: start-up deletes the changed bodies'
//!   runs that name it and the folder, and makes a body 0 run that names it
//!   ordinary again.
//! - Deleting a search with its brain (Reset, a robot deleted or its body
//!   changed) goes: changed bodies, the folder (marker and all), body 0's
//!   run last, so an interruption leaves at worst the brain as an ordinary
//!   run.
//! - A revert ([`SearchManager::revert`]) writes `state.json` first: that
//!   is the moment it happens. Then the record drops the removed bodies,
//!   then their runs are deleted. Start-up finishes a revert cut short
//!   ([`clear_removed`]): `state.json` marking a body removed is the
//!   evidence, and only a run that names that body of that search is
//!   deleted. Cut short before `state.json`, nothing has changed.
//! - Anything else that looks wrong is repaired without deleting: a body 0
//!   run listed in a record without a marker that has lost its reference
//!   gets it back; a changed body's run that names a search with no folder
//!   is left on disk.

pub mod storage;
mod worker;

use crate::runs::storage::{HistoryEntry, RunDir, RunMeta, latest_benchmark, latest_champion_completion, latest_completions, new_run_id, now_unix};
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
    SearchDetail, SearchInfo, SearchRef, SearchSettings, ServerMsg, Severity, TrainConfig, has_errors,
    validate_body_search, validate_robot,
};
use tobor_train::Trainer;
use tobor_train::search::{DEFAULT_MUTATE, Search, body_run_id, round_end_of};
use tokio::sync::{broadcast, oneshot};

async fn blocking<T: Send + 'static>(f: impl FnOnce() -> Result<T, OpError> + Send + 'static) -> Result<T, OpError> {
    tokio::task::spawn_blocking(f)
        .await
        .unwrap_or_else(|e| Err(OpError::new(format!("Internal error: {e}"))))
}

/// The search's place in its round summary: best body, its score and the
/// design's at the latest comparison, bodies made and living. Removed
/// bodies (a revert) are not counted.
pub(crate) fn fill_info(info: &mut SearchInfo, summary: &BodySearchSummary) {
    info.round = summary.round;
    info.bodies = summary.variants.iter().filter(|v| !v.removed).count() as u32;
    info.living = summary.variants.iter().filter(|v| v.retired.is_none() && !v.removed).count() as u32;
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
    /// The newest settings asked for: the search's thread hands them to the
    /// search between generations.
    pub settings: Mutex<SearchSettings>,
    /// Set to abandon the generation in flight (pause, stop).
    pub cancel: AtomicBool,
}

enum Cmd {
    Pause,
    Unpause,
    Stop(oneshot::Sender<()>),
    Library(Vec<CourseSpec>),
    /// `SearchShared::info.evolving` changed: hand it to the search and
    /// write the record.
    Evolve,
    /// `SearchShared::settings` changed: hand them to the search and write
    /// the record.
    Settings,
}

/// Why [`SearchManager::set_settings`] refused.
#[derive(Debug)]
pub enum SettingsError {
    /// No such search.
    Unknown(OpError),
    /// The search is being discarded.
    Discarding(OpError),
    /// Invalid settings, a fixed setting changed, or storage.
    Refused(OpError),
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
    /// Held while `SearchEvolve` or a change of settings decides whether a
    /// search is active and hands it the value, and while a search's
    /// thread writes its last values and leaves: a value is either handed
    /// to a thread that will still write it, or written as for a stopped
    /// search.
    evolve: Mutex<()>,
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
        settings_changes: 0,
    };
    let mut meta = RunMeta {
        summary: summary.clone(),
        config: trainer.config().clone(),
        robot: robot.clone(),
        layout: trainer.layout().clone(),
        config_changes: Vec::new(),
        last_eval: Some(e.generation),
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
    /// Opens the searches directory and brings every search to a
    /// consistent state (see the module docs):
    ///
    /// - A folder with the Discard marker: the Discard is finished.
    /// - A folder without `search.json` (a start cut short before its
    ///   record, or a deletion cut short): the changed bodies' runs that
    ///   name it go, a body 0 run that names it becomes ordinary, then the
    ///   folder goes.
    /// - A record whose body 0 run has lost its reference to the search: the
    ///   reference is put back (the record lists that run as body 0).
    /// - A run that names a search with no folder: body 0's run becomes an
    ///   ordinary run (it is a brain; nothing is deleted); a changed body's
    ///   run is left on disk and counted in the log.
    /// - A search that was not stopped cleanly is rolled back to its last
    ///   consistent state (`state.json`) and marked stopped; see [`storage`].
    /// - Bodies `state.json` marks removed (a revert cut short after it
    ///   wrote `state.json`) leave the record, and their runs that name them
    ///   are deleted ([`clear_removed`]).
    /// - Bodies `state.json` knows whose runs exist but the record does not
    ///   list (a death between the two writes at the end of a round) are put
    ///   back into the record. Removed bodies are not.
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
            if let Err(e) = open_one(&runs, &SearchDir::new(&searches_dir, &id), &id) {
                eprintln!("tobor-server: cannot recover search {id}: {e}");
            }
        }
        if let Err(e) = clear_orphans(&runs, &searches_dir) {
            eprintln!("tobor-server: cannot check the runs of deleted body searches: {e}");
        }
        Ok(SearchManager {
            searches_dir,
            runs,
            library,
            broadcast,
            active: Mutex::new(None),
            evolve: Mutex::new(()),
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
        let (info, settings) = match self.active_shared() {
            Some(s) if s.id == id => (lock(&s.info).clone(), lock(&s.settings).clone()),
            _ => (
                meta.info.clone(),
                SearchSettings {
                    train: meta.config.clone(),
                    search: meta.search.clone(),
                },
            ),
        };
        let removed = |v: u32| state.summary().variants.get(v as usize).is_some_and(|v| v.removed);
        let bodies = state
            .robots()
            .iter()
            .filter(|r| !removed(r.variant))
            .filter_map(|r| {
                Some(SearchBody {
                    variant: r.variant,
                    run_id: meta.run_of(r.variant)?.to_string(),
                    robot: r.robot.clone(),
                })
            })
            .collect();
        // The record holds the value the search goes on with (for a running
        // one, the one the round in progress ends with); `state.json` may
        // still hold the one before.
        let mut summary = state.summary().clone();
        summary.evolving = info.evolving;
        // The same for the settings: the newest asked for.
        summary.config = settings.search;
        summary.round_end = round_end_of(&summary);
        Ok(Some(SearchDetail {
            info: self.report(info, &meta.design),
            config: settings.train,
            design: meta.design,
            summary,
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
            settings: Mutex::new(SearchSettings {
                train: meta.config.clone(),
                search: meta.search.clone(),
            }),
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

    /// Starts a new search of `design` (see `ClientMsg::SearchStart`). For a
    /// robot that has a brain, `config` must be `None`: the search continues
    /// that brain as body 0 from its newest checkpoint, with its settings.
    /// For a robot without one, `config` is required and body 0's run, made
    /// by the search, is the robot's brain.
    pub async fn start(
        self: &Arc<Self>,
        design: RobotSpec,
        config: Option<TrainConfig>,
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
            let brain = me.runs.brains_of(&design.id)?.into_iter().next();
            let created_at = now_unix();
            let short: String = design.id.chars().take(20).collect();
            let id = new_run_id(&me.searches_dir, &format!("{short}-search"), created_at);
            let mut s = match (&brain, config) {
                (Some(_), Some(_)) => {
                    return Err(OpError::new(format!(
                        "{} has a brain, so the body search starts from it with the brain's own training settings; none can be chosen. Reset the brain first to train with other settings.",
                        design.name
                    )));
                }
                (None, None) => {
                    return Err(OpError::new(format!(
                        "{} has no brain yet, so the body search makes it: choose its training settings.",
                        design.name
                    )));
                }
                (Some(b), None) => {
                    let cp = RunDir::new(&me.runs.runs_dir, &b.id).latest_checkpoint()?.ok_or_else(|| {
                        OpError::new(format!(
                            "{}'s brain has no saved state yet. Train it until it has one, then start the body search.",
                            design.name
                        ))
                    })?;
                    if !same_body(cp.robot(), &design) {
                        return Err(OpError::new(format!(
                            "{}'s brain was trained on another body than the robot has now, so a body search cannot start from it. Reset the brain first.",
                            design.name
                        )));
                    }
                    // The robot's name may have changed since the checkpoint
                    // was written: the bodies take the name it has now.
                    let cp = cp.renamed(cp.run_id(), &design.id, &design.name);
                    Search::from_brain(&id, cp, search.clone(), library, DEFAULT_MUTATE).map_err(train_error)?
                }
                (None, Some(config)) => {
                    Search::new(&id, design.clone(), config, search.clone(), library, DEFAULT_MUTATE).map_err(train_error)?
                }
            };
            let config = s.train_config().clone();
            let dir = me.dir(&id);
            dir.create()?;
            let brain_id = brain.as_ref().map(|b| b.id.clone());
            // Every step in the order start-up can undo (see the module
            // docs); a step that fails is undone at once.
            let made = (|| -> Result<SearchMeta, OpError> {
                let mut bodies = Vec::new();
                for v in s.living() {
                    if v == 0
                        && let Some(b) = &brain_id
                    {
                        bodies.push(BodyRun {
                            variant: 0,
                            run_id: b.clone(),
                        });
                        continue;
                    }
                    let robot = s.robot(v).expect("a living body has a robot").clone();
                    let t = s.trainer_mut(v).expect("a living body has a trainer");
                    let meta = create_body_run(&me.runs, &id, v, t, &robot)?;
                    bodies.push(BodyRun {
                        variant: v,
                        run_id: meta.summary.id,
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
                    evolving: s.evolving(),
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
                dir.write_state(&s.checkpoint())?;
                // The brain becomes body 0 before the record exists: cut
                // short here, start-up finds a folder without a record and
                // makes the brain ordinary again.
                if let Some(b) = &brain_id {
                    let rd = RunDir::new(&me.runs.runs_dir, b);
                    let mut m = rd.read_meta()?;
                    // Work past the checkpoint (none for a cleanly stopped
                    // run) is not part of the brain the search continues.
                    let g = s.trainer(0).expect("body 0 lives").generation();
                    rd.truncate_history(g)?;
                    m.truncate_last_eval(g);
                    let mut summary = m.summary.clone();
                    summary.search = Some(SearchRef {
                        search: id.clone(),
                        body: 0,
                    });
                    summary.status = RunStatus::Stopped;
                    summary.generation = g;
                    summary.last_checkpoint = Some(g);
                    me.runs.publish(&rd, &mut m, summary);
                    // `publish` only logs a failed write.
                    if rd.read_meta()?.summary.search.is_none() {
                        return Err(OpError::new(format!(
                            "Cannot start the body search: {}'s brain could not be saved as its starting design.",
                            meta.design.name
                        )));
                    }
                }
                // Last: the record. From here the search exists.
                dir.write_meta(&meta)?;
                Ok(meta)
            })();
            match made {
                Ok(meta) => Ok((s, dir, meta)),
                Err(e) => {
                    if let Err(u) = undo_start(&me.runs, &dir, &id, brain_id.as_deref()) {
                        eprintln!("tobor-server: body search {id}: cannot undo a start that failed ({u}); it is undone at the next start");
                    }
                    Err(e)
                }
            }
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
        if dir.is_discarding() {
            return Err(OpError::new(format!(
                "Body search {id} was being discarded when that stopped with an error. Discard it again."
            )));
        }
        let me = self.clone();
        let (s, dir, meta) = blocking(move || {
            let mut meta = dir.read_meta()?;
            let state = dir.read_state()?;
            let mut s = Search::restore(state, library, DEFAULT_MUTATE).map_err(train_error)?;
            // The record's values win: they may be newer than the state's.
            s.set_evolving(meta.info.evolving);
            take_recorded_settings(&meta, &mut s)?;
            hand_to_runs(&me.runs, &meta, &s, &s.living());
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

    /// Takes stopped search `id` back to body `variant` (see "Reverting to a
    /// body" in `tobor_model::search`) and returns the search as it now is.
    /// A retired body comes back from the checkpoint of its own run at the
    /// generation it was retired at (written when its training for that
    /// round ended). Order of writes (see the module docs): `state.json`,
    /// then the record without the removed bodies, then their runs go
    /// ([`clear_removed`], which start-up repeats if this is cut short).
    /// Body `variant`'s own run is left as it is and goes on when the
    /// search is resumed.
    pub async fn revert(self: &Arc<Self>, id: &str, variant: u32) -> Result<SearchDetail, RevertError> {
        let _l = self.runs.lifecycle().await;
        if self.is_active(id) {
            return Err(RevertError::Active(OpError::new(format!(
                "Body search {id} is running or paused; stop it before you revert it to a body."
            ))));
        }
        let dir = self.known_dir(id).map_err(RevertError::Unknown)?;
        if dir.is_discarding() {
            return Err(RevertError::Refused(OpError::new(format!(
                "Body search {id} was being discarded when that stopped with an error. Discard it again."
            ))));
        }
        let me = self.clone();
        let runs = self.runs.clone();
        let library = self.library.clone();
        let d = dir;
        let search_id = id.to_string();
        tokio::task::spawn_blocking(move || -> Result<SearchDetail, RevertError> {
            let refused = |e: OpError| RevertError::Refused(e);
            let meta = d.read_meta().map_err(|e| refused(e.into()))?;
            let state = d.read_state().map_err(|e| refused(e.into()))?;
            let Some(v) = state.summary().variants.get(variant as usize).cloned() else {
                return Err(RevertError::Unknown(OpError::new(format!(
                    "Body search {search_id} has no body {variant}."
                ))));
            };
            let courses = library.courses.list().map_err(|e| refused(e.into()))?;
            let mut s = Search::restore(state, courses, DEFAULT_MUTATE).map_err(|e| refused(train_error(e)))?;
            s.set_evolving(meta.info.evolving);
            take_recorded_settings(&meta, &mut s).map_err(refused)?;
            // A retired body's saved brain: the checkpoint its run has at
            // the generation it was retired at.
            let revived = if v.retired.is_some() && !v.removed {
                let cp = match meta.run_of(variant).filter(|r| check_id(r)) {
                    Some(run) => RunDir::new(&runs.runs_dir, run)
                        .read_checkpoint(v.generations)
                        .map_err(|e| refused(e.into()))?,
                    None => None,
                };
                Some(cp.ok_or_else(|| {
                    refused(OpError::new(format!(
                        "Body {variant} has no saved brain from when it was retired, so the search cannot go back to it."
                    )))
                })?)
            } else {
                None
            };
            let removed = s.revert(variant, revived).map_err(|e| refused(train_error(e)))?;
            // From here the revert has happened.
            d.write_state(&s.checkpoint()).map_err(|e| refused(e.into()))?;
            // A body revived has taken the training settings in force.
            hand_to_runs(&runs, &meta, &s, &s.living());
            eprintln!(
                "tobor-server: body search {search_id}: reverted to body {variant}, removing bodies {removed:?}"
            );
            if let Err(e) = clear_removed(&runs, &d) {
                eprintln!(
                    "tobor-server: body search {search_id}: cannot finish the revert ({e}); it is finished at the next start"
                );
            }
            let detail = me
                .detail(&search_id)
                .map_err(|e| refused(e.into()))?
                .ok_or_else(|| RevertError::Unknown(OpError::new(format!("No body search with id \"{search_id}\"."))))?;
            me.send(detail.info.clone());
            Ok(detail)
        })
        .await
        .unwrap_or_else(|e| Err(RevertError::Refused(OpError::new(format!("Internal error: {e}")))))
    }

    /// `ClientMsg::SearchEvolve`: says whether search `id` goes on retiring
    /// and making bodies (`BodySearchSummary::evolving`). A running or
    /// paused search gets it through its thread, which applies it before
    /// the round in progress is finished and writes the record; a stopped
    /// one has it written at once, the record first (the record's value is
    /// the one a resume uses), then `state.json`. Either way `SearchUpdate`
    /// goes out with the new value, also when it did not change.
    pub async fn set_evolving(self: &Arc<Self>, id: &str, on: bool) -> Result<(), OpError> {
        let _l = self.runs.lifecycle().await;
        let handed = {
            let _g = lock(&self.evolve);
            match lock(&self.active).as_ref().filter(|a| a.shared.id == id) {
                Some(a) => {
                    let info = {
                        let mut i = lock(&a.shared.info);
                        i.evolving = on;
                        i.clone()
                    };
                    let _ = a.cmd.send(Cmd::Evolve);
                    Some(info)
                }
                None => None,
            }
        };
        let me = self.clone();
        if let Some(info) = handed {
            let id = id.to_string();
            let info = blocking(move || {
                let design = me.dir(&id).read_meta()?.design;
                Ok(me.report(info, &design))
            })
            .await?;
            self.send(info);
            return Ok(());
        }
        let d = self.known_dir(id)?;
        if d.is_discarding() {
            return Err(OpError::new(format!(
                "Body search {id} was being discarded when that stopped with an error. Discard it again."
            )));
        }
        let info = blocking(move || {
            let meta = record_evolving(&d, on)?;
            Ok(me.report(meta.info, &meta.design))
        })
        .await?;
        self.send(info);
        Ok(())
    }

    /// `PUT /searches/{id}/config`: the settings search `id` and the
    /// training of its bodies go on with (see "Changing the settings" in
    /// `tobor_model::protocol`), checked against the record
    /// (`tobor_train::check_config_change`, `validate_body_search`) and
    /// `library` (something to practise on). A running or paused search
    /// gets them through its thread, which hands them to the search between
    /// generations (the search decides when they take hold) and writes the
    /// record; a stopped one has them written at once, the record first,
    /// then `state.json` (and the record of every body that takes them
    /// now). Either way `SearchUpdate` goes out. Returns the search as it
    /// now is, reporting the new settings.
    pub async fn set_settings(
        self: &Arc<Self>,
        id: &str,
        new: SearchSettings,
        library: Vec<CourseSpec>,
    ) -> Result<SearchDetail, SettingsError> {
        let _l = self.runs.lifecycle().await;
        let d = self.known_dir(id).map_err(SettingsError::Unknown)?;
        if d.is_discarding() {
            return Err(SettingsError::Discarding(OpError::new(format!(
                "Body search {id} was being discarded when that stopped with an error. Discard it again."
            ))));
        }
        let me = self.clone();
        let id = id.to_string();
        tokio::task::spawn_blocking(move || -> Result<SearchDetail, SettingsError> {
            let refused = |e: OpError| SettingsError::Refused(e);
            let meta = d.read_meta().map_err(|e| refused(e.into()))?;
            tobor_train::check_config_change(&meta.config, &new.train).map_err(|e| refused(train_error(e)))?;
            let issues = validate_body_search(&new.search, &new.train);
            if has_errors(&issues) {
                return Err(refused(OpError {
                    message: "The body search's settings are not valid.".into(),
                    issues: issues.into_iter().filter(|i| i.severity == Severity::Error).collect(),
                }));
            }
            tobor_train::check_practice_courses(&new.train, &library).map_err(|e| refused(train_error(e)))?;
            let handed = {
                let _g = lock(&me.evolve);
                match lock(&me.active).as_ref().filter(|a| a.shared.id == id) {
                    Some(a) => {
                        *lock(&a.shared.settings) = new.clone();
                        let _ = a.cmd.send(Cmd::Settings);
                        true
                    }
                    None => false,
                }
            };
            if !handed {
                record_settings(&me.runs, &d, &new, library).map_err(refused)?;
            }
            let detail = me
                .detail(&id)
                .map_err(|e| refused(e.into()))?
                .ok_or_else(|| SettingsError::Unknown(OpError::new(format!("No body search with id \"{id}\"."))))?;
            me.send(detail.info.clone());
            Ok(detail)
        })
        .await
        .unwrap_or_else(|e| Err(SettingsError::Refused(OpError::new(format!("Internal error: {e}")))))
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

    /// Discard: deletes a stopped search and the runs of its changed bodies
    /// (adopted copies are ordinary runs and stay); body 0's run stays as an
    /// ordinary run, the robot's brain, and is published. `Ok(false)` if
    /// unknown.
    pub async fn delete(&self, id: &str) -> Result<bool, OpError> {
        let _l = self.runs.lifecycle().await;
        if self.is_active(id) {
            return Err(OpError::new(format!(
                "Body search {id} is running or paused; stop it before you Discard it."
            )));
        }
        let d = self.dir(id);
        if !check_id(id) || !d.dir.is_dir() {
            return Ok(false);
        }
        let runs = self.runs.clone();
        let id = id.to_string();
        blocking(move || discard(&runs, &d, &id).map_err(OpError::from)).await?;
        Ok(true)
    }

    /// Reset of run `run_id` (`DELETE /runs/{id}`): an ordinary run is
    /// deleted as [`RunManager::delete`] does; body 0's run of a search is
    /// deleted with the whole search and every body's run (refused while the
    /// search is active); a changed body's run is refused. `Ok(false)` if
    /// unknown.
    pub async fn reset_brain(&self, run_id: &str) -> Result<bool, OpError> {
        let _l = self.runs.lifecycle().await;
        let rd = RunDir::new(&self.runs.runs_dir, run_id);
        let search = if check_id(run_id) {
            rd.read_meta().ok().and_then(|m| m.summary.search)
        } else {
            None
        };
        let Some(r) = search.filter(|r| r.body == 0 && check_id(&r.search) && self.dir(&r.search).exists()) else {
            return self.runs.delete_locked(run_id).await;
        };
        if self.is_active(&r.search) {
            return Err(OpError::new(format!(
                "This brain is training in body search {}; stop the body search before you Reset the brain.",
                r.search
            )));
        }
        let d = self.dir(&r.search);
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

    /// Deletes stored search `id` and every body's run, body 0's (the
    /// robot's brain) included; the caller holds the lifecycle lock and has
    /// checked it is not active (blocking).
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

    /// Adopts changed body `variant` of search `id` ("Save as", see
    /// `AdoptResponse`): works while the search runs (its body's newest
    /// checkpoint) and after. Body 0 is refused: it is the robot itself, and
    /// its brain is the robot's brain already.
    pub async fn adopt(&self, id: &str, variant: u32, name: String) -> Result<AdoptResponse, OpError> {
        let d = self.known_dir(id)?;
        if variant == 0 {
            return Err(OpError::new(
                "Body 0 is the starting design: it is the robot itself, and its brain is the robot's brain already. Save as is for a changed body.",
            ));
        }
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
            let config_changes: Vec<u32> =
                src_meta.config_changes.iter().copied().filter(|g| *g <= generation).collect();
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
                settings_changes: config_changes.len() as u32,
            };
            let mut new_meta = RunMeta {
                summary: summary.clone(),
                config: src_meta.config.clone(),
                robot: robot.clone(),
                layout: src_meta.layout.clone(),
                config_changes,
                last_eval: src_meta.last_eval.map(|g| g.min(generation)),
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
            Ok((robot, new_meta.summary))
        })
        .await?;
        Ok(AdoptResponse { robot, run })
    }
}

/// Writes `evolving` for a search no thread runs: the record first (its
/// value is the one a resume uses), then `state.json`; each only if it
/// differs. Returns the record (blocking).
pub(crate) fn record_evolving(d: &SearchDir, on: bool) -> io::Result<SearchMeta> {
    let mut meta = d.read_meta()?;
    if meta.info.evolving != on {
        meta.info.evolving = on;
        d.write_meta(&meta)?;
    }
    let mut state = d.read_state()?;
    if state.summary().evolving != on {
        state.set_evolving(on);
        d.write_state(&state)?;
    }
    Ok(meta)
}

/// Writes new settings for a search no thread runs (blocking): the record
/// first (its settings are the ones a resume uses), then `state.json` with
/// the settings handed to the search (`Search::set_settings`: at once when
/// no living body has trained in the round in progress, otherwise they
/// wait there), then the record of every body that took them. Refused,
/// with nothing written, when a living body refuses them. A state that
/// cannot be restored with `library` keeps what it has: the record's
/// settings take hold when it is resumed.
pub(crate) fn record_settings(
    runs: &RunManager,
    d: &SearchDir,
    new: &SearchSettings,
    library: Vec<CourseSpec>,
) -> Result<(), OpError> {
    let mut meta = d.read_meta()?;
    let restored = match d.read_state() {
        Ok(state) => match Search::restore(state, library, DEFAULT_MUTATE) {
            Ok(mut s) => {
                s.set_evolving(meta.info.evolving);
                s.set_settings(new.clone()).map_err(train_error)?;
                Some(s)
            }
            Err(e) => {
                eprintln!(
                    "tobor-server: body search {}: its saved state cannot be opened now ({e}); its new settings are recorded and take hold when it is resumed",
                    meta.info.id
                );
                None
            }
        },
        Err(e) if e.kind() == io::ErrorKind::NotFound => None,
        Err(e) => return Err(e.into()),
    };
    if meta.config != new.train || meta.search != new.search {
        meta.config = new.train.clone();
        meta.search = new.search.clone();
        d.write_meta(&meta)?;
    }
    if let Some(s) = restored {
        d.write_state(&s.checkpoint())?;
        hand_to_runs(runs, &meta, &s, &s.living());
    }
    Ok(())
}

/// A resume or a revert: the record's settings win over those of the
/// restored search `s` (`Search::set_settings` decides when they take
/// hold). The caller hands them to the bodies' runs ([`hand_to_runs`]).
fn take_recorded_settings(meta: &SearchMeta, s: &mut Search) -> Result<(), OpError> {
    let want = SearchSettings {
        train: meta.config.clone(),
        search: meta.search.clone(),
    };
    if s.settings() != want {
        s.set_settings(want).map_err(train_error)?;
    }
    Ok(())
}

/// For each body of `variants` that lives in `s` and trains with other
/// settings than its run's record says: the record takes them, and
/// `RunDetail::config_changes` the body's generation (blocking; failures
/// are logged). A running search's thread does this itself for the body it
/// has entered.
pub(crate) fn hand_to_runs(runs: &RunManager, meta: &SearchMeta, s: &Search, variants: &[u32]) {
    for &v in variants {
        let (Some(t), Some(run)) = (s.trainer(v), meta.run_of(v).filter(|r| check_id(r))) else {
            continue;
        };
        let rd = RunDir::new(&runs.runs_dir, run);
        match rd.read_meta() {
            Ok(mut m) if m.config != *t.config() => {
                m.config = t.config().clone();
                m.record_change(t.generation());
                let summary = m.summary.clone();
                runs.publish(&rd, &mut m, summary);
            }
            Ok(_) => {}
            Err(e) => eprintln!("tobor-server: body search {}: cannot read run {run}: {e}", meta.info.id),
        }
    }
}

/// Why [`SearchManager::revert`] refused.
#[derive(Debug)]
pub enum RevertError {
    /// No such search, or no such body in it.
    Unknown(OpError),
    /// The search is running or paused.
    Active(OpError),
    /// Anything else: a body that cannot be reverted to (the engine's
    /// reason), or storage.
    Refused(OpError),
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

/// Start-up for one search folder (see [`SearchManager::open`]).
fn open_one(runs: &RunManager, d: &SearchDir, id: &str) -> io::Result<()> {
    if d.is_discarding() {
        eprintln!("tobor-server: body search {id}: finishing a Discard that was cut short");
        return discard(runs, d, id);
    }
    if !d.exists() {
        // No record but a folder: a start cut short before its record was
        // written, or a deletion cut short while removing the folder.
        eprintln!("tobor-server: body search {id}: removing what a start or deletion that was cut short left");
        return clear_unrecorded(runs, d, id, None);
    }
    restore_body0_ref(runs, d)?;
    recover(runs, d)?;
    clear_removed(runs, d)?;
    relist_bodies(runs, d)
}

/// Start-up: a record without the Discard marker whose body 0 run exists
/// and has no search reference (any state not made by these operations).
/// The record lists that run as body 0, so the reference is put back;
/// nothing is deleted. A run that names another search is left alone
/// (blocking).
fn restore_body0_ref(runs: &RunManager, d: &SearchDir) -> io::Result<()> {
    let meta = d.read_meta()?;
    let Some(run) = meta.run_of(0).filter(|r| check_id(r)) else {
        return Ok(());
    };
    let rd = RunDir::new(&runs.runs_dir, run);
    let Ok(mut m) = rd.read_meta() else { return Ok(()) };
    let mine = SearchRef {
        search: meta.info.id.clone(),
        body: 0,
    };
    match &m.summary.search {
        Some(r) if *r == mine => Ok(()),
        Some(r) => {
            eprintln!(
                "tobor-server: body search {}: its body 0 run {run} names body {} of body search {}; both are left as they are",
                meta.info.id, r.body, r.search
            );
            Ok(())
        }
        None => {
            eprintln!(
                "tobor-server: body search {}: run {run}, its body 0, had lost its reference to the search; it is put back",
                meta.info.id
            );
            m.summary.search = Some(mine);
            rd.write_meta(&m)
        }
    }
}

/// Discard (blocking): the marker first, then body 0's run is made ordinary
/// (published), then the changed bodies' runs go, then the folder (the
/// marker with it). Each step can be repeated, so start-up finishes a
/// Discard cut short by running it again where the marker is. A failure
/// before body 0's run changed removes the marker again: the search is then
/// as it was.
fn discard(runs: &RunManager, d: &SearchDir, id: &str) -> io::Result<()> {
    let meta = match d.read_meta() {
        Ok(m) => m,
        // Cut short while removing the folder (its record goes first).
        Err(e) if e.kind() == io::ErrorKind::NotFound && d.is_discarding() => return clear_unrecorded(runs, d, id, None),
        Err(e) => return Err(e),
    };
    d.mark_discarding()?;
    let body0 = meta.run_of(0).map(str::to_owned);
    if let Some(run) = body0.as_deref().filter(|r| check_id(r)) {
        let rd = RunDir::new(&runs.runs_dir, run);
        if let Ok(mut m) = rd.read_meta()
            && m.summary.search.as_ref().is_some_and(|r| r.search == id)
        {
            let mut summary = m.summary.clone();
            summary.search = None;
            summary.status = RunStatus::Stopped;
            runs.publish(&rd, &mut m, summary);
            // `publish` only logs a failed write; the discard must not go on.
            if rd.read_meta().map_or(true, |m| m.summary.search.is_some()) {
                d.unmark_discarding()?;
                return Err(io::Error::other(format!("cannot make run {run} an ordinary run")));
            }
        }
    }
    for b in meta.bodies.iter().filter(|b| Some(&b.run_id) != body0.as_ref()) {
        let rd = RunDir::new(&runs.runs_dir, &b.run_id);
        if check_id(&b.run_id) && rd.dir.is_dir() {
            rd.delete()?;
        }
    }
    d.delete()
}

/// A search folder without a record (blocking): every run that names search
/// `id` goes, except a body 0 run, which becomes ordinary again (and
/// `keep`, the brain of a start being undone, which is made ordinary too);
/// then the folder. The folder existing is the evidence that these runs
/// belong to a start or a deletion that did not finish.
fn clear_unrecorded(runs: &RunManager, d: &SearchDir, id: &str, keep: Option<&str>) -> io::Result<()> {
    for entry in std::fs::read_dir(&runs.runs_dir)? {
        let entry = entry?;
        let Some(run) = entry.file_name().to_str().map(str::to_owned) else {
            continue;
        };
        if !check_id(&run) || !entry.path().is_dir() {
            continue;
        }
        let rd = RunDir::new(&runs.runs_dir, &run);
        let Ok(mut m) = rd.read_meta() else { continue };
        let Some(r) = m.summary.search.clone().filter(|r| r.search == id) else {
            continue;
        };
        if r.body == 0 || Some(run.as_str()) == keep {
            eprintln!("tobor-server: run {run} was body 0 of body search {id}, which was never recorded: it is an ordinary run again");
            m.summary.search = None;
            m.summary.status = RunStatus::Stopped;
            rd.write_meta(&m)?;
            runs.announce(&m);
        } else {
            rd.delete()?;
        }
    }
    if d.dir.is_dir() {
        d.delete()?;
    }
    Ok(())
}

/// A start that failed while the server runs: its record was not written
/// (it is written last), so this is the start-up repair of a folder without
/// a record, done at once (blocking).
fn undo_start(runs: &RunManager, d: &SearchDir, id: &str, brain: Option<&str>) -> io::Result<()> {
    clear_unrecorded(runs, d, id, brain)
}

/// Start-up: runs that name a search with no folder (see
/// [`SearchManager::open`]). Body 0's run becomes ordinary; a changed
/// body's run is left on disk (without the folder there is no evidence of
/// what happened to it) and counted in one log line (blocking).
fn clear_orphans(runs: &RunManager, searches_dir: &std::path::Path) -> io::Result<()> {
    let mut left = 0;
    for entry in std::fs::read_dir(&runs.runs_dir)? {
        let entry = entry?;
        let Some(id) = entry.file_name().to_str().map(str::to_owned) else {
            continue;
        };
        if !check_id(&id) || !entry.path().is_dir() {
            continue;
        }
        let rd = RunDir::new(&runs.runs_dir, &id);
        let Ok(mut m) = rd.read_meta() else { continue };
        let Some(r) = m.summary.search.clone() else { continue };
        if check_id(&r.search) && SearchDir::new(searches_dir, &r.search).dir.exists() {
            continue;
        }
        if r.body == 0 {
            eprintln!(
                "tobor-server: run {id} was body 0 of body search {}, which no longer exists: it is an ordinary run again",
                r.search
            );
            m.summary.search = None;
            m.summary.status = RunStatus::Stopped;
            rd.write_meta(&m)?;
        } else {
            left += 1;
        }
    }
    if left > 0 {
        eprintln!(
            "tobor-server: {left} run(s) of changed bodies name body searches whose folders are missing; they are left on disk as they are"
        );
    }
    Ok(())
}

/// Start-up (and a search whose thread failed): bodies `state.json` knows whose runs exist and name this
/// search, but which the record does not list (the process died between
/// writing `state.json` and `search.json` at the end of a round), are put
/// back into the record, so they are shown, can be saved and are deleted
/// with the search (blocking).
pub(crate) fn relist_bodies(runs: &RunManager, d: &SearchDir) -> io::Result<()> {
    let mut meta = d.read_meta()?;
    let state = match d.read_state() {
        Ok(s) => s,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(e),
    };
    let mut added = Vec::new();
    for r in state.robots() {
        // A removed body (a revert) has no run and is not listed.
        let removed = state.summary().variants.get(r.variant as usize).is_some_and(|v| v.removed);
        if removed || meta.run_of(r.variant).is_some() {
            continue;
        }
        // A changed body's run is made under this id (`Search` names its
        // trainers so); only body 0's may have another, and it is always
        // recorded from the start.
        let run_id = body_run_id(&meta.info.id, r.variant);
        let named = check_id(&run_id)
            && RunDir::new(&runs.runs_dir, &run_id).read_meta().is_ok_and(|m| {
                m.summary.search
                    == Some(SearchRef {
                        search: meta.info.id.clone(),
                        body: r.variant,
                    })
            });
        if named {
            added.push(BodyRun {
                variant: r.variant,
                run_id,
            });
        } else if state.body(r.variant).is_some() {
            eprintln!(
                "tobor-server: body search {}: body {} has no run of its own",
                meta.info.id, r.variant
            );
        }
    }
    if added.is_empty() {
        return Ok(());
    }
    eprintln!(
        "tobor-server: body search {}: listing bodies {:?} again (their runs were made but not recorded)",
        meta.info.id,
        added.iter().map(|b| b.variant).collect::<Vec<_>>()
    );
    meta.bodies.extend(added);
    meta.bodies.sort_by_key(|b| b.variant);
    fill_info(&mut meta.info, state.summary());
    d.write_meta(&meta)
}

/// The end of a revert, and start-up (a revert cut short, see the module
/// docs): bodies `state.json` marks removed leave the record (with `info`
/// brought up to date), then their runs are deleted. Only a run that names
/// the removed body of this search is deleted: `state.json` saying the
/// body is removed is the evidence, and ids are never reused. A run that
/// names anything else is left as it is and logged. Body 0 is never
/// removed; a state that says otherwise is logged and its run kept
/// (blocking).
pub(crate) fn clear_removed(runs: &RunManager, d: &SearchDir) -> io::Result<()> {
    let mut meta = match d.read_meta() {
        Ok(m) => m,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(e),
    };
    let state = match d.read_state() {
        Ok(s) => s,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(e),
    };
    let summary = state.summary();
    if !summary.variants.iter().any(|v| v.removed || v.restored.is_some()) {
        return Ok(());
    }
    let id = meta.info.id.clone();
    let removed: Vec<u32> = summary.variants.iter().filter(|v| v.removed).map(|v| v.id).collect();
    if removed.contains(&0) {
        eprintln!("tobor-server: body search {id}: its state says body 0 was removed; its run is kept");
    }
    let removed: Vec<u32> = removed.into_iter().filter(|v| *v != 0).collect();
    // Where each removed body's run may be: its record entry, and the id a
    // changed body's run is made under.
    let mut places: Vec<(u32, String)> = Vec::new();
    for &v in &removed {
        let usual = body_run_id(&id, v);
        if let Some(r) = meta.run_of(v).filter(|r| *r != usual) {
            places.push((v, r.to_string()));
        }
        places.push((v, usual));
    }
    // The record first: it never lists a body whose run is gone.
    let mut new = meta.clone();
    new.bodies.retain(|b| !removed.contains(&b.variant));
    fill_info(&mut new.info, summary);
    if new != meta {
        d.write_meta(&new)?;
        meta = new;
    }
    for (v, run) in places {
        let rd = RunDir::new(&runs.runs_dir, &run);
        if !check_id(&run) || !rd.dir.is_dir() {
            continue;
        }
        let mine = SearchRef {
            search: meta.info.id.clone(),
            body: v,
        };
        match rd.read_meta() {
            Ok(m) if m.summary.search.as_ref() == Some(&mine) => {
                eprintln!("tobor-server: body search {id}: deleting run {run} of removed body {v}");
                rd.delete()?;
            }
            _ => eprintln!(
                "tobor-server: body search {id}: run {run} was body {v}'s, which was removed, but does not name it; it is left as it is"
            ),
        }
    }
    Ok(())
}

/// Start-up, and a search whose thread failed: a search whose record does
/// not say `Stopped` was interrupted. Roll it back to `state.json`: every
/// living body's run goes back to the generation the state holds for it
/// (history cut, later checkpoints removed, the state's checkpoint written
/// if missing), bodies made after the state was saved are removed, and the
/// search is marked stopped.
pub(crate) fn recover(runs: &RunManager, d: &SearchDir) -> io::Result<()> {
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
                m.truncate_last_eval(g);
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

/// Deletes a search with every body's run (blocking): the changed bodies,
/// the folder, then body 0's run (see the module docs for why last).
fn remove_search(runs_dir: &std::path::Path, d: &SearchDir) -> io::Result<()> {
    let body0 = match d.read_meta() {
        Ok(meta) => {
            for b in meta.bodies.iter().filter(|b| b.variant != 0) {
                let rd = RunDir::new(runs_dir, &b.run_id);
                if check_id(&b.run_id) && rd.dir.is_dir() {
                    rd.delete()?;
                }
            }
            meta.run_of(0).map(str::to_owned)
        }
        Err(_) => None,
    };
    d.delete()?;
    if let Some(run) = body0.filter(|r| check_id(r)) {
        let rd = RunDir::new(runs_dir, &run);
        if rd.dir.is_dir() {
            rd.delete()?;
        }
    }
    Ok(())
}

/// True if the library still holds the design unchanged.
pub fn design_current(library: &Library, design: &RobotSpec) -> bool {
    matches!(library.robots.get(&design.id), Ok(Some(r)) if same_body(&r, design))
}
