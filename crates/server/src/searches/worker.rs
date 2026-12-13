//! The thread of the active body search. It trains one body one generation
//! at a time (`Search::next_training` / `trainer_mut`), with the order of
//! effects of `runs/worker.rs`: write to disk, update the shared summary,
//! then broadcast.

use super::storage::{BodyRun, SearchDir, SearchMeta};
use super::{Cmd, SearchManager, SearchShared, create_body_run, fill_info, hand_to_runs, recover, relist_bodies};
use crate::runs::storage::{HistoryEntry, RunDir, RunMeta};
use crate::runs::{LiveChampion, RunManager, Shared, lock};
use crate::state::Broadcast;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc as std_mpsc;
use std::sync::{Arc, Mutex};
use tobor_model::{EvalStats, RunStatus, ServerMsg};
use tobor_train::search::Search;
use tokio::sync::oneshot;

pub(super) struct Ctx {
    pub search: Search,
    pub dir: SearchDir,
    pub meta: SearchMeta,
    pub shared: Arc<SearchShared>,
    pub cmd: std_mpsc::Receiver<Cmd>,
    pub manager: Arc<SearchManager>,
    pub runs: Arc<RunManager>,
}

/// The body being trained: its run as the active run.
struct Body {
    variant: u32,
    dir: RunDir,
    meta: RunMeta,
    shared: Arc<Shared>,
}

struct Worker {
    search: Search,
    dir: SearchDir,
    meta: SearchMeta,
    shared: Arc<SearchShared>,
    manager: Arc<SearchManager>,
    runs: Arc<RunManager>,
    body: Option<Body>,
    paused: bool,
    /// Bodies that owe an evaluation (one given up for a command), made
    /// before anything else trains and before a round's comparison.
    owed: Vec<u32>,
}

pub(super) fn run(ctx: Ctx) {
    let Ctx {
        search,
        dir,
        meta,
        shared,
        cmd,
        manager,
        runs,
    } = ctx;
    let id = shared.id.clone();
    let mut w = Worker {
        search,
        dir,
        meta,
        shared: shared.clone(),
        manager: manager.clone(),
        runs: runs.clone(),
        body: None,
        paused: false,
        owed: Vec::new(),
    };
    let outcome = catch_unwind(AssertUnwindSafe(|| w.main(&cmd)));
    let crashed = outcome.is_err();
    let reply = match outcome {
        Ok(r) => r,
        Err(_) => {
            eprintln!("tobor-server: body search {id} crashed");
            w.crashed();
            let _ = manager.broadcast.send(Broadcast::Msg(Arc::new(ServerMsg::Error {
                message: format!("Body search {id} crashed and was stopped."),
                request_id: None,
                issues: Vec::new(),
            })));
            None
        }
    };
    {
        // The last value of `evolving` set while this thread ran is
        // written before the search stops being active (see
        // `SearchManager::set_evolving`).
        // `w.meta` is the record as this thread last wrote it, so files are
        // touched only for a value set after that.
        let _g = lock(&manager.evolve);
        let on = lock(&shared.info).evolving;
        if on != w.meta.info.evolving
            && let Err(e) = super::record_evolving(&w.dir, on)
        {
            eprintln!("tobor-server: body search {id}: cannot write whether it changes its bodies: {e}");
        }
        // The same for the settings: handed to the search and saved, or
        // after a crash recorded for the next resume.
        let want = lock(&shared.settings).clone();
        if want.train != w.meta.config || want.search != w.meta.search {
            if !crashed {
                w.sync_settings();
                w.save_state();
            }
            let r = w.dir.read_meta().and_then(|mut m| {
                m.config = want.train;
                m.search = want.search;
                w.dir.write_meta(&m)
            });
            if let Err(e) = r {
                eprintln!("tobor-server: body search {id}: cannot write its new settings: {e}");
            }
        }
        manager.clear_active(&id);
    }
    runs.set_search(None);
    if let Some(r) = reply {
        let _ = r.send(());
    }
}

impl Worker {
    fn log_err<T>(&self, what: &str, r: std::io::Result<T>) {
        if let Err(e) = r {
            eprintln!("tobor-server: body search {}: cannot {what}: {e}", self.shared.id);
        }
    }

    /// Writes `search.json` and broadcasts `SearchUpdate`.
    fn update(&mut self) {
        let info = lock(&self.shared.info).clone();
        self.meta.info = self.manager.report(info, &self.meta.design);
        // The record holds the newest settings asked for, also while they
        // wait for the end of a round.
        let want = lock(&self.shared.settings).clone();
        self.meta.config = want.train;
        self.meta.search = want.search;
        let r = self.dir.write_meta(&self.meta);
        self.log_err("write search.json", r);
        self.manager.send(self.meta.info.clone());
    }

    fn set_status(&mut self, status: RunStatus) {
        lock(&self.shared.info).status = status;
        self.update();
    }

    /// Hands the search the value of `evolving` the server holds for it.
    fn sync_evolving(&mut self) {
        let on = lock(&self.shared.info).evolving;
        self.search.set_evolving(on);
    }

    /// Hands the search the settings the server holds for it, if they are
    /// not the ones it goes on with already; the bodies that take them now
    /// have their runs' records written. Should the search refuse them (a
    /// course they practise left the library since they were checked), it
    /// goes on as it was, the server holds its settings again and an error
    /// goes out.
    fn sync_settings(&mut self) {
        let want = lock(&self.shared.settings).clone();
        if want == self.search.settings() {
            return;
        }
        match self.search.set_settings(want) {
            Ok(true) => self.hand_settings(&self.search.living()),
            Ok(false) => {}
            Err(e) => {
                *lock(&self.shared.settings) = self.search.settings();
                let e = crate::runs::train_error(e);
                eprintln!("tobor-server: body search {}: cannot take the new settings: {}", self.shared.id, e.message);
                let _ = self.manager.broadcast.send(Broadcast::Msg(Arc::new(ServerMsg::Error {
                    message: format!(
                        "Body search {} goes on with its settings as they were: {}",
                        self.shared.id, e.message
                    ),
                    request_id: None,
                    issues: e.issues,
                })));
            }
        }
    }

    /// The bodies of `variants` have taken new training settings: their
    /// runs' records say so (the body in training through its live record).
    fn hand_settings(&mut self, variants: &[u32]) {
        let entered = self.body.as_ref().map(|b| b.variant);
        if let Some(mut b) = self.body.take() {
            if variants.contains(&b.variant)
                && let Some(t) = self.search.trainer(b.variant)
                && b.meta.config != *t.config()
            {
                b.meta.config = t.config().clone();
                b.meta.record_change(t.generation());
                lock(&b.shared.summary).settings_changes = b.meta.summary.settings_changes;
                *lock(&b.shared.config) = t.config().clone();
                self.publish_body(&mut b);
            }
            self.body = Some(b);
        }
        let others: Vec<u32> = variants.iter().copied().filter(|v| Some(*v) != entered).collect();
        hand_to_runs(&self.runs, &self.meta, &self.search, &others);
    }

    fn save_state(&mut self) {
        self.sync_evolving();
        self.sync_settings();
        let r = self.dir.write_state(&self.search.checkpoint());
        self.log_err("write state.json", r);
    }

    /// Writes a body checkpoint of `variant`'s trainer as it is now.
    fn checkpoint_body(&self, b: &Body) {
        if let Some(t) = self.search.trainer(b.variant) {
            let r = b.dir.write_checkpoint(&t.checkpoint());
            if r.is_ok() {
                lock(&b.shared.summary).last_checkpoint = Some(t.generation());
            }
            self.log_err("write a body checkpoint", r);
        }
    }

    fn publish_body(&self, b: &mut Body) {
        let s = b.shared.summary();
        self.runs.publish(&b.dir, &mut b.meta, s);
    }

    /// Records an evaluation of `b`: its history, its summary, then the
    /// broadcast. Its record (with `last_eval`) is written by the next
    /// `publish_body`.
    fn record_eval(&self, b: &mut Body, e: EvalStats) {
        let r = b.dir.append(&HistoryEntry::Eval(e.clone()));
        self.log_err("append history", r);
        b.meta.last_eval = Some(e.generation);
        {
            let mut s = lock(&b.shared.summary);
            s.validation_completion = Some(e.headline_completion());
            s.test_completion = e.test.map(|t| t.completion);
            if let Some(b) = &e.benchmark {
                s.benchmark = Some(b.completion);
            }
        }
        let _ = self.manager.broadcast.send(Broadcast::Msg(Arc::new(ServerMsg::Eval { stats: e })));
    }

    fn publish_champion(&self, b: &Body) {
        let Some(t) = self.search.trainer(b.variant) else { return };
        let c = LiveChampion {
            brain: t.champion(),
            sigma: t.sigma(),
            generation: t.generation(),
            body_values: None,
            body: None,
            body_step: t.checkpoint_body_step(),
            nudges: t.nudges(),
            reference_scale: t.reference_scale(),
            config: t.config().clone(),
        };
        *lock(&b.shared.champion) = Some(Arc::new(c));
    }

    /// After a panic: the search in memory cannot be trusted, so it is
    /// rolled back on disk to its last consistent state (`state.json`)
    /// exactly as start-up recovers a search cut short by a crash (the
    /// bodies' histories cut back, later checkpoints removed), so a resume
    /// does not train those generations into the history twice. Then the
    /// search and its bodies are announced as stored.
    fn crashed(&mut self) {
        // Nothing of the live state is written: the body's run is rolled
        // back with the rest.
        self.body = None;
        self.runs.set_search_body(None);
        lock(&self.shared.info).training = None;
        if let Err(e) = recover(&self.runs, &self.dir).and_then(|()| relist_bodies(&self.runs, &self.dir)) {
            eprintln!("tobor-server: body search {}: cannot roll it back: {e}", self.shared.id);
            self.set_status(RunStatus::Stopped);
            return;
        }
        match self.dir.read_meta() {
            Ok(meta) => {
                {
                    // A value set since the record was written is kept.
                    let mut i = lock(&self.shared.info);
                    let on = i.evolving;
                    *i = meta.info.clone();
                    i.evolving = on;
                }
                for b in &meta.bodies {
                    if let Ok(m) = RunDir::new(&self.runs.runs_dir, &b.run_id).read_meta() {
                        self.runs.announce(&m);
                    }
                }
                self.manager.send(self.manager.report(meta.info, &meta.design));
            }
            Err(e) => eprintln!("tobor-server: body search {}: cannot read search.json: {e}", self.shared.id),
        }
    }

    /// Makes `variant`'s run the active run. The run is found through the
    /// search's record: body 0's run keeps the id of the brain it was.
    fn enter_body(&mut self, variant: u32) {
        let Some(run_id) = self.meta.run_of(variant).map(str::to_owned) else {
            eprintln!("tobor-server: body search {}: body {variant} has no run", self.shared.id);
            return;
        };
        let dir = RunDir::new(&self.runs.runs_dir, &run_id);
        let mut meta = match dir.read_meta() {
            Ok(m) => m,
            Err(e) => {
                eprintln!("tobor-server: body search {}: cannot read run {run_id}: {e}", self.shared.id);
                return;
            }
        };
        meta.summary.status = if self.paused { RunStatus::Paused } else { RunStatus::Running };
        let shared = Arc::new(Shared {
            id: run_id,
            robot: meta.robot.clone(),
            config: Mutex::new(meta.config.clone()),
            summary: Mutex::new(meta.summary.clone()),
            champion: Mutex::new(None),
            cancel: AtomicBool::new(false),
        });
        let mut b = Body {
            variant,
            dir,
            meta,
            shared: shared.clone(),
        };
        self.publish_champion(&b);
        self.runs.set_search_body(Some(shared));
        self.publish_body(&mut b);
        self.body = Some(b);
        lock(&self.shared.info).training = Some(variant);
        self.update();
    }

    /// The active body's run goes back to stopped (its training for the
    /// round is done, or the search stops).
    fn leave_body(&mut self) {
        if let Some(mut b) = self.body.take() {
            lock(&b.shared.summary).status = RunStatus::Stopped;
            self.runs.set_search_body(None);
            self.publish_body(&mut b);
            lock(&self.shared.info).training = None;
        }
    }

    fn set_body_status(&mut self, status: RunStatus) {
        if let Some(mut b) = self.body.take() {
            lock(&b.shared.summary).status = status;
            self.publish_body(&mut b);
            self.body = Some(b);
        }
    }

    /// The living bodies whose run records say they owe an evaluation (a
    /// search resumed after a Stop that gave one up).
    fn find_owed(&self) -> Vec<u32> {
        self.search
            .living()
            .into_iter()
            .filter(|&v| {
                let Some(t) = self.search.trainer(v) else { return false };
                let Some(run_id) = self.meta.run_of(v) else { return false };
                RunDir::new(&self.runs.runs_dir, run_id)
                    .read_meta()
                    .is_ok_and(|m| m.eval_owed(t.generation(), t.config().eval_every))
            })
            .collect()
    }

    /// Makes the evaluations owed, in order. False when one was given up
    /// for a command (it stays owed).
    fn make_owed(&mut self) -> bool {
        while let Some(&v) = self.owed.first() {
            if self.search.trainer(v).is_none() {
                self.owed.remove(0);
                continue;
            }
            if self.body.as_ref().map(|b| b.variant) != Some(v) {
                self.leave_body();
                self.enter_body(v);
            }
            let Some(b) = self.body.as_ref().filter(|b| b.variant == v) else {
                self.owed.remove(0);
                continue;
            };
            let t = self.search.trainer_mut(v).expect("living");
            if !b.meta.eval_owed(t.generation(), t.config().eval_every) {
                self.owed.remove(0);
                continue;
            }
            let Some(e) = t.evaluate_until(&self.shared.cancel) else { return false };
            let done = t.generation() >= self.search.round_target();
            let Some(mut b) = self.body.take() else { return false };
            self.record_eval(&mut b, e);
            self.publish_body(&mut b);
            self.body = Some(b);
            self.owed.remove(0);
            if done {
                // Its training for the round was done already.
                self.leave_body();
                self.update();
            }
        }
        true
    }

    fn main(&mut self, cmd: &std_mpsc::Receiver<Cmd>) -> Option<oneshot::Sender<()>> {
        self.update();
        self.owed = self.find_owed();
        loop {
            loop {
                let c = if self.paused {
                    match cmd.recv() {
                        Ok(c) => c,
                        Err(_) => return self.finish(None),
                    }
                } else {
                    match cmd.try_recv() {
                        Ok(c) => c,
                        Err(std_mpsc::TryRecvError::Empty) => break,
                        Err(std_mpsc::TryRecvError::Disconnected) => return self.finish(None),
                    }
                };
                match c {
                    Cmd::Pause if !self.paused => {
                        self.paused = true;
                        self.set_body_status(RunStatus::Paused);
                        self.set_status(RunStatus::Paused);
                    }
                    Cmd::Unpause if self.paused => {
                        self.paused = false;
                        self.set_body_status(RunStatus::Running);
                        self.set_status(RunStatus::Running);
                    }
                    Cmd::Pause | Cmd::Unpause => {}
                    Cmd::Library(courses) => self.search.set_library(courses),
                    Cmd::Evolve => {
                        self.sync_evolving();
                        self.update();
                    }
                    Cmd::Settings => {
                        self.sync_settings();
                        self.update();
                    }
                    Cmd::Stop(reply) => return self.finish(Some(reply)),
                }
            }
            if self.meta.stop_at_round.is_some_and(|n| self.search.summary().round >= n) {
                return self.finish(None);
            }
            self.shared.cancel.store(false, Ordering::SeqCst);
            if !self.make_owed() {
                continue;
            }
            match self.search.next_training() {
                Some((variant, target)) => {
                    if self.body.as_ref().map(|b| b.variant) != Some(variant) {
                        self.leave_body();
                        self.enter_body(variant);
                    }
                    let Some(t) = self.search.trainer_mut(variant) else { continue };
                    let Some(stats) = t.step(&self.shared.cancel) else { continue };
                    let g = t.generation();
                    let eval_every = t.config().eval_every.max(1);
                    let checkpoint_every = t.config().checkpoint_every.max(1);
                    let due = g.is_multiple_of(eval_every);
                    let eval = if due { t.evaluate_until(&self.shared.cancel) } else { None };
                    if due && eval.is_none() && !self.owed.contains(&variant) {
                        // Given up for a command: owed (see `make_owed`).
                        self.owed.push(variant);
                    }
                    let Some(mut b) = self.body.take() else { continue };
                    let r = b.dir.append(&HistoryEntry::Gen(stats.clone()));
                    self.log_err("append history", r);
                    {
                        let t = self.search.trainer(variant).expect("living");
                        let mut s = lock(&b.shared.summary);
                        s.generation = g;
                        s.elapsed_secs = t.elapsed_secs();
                        s.difficulty = t.difficulty();
                        s.champion_completion = Some(stats.champion_completion);
                    }
                    self.publish_champion(&b);
                    let _ = self.manager.broadcast.send(Broadcast::Msg(Arc::new(ServerMsg::Gen { stats })));
                    let mut changed = false;
                    if let Some(e) = eval {
                        self.record_eval(&mut b, e);
                        changed = true;
                    }
                    let done = g >= target;
                    if g.is_multiple_of(checkpoint_every) || done {
                        self.checkpoint_body(&b);
                        changed = true;
                    }
                    if changed {
                        self.publish_body(&mut b);
                    }
                    self.body = Some(b);
                    if done {
                        // This body's training for the round is done: a
                        // consistent point (its run has a checkpoint here).
                        self.leave_body();
                        self.save_state();
                        self.update();
                    }
                }
                None => {
                    // The values that hold now decide this round's retire
                    // and breed steps.
                    self.sync_evolving();
                    self.sync_settings();
                    // Given up for a command: made again once it is handled.
                    let Some(report) = self.search.finish_round_until(&self.shared.cancel) else { continue };
                    if let Some(why) = &report.settings_refused {
                        eprintln!(
                            "tobor-server: body search {}: its new settings wait another round: {why}",
                            self.shared.id
                        );
                    }
                    for v in &report.born {
                        let robot = self.search.robot(*v).expect("a new body has a robot").clone();
                        let t = self.search.trainer_mut(*v).expect("a new body has a trainer");
                        let run_id = t.run_id().to_string();
                        let r = create_body_run(&self.runs, &self.shared.id, *v, t, &robot);
                        self.log_err("create a body's run", r);
                        self.meta.bodies.push(BodyRun { variant: *v, run_id });
                    }
                    if report.settings_changed {
                        // Every body that lived on took the new training
                        // settings; the bodies just made were born with them.
                        let kept: Vec<u32> =
                            self.search.living().into_iter().filter(|v| !report.born.contains(v)).collect();
                        self.hand_settings(&kept);
                    }
                    self.save_state();
                    fill_info(&mut lock(&self.shared.info), self.search.summary());
                    self.update();
                }
            }
        }
    }

    /// Exact state kept, mid-round included: the body in training gets a
    /// checkpoint at its current generation, then the state is saved.
    fn finish(&mut self, reply: Option<oneshot::Sender<()>>) -> Option<oneshot::Sender<()>> {
        if let Some(b) = self.body.take() {
            self.checkpoint_body(&b);
            self.body = Some(b);
        }
        self.leave_body();
        self.save_state();
        self.set_status(RunStatus::Stopped);
        reply
    }
}
