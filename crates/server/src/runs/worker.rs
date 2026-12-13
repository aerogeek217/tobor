//! The training thread of the active run.
//!
//! Order of effects for every event: write to disk, update the shared
//! summary, then broadcast. So anything a client has been told about is
//! already visible through `GET /api/runs/{id}`.

use super::storage::{HistoryEntry, RunDir, RunMeta};
use super::{Cmd, LiveChampion, RunManager, Shared, lock};
use crate::state::Broadcast;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::Ordering;
use std::sync::mpsc as std_mpsc;
use std::sync::Arc;
use tobor_model::{EvalStats, RunStatus, ServerMsg};
use tobor_train::Trainer;
use tokio::sync::{broadcast, oneshot};

pub(super) struct Ctx {
    pub trainer: Trainer,
    pub dir: RunDir,
    pub meta: RunMeta,
    pub shared: Arc<Shared>,
    pub cmd: std_mpsc::Receiver<Cmd>,
    pub manager: Arc<RunManager>,
    pub broadcast: broadcast::Sender<Broadcast>,
    /// A new run: evaluate and checkpoint generation 0 first.
    pub fresh: bool,
}

struct Worker {
    trainer: Trainer,
    dir: RunDir,
    meta: RunMeta,
    shared: Arc<Shared>,
    manager: Arc<RunManager>,
    broadcast: broadcast::Sender<Broadcast>,
}

pub(super) fn run(ctx: Ctx) {
    let Ctx {
        trainer,
        dir,
        meta,
        shared,
        cmd,
        manager,
        broadcast,
        fresh,
    } = ctx;
    let id = shared.id.clone();
    let mut w = Worker {
        trainer,
        dir,
        meta,
        shared: shared.clone(),
        manager: manager.clone(),
        broadcast: broadcast.clone(),
    };
    let outcome = catch_unwind(AssertUnwindSafe(|| w.main(&cmd, fresh)));
    let reply = match outcome {
        Ok(reply) => reply,
        Err(_) => {
            eprintln!("tobor-server: training run {id} crashed");
            w.set_status(RunStatus::Stopped);
            let _ = broadcast.send(Broadcast::Msg(Arc::new(ServerMsg::Error {
                message: format!("Training run {id} crashed and was stopped."),
                request_id: None,
                issues: Vec::new(),
            })));
            None
        }
    };
    manager.clear_active(&id);
    if let Some(r) = reply {
        let _ = r.send(());
    }
}

impl Worker {
    fn send(&self, msg: ServerMsg) {
        let _ = self.broadcast.send(Broadcast::Msg(Arc::new(msg)));
    }

    fn log_err<T>(&self, what: &str, r: std::io::Result<T>) {
        if let Err(e) = r {
            eprintln!("tobor-server: run {}: cannot {what}: {e}", self.shared.id);
        }
    }

    /// Persists the summary and broadcasts `RunUpdate` (with
    /// `robot_current` computed now).
    fn run_update(&mut self) {
        self.meta.summary = self.manager.report(self.shared.summary(), &self.meta.robot);
        // The record holds the newest settings asked for, also before the
        // trainer has taken them.
        self.meta.config = lock(&self.shared.config).clone();
        let r = self.dir.write_meta(&self.meta);
        self.log_err("write run.json", r);
        self.send(ServerMsg::RunUpdate {
            run: self.meta.summary.clone(),
        });
    }

    fn set_status(&mut self, status: RunStatus) {
        lock(&self.shared.summary).status = status;
        self.run_update();
    }

    fn publish_champion(&self) {
        let c = LiveChampion {
            brain: self.trainer.champion(),
            sigma: self.trainer.sigma(),
            generation: self.trainer.generation(),
            body_values: self.trainer.champion_body_values(),
            body: self.trainer.champion_body(),
            body_step: self.trainer.checkpoint_body_step(),
            nudges: self.trainer.nudges(),
            reference_scale: self.trainer.reference_scale(),
            config: self.trainer.config().clone(),
        };
        *lock(&self.shared.champion) = Some(Arc::new(c));
    }

    /// Evaluates the champion. With `cancellable` it is given up when a
    /// command comes: false then, nothing is recorded and the evaluation is
    /// owed (`RunMeta::eval_owed`). The record's `last_eval` reaches disk
    /// with the next `run_update`.
    fn evaluate(&mut self, cancellable: bool) -> bool {
        let e: EvalStats = if cancellable {
            match self.trainer.evaluate_until(&self.shared.cancel) {
                Some(e) => e,
                None => return false,
            }
        } else {
            self.trainer.evaluate()
        };
        let r = self.dir.append(&HistoryEntry::Eval(e.clone()));
        self.log_err("append history", r);
        self.meta.last_eval = Some(e.generation);
        {
            let mut s = lock(&self.shared.summary);
            s.validation_completion = Some(e.headline_completion());
            s.test_completion = e.test.map(|t| t.completion);
            if let Some(b) = &e.benchmark {
                s.benchmark = Some(b.completion);
            }
        }
        self.send(ServerMsg::Eval { stats: e });
        true
    }

    fn checkpoint(&mut self) {
        let cp = self.trainer.checkpoint();
        let r = self.dir.write_checkpoint(&cp);
        let ok = r.is_ok();
        self.log_err("write checkpoint", r);
        if ok {
            lock(&self.shared.summary).last_checkpoint = Some(cp.generation());
        }
    }

    fn sync_progress(&self) {
        let mut s = lock(&self.shared.summary);
        s.generation = self.trainer.generation();
        s.elapsed_secs = self.trainer.elapsed_secs();
        s.difficulty = self.trainer.difficulty();
    }

    /// Runs until stopped; returns the stop request's reply channel.
    fn main(&mut self, cmd: &std_mpsc::Receiver<Cmd>, fresh: bool) -> Option<oneshot::Sender<()>> {
        self.publish_champion();
        self.sync_progress();
        // Creation (fresh) or status change to Running (resume).
        self.run_update();
        if fresh {
            self.evaluate(false);
            self.checkpoint();
            self.run_update();
        }

        let mut paused = false;
        loop {
            // Commands; while paused, block here (no CPU use).
            loop {
                let c = if paused {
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
                    Cmd::Pause if !paused => {
                        paused = true;
                        self.sync_progress();
                        self.set_status(RunStatus::Paused);
                    }
                    Cmd::Unpause if paused => {
                        paused = false;
                        self.set_status(RunStatus::Running);
                    }
                    Cmd::Pause | Cmd::Unpause => {}
                    Cmd::Library(courses) => self.trainer.set_library(courses),
                    Cmd::Config(config) => self.take_config(*config),
                    Cmd::Stop(reply) => return self.finish(Some(reply)),
                }
            }

            self.shared.cancel.store(false, Ordering::SeqCst);
            // An evaluation given up for a command comes first.
            let g = self.trainer.generation();
            if self.meta.eval_owed(g, self.trainer.config().eval_every) {
                if !self.evaluate(true) {
                    continue;
                }
                self.run_update();
            }
            let Some(stats) = self.trainer.step(&self.shared.cancel) else {
                // Abandoned for a command; the trainer is unchanged.
                continue;
            };
            let r = self.dir.append(&HistoryEntry::Gen(stats.clone()));
            self.log_err("append history", r);
            self.sync_progress();
            lock(&self.shared.summary).champion_completion = Some(stats.champion_completion);
            self.publish_champion();
            self.send(ServerMsg::Gen { stats });

            let g = self.trainer.generation();
            let eval_every = self.trainer.config().eval_every.max(1);
            let checkpoint_every = self.trainer.config().checkpoint_every.max(1);
            let mut changed = false;
            if g.is_multiple_of(eval_every) && self.evaluate(true) {
                changed = true;
            }
            if g.is_multiple_of(checkpoint_every) {
                self.checkpoint();
                changed = true;
            }
            if changed {
                self.run_update();
            }
        }
    }

    /// New settings from `PUT /runs/{id}/config`, between generations: the
    /// trainer takes them and the record says where. Should the trainer
    /// refuse them (a course they practise left the library since they
    /// were checked), it goes on with the settings it has, the record says
    /// those again, and an error goes out.
    fn take_config(&mut self, config: tobor_model::TrainConfig) {
        if config == *self.trainer.config() {
            return;
        }
        match self.trainer.set_config(config) {
            Ok(()) => {
                self.meta.record_change(self.trainer.generation());
                lock(&self.shared.summary).settings_changes = self.meta.summary.settings_changes;
                self.publish_champion();
                self.run_update();
            }
            Err(e) => {
                // The record goes back to the settings in force, so it
                // says what the run trains with and it can be resumed.
                *lock(&self.shared.config) = self.trainer.config().clone();
                self.run_update();
                let e = super::train_error(e);
                eprintln!("tobor-server: run {}: cannot take the new settings: {}", self.shared.id, e.message);
                self.send(ServerMsg::Error {
                    message: format!("Run {} goes on with its settings as they were: {}", self.shared.id, e.message),
                    request_id: None,
                    issues: e.issues,
                });
            }
        }
    }

    /// Final checkpoint of the exact current state, status `Stopped`.
    fn finish(&mut self, reply: Option<oneshot::Sender<()>>) -> Option<oneshot::Sender<()>> {
        self.sync_progress();
        self.checkpoint();
        self.set_status(RunStatus::Stopped);
        reply
    }
}
