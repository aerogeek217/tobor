//! On-disk layout of one training run, under `<data-dir>/runs/<run_id>/`:
//!
//! | file | content |
//! |---|---|
//! | `run.json` | [`RunMeta`]: summary, the newest settings asked for, robot snapshot, layout, where the settings changed (rewritten atomically on every `RunUpdate`) |
//! | `history.jsonl` | append-only: one `{"type":"gen",…GenStats}` or `{"type":"eval",…EvalStats}` per line |
//! | `checkpoints/gen-NNNNNN.json` | one `tobor_train::Checkpoint` per checkpointed generation |
//!
//! Checkpoints accumulate; [`RunDir::prune_checkpoints`] is the hook for a
//! future retention policy (it keeps everything today).

use crate::store::write_atomic;
use serde::{Deserialize, Serialize};
use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use tobor_model::{EvalStats, GenStats, IoLayout, RobotSpec, RunSummary, TrainConfig};
use tobor_train::Checkpoint;

/// `run.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RunMeta {
    pub summary: RunSummary,
    /// The newest settings asked for (`RunDetail::config`): they win over a
    /// checkpoint's when the run is resumed.
    pub config: TrainConfig,
    pub robot: RobotSpec,
    pub layout: IoLayout,
    /// `RunDetail::config_changes`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub config_changes: Vec<u32>,
    /// The generation of the newest evaluation in the history. An
    /// evaluation given up for a command is owed (see [`Self::eval_owed`]);
    /// absent in records written before this was kept, which owe nothing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_eval: Option<u32>,
}

impl RunMeta {
    /// Records that new settings took hold with `generation` generations
    /// completed (`RunDetail::config_changes`): oldest first, no value
    /// twice; a value above it (work rolled back since) goes.
    pub fn record_change(&mut self, generation: u32) {
        self.config_changes.retain(|&g| g < generation);
        self.config_changes.push(generation);
        self.summary.settings_changes = self.config_changes.len() as u32;
    }

    /// Drops changes recorded after `generation` (the history was cut back
    /// to it).
    pub fn truncate_changes(&mut self, generation: u32) {
        self.config_changes.retain(|&g| g <= generation);
        self.summary.settings_changes = self.config_changes.len() as u32;
        self.truncate_last_eval(generation);
    }

    /// The history was cut back to `generation`: an evaluation recorded
    /// after it went with it. Evaluations are made in order, so one due at
    /// `generation` was made before the newest.
    pub fn truncate_last_eval(&mut self, generation: u32) {
        if let Some(g) = &mut self.last_eval {
            *g = (*g).min(generation);
        }
    }

    /// Whether a run whose trainer is at `generation` owes the evaluation
    /// due there: one is due (`eval_every`) and the newest recorded is
    /// older (it was given up for a command). A record that does not say
    /// owes nothing.
    pub fn eval_owed(&self, generation: u32, eval_every: u32) -> bool {
        eval_owed(self.last_eval, generation, eval_every)
    }
}

fn eval_owed(last_eval: Option<u32>, generation: u32, eval_every: u32) -> bool {
    generation.is_multiple_of(eval_every.max(1)) && last_eval.is_some_and(|g| g < generation)
}

/// One line of `history.jsonl`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum HistoryEntry {
    Gen(GenStats),
    Eval(EvalStats),
}

impl HistoryEntry {
    pub fn generation(&self) -> u32 {
        match self {
            HistoryEntry::Gen(g) => g.generation,
            HistoryEntry::Eval(e) => e.generation,
        }
    }
}

/// Paths of one run directory.
#[derive(Debug, Clone)]
pub struct RunDir {
    pub dir: PathBuf,
}

fn invalid(e: impl std::fmt::Display) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, e.to_string())
}

impl RunDir {
    pub fn new(runs_dir: &Path, id: &str) -> RunDir {
        RunDir {
            dir: runs_dir.join(id),
        }
    }

    fn meta_path(&self) -> PathBuf {
        self.dir.join("run.json")
    }

    fn history_path(&self) -> PathBuf {
        self.dir.join("history.jsonl")
    }

    fn checkpoints_dir(&self) -> PathBuf {
        self.dir.join("checkpoints")
    }

    fn checkpoint_path(&self, generation: u32) -> PathBuf {
        self.checkpoints_dir()
            .join(format!("gen-{generation:06}.json"))
    }

    pub fn exists(&self) -> bool {
        self.meta_path().is_file()
    }

    /// Creates the directory (must not exist yet) and writes `run.json`.
    pub fn create(&self, meta: &RunMeta) -> io::Result<()> {
        fs::create_dir(&self.dir)?;
        fs::create_dir_all(self.checkpoints_dir())?;
        self.write_meta(meta)
    }

    pub fn read_meta(&self) -> io::Result<RunMeta> {
        let mut meta: RunMeta = serde_json::from_slice(&fs::read(self.meta_path())?).map_err(invalid)?;
        // The summary's count is the record's, whatever was written.
        meta.summary.settings_changes = meta.config_changes.len() as u32;
        Ok(meta)
    }

    pub fn write_meta(&self, meta: &RunMeta) -> io::Result<()> {
        let mut bytes = serde_json::to_vec_pretty(meta).map_err(io::Error::other)?;
        bytes.push(b'\n');
        write_atomic(&self.meta_path(), &bytes)
    }

    /// Appends one line to the history (a single `write` call of a complete
    /// line, so a reader never sees a torn entry except a possibly
    /// incomplete last line after a crash, which readers skip).
    pub fn append(&self, entry: &HistoryEntry) -> io::Result<()> {
        let mut line = serde_json::to_vec(entry).map_err(io::Error::other)?;
        line.push(b'\n');
        let mut f = fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(self.history_path())?;
        f.write_all(&line)
    }

    /// The whole history; unparsable lines are skipped.
    pub fn history(&self) -> io::Result<Vec<HistoryEntry>> {
        let text = match fs::read_to_string(self.history_path()) {
            Ok(t) => t,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(e) => return Err(e),
        };
        Ok(text
            .lines()
            .filter(|l| !l.trim().is_empty())
            .filter_map(|l| serde_json::from_str(l).ok())
            .collect())
    }

    /// Splits the history into `(gens, evals)`.
    pub fn history_split(&self) -> io::Result<(Vec<GenStats>, Vec<EvalStats>)> {
        Ok(split(self.history()?))
    }

    /// Drops history entries for generations after `generation` (work done
    /// after the last checkpoint by a run that was not stopped cleanly).
    pub fn truncate_history(&self, generation: u32) -> io::Result<()> {
        self.truncate_history_split(generation).map(|_| ())
    }

    /// [`Self::truncate_history`] then [`Self::history_split`], reading
    /// the file once: the file is rewritten only when it has entries after
    /// `generation`.
    pub fn truncate_history_split(&self, generation: u32) -> io::Result<(Vec<GenStats>, Vec<EvalStats>)> {
        let mut entries = self.history()?;
        if entries.iter().any(|e| e.generation() > generation) {
            entries.retain(|e| e.generation() <= generation);
            let mut out = Vec::new();
            for e in &entries {
                out.extend(serde_json::to_vec(e).map_err(io::Error::other)?);
                out.push(b'\n');
            }
            write_atomic(&self.history_path(), &out)?;
        }
        Ok(split(entries))
    }

    /// Checkpointed generations, ascending.
    pub fn checkpoints(&self) -> io::Result<Vec<u32>> {
        let rd = match fs::read_dir(self.checkpoints_dir()) {
            Ok(rd) => rd,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(e) => return Err(e),
        };
        let mut out: Vec<u32> = rd
            .filter_map(|e| e.ok())
            .filter_map(|e| {
                let name = e.file_name().into_string().ok()?;
                name.strip_prefix("gen-")?
                    .strip_suffix(".json")?
                    .parse()
                    .ok()
            })
            .collect();
        out.sort_unstable();
        Ok(out)
    }

    pub fn write_checkpoint(&self, cp: &Checkpoint) -> io::Result<()> {
        fs::create_dir_all(self.checkpoints_dir())?;
        let bytes = serde_json::to_vec(cp).map_err(io::Error::other)?;
        write_atomic(&self.checkpoint_path(cp.generation()), &bytes)?;
        self.prune_checkpoints()
    }

    /// `Ok(None)` if there is no checkpoint for that generation.
    pub fn read_checkpoint(&self, generation: u32) -> io::Result<Option<Checkpoint>> {
        match fs::read(self.checkpoint_path(generation)) {
            Ok(b) => serde_json::from_slice(&b).map(Some).map_err(invalid),
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(e),
        }
    }

    /// The newest checkpoint, if any.
    pub fn latest_checkpoint(&self) -> io::Result<Option<Checkpoint>> {
        match self.checkpoints()?.last() {
            Some(&g) => self.read_checkpoint(g),
            None => Ok(None),
        }
    }

    /// Retention policy hook: currently keeps every checkpoint.
    pub fn prune_checkpoints(&self) -> io::Result<()> {
        Ok(())
    }

    pub fn delete(&self) -> io::Result<()> {
        fs::remove_dir_all(&self.dir)
    }
}

/// Latest validation (trained range, see `EvalStats::headline_completion`)
/// and test completion in an eval history.
pub fn latest_completions(evals: &[EvalStats]) -> (Option<f32>, Option<f32>) {
    match evals.last() {
        Some(e) => (Some(e.headline_completion()), e.test.map(|t| t.completion)),
        None => (None, None),
    }
}

/// `RunSummary::benchmark` after a history was read back: the standard test
/// of the newest evaluation that has one, or `stored` (a score from
/// `POST /runs/{id}/benchmark` of a run whose history has none).
pub fn latest_benchmark(evals: &[EvalStats], stored: Option<f32>) -> Option<f32> {
    evals
        .iter()
        .rev()
        .find_map(|e| e.benchmark.as_ref().map(|b| b.completion))
        .or(stored)
}

/// `GenStats::champion_completion` of the newest generation in a history.
pub fn latest_champion_completion(gens: &[GenStats]) -> Option<f32> {
    gens.iter()
        .max_by_key(|g| g.generation)
        .map(|g| g.champion_completion)
}

/// A new run id: `YYYYMMDD-HHMMSS-<robot>` in UTC (sorts by creation time),
/// with `-2`, `-3`, … appended if taken. Always passes `store::check_id`.
pub fn new_run_id(runs_dir: &Path, robot_id: &str, unix_secs: f64) -> String {
    let secs = unix_secs.max(0.0) as i64;
    let (y, m, d) = civil_from_days(secs.div_euclid(86_400));
    let tod = secs.rem_euclid(86_400);
    let robot: String = robot_id
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '-' || *c == '_')
        .take(32)
        .collect();
    let robot = if robot.is_empty() { "run".into() } else { robot };
    let base = format!(
        "{y:04}{m:02}{d:02}-{:02}{:02}{:02}-{robot}",
        tod / 3600,
        tod / 60 % 60,
        tod % 60
    );
    let mut id = base.clone();
    let mut n = 2;
    while runs_dir.join(&id).exists() {
        id = format!("{base}-{n}");
        n += 1;
    }
    id
}

/// Days since 1970-01-01 → (year, month, day) (H. Hinnant's algorithm).
fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (if m <= 2 { y + 1 } else { y }, m, d)
}

/// Now, in seconds since the Unix epoch, to the millisecond. Whole
/// milliseconds read back from JSON exactly, so a record that is read and
/// written again does not change (a value with all the clock's digits can
/// come back one digit short).
pub(crate) fn now_unix() -> f64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as f64 / 1000.0)
        .unwrap_or(0.0)
}

/// History entries as `(gens, evals)`, each in order.
fn split(entries: Vec<HistoryEntry>) -> (Vec<GenStats>, Vec<EvalStats>) {
    let mut gens = Vec::new();
    let mut evals = Vec::new();
    for e in entries {
        match e {
            HistoryEntry::Gen(g) => gens.push(g),
            HistoryEntry::Eval(v) => evals.push(v),
        }
    }
    (gens, evals)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_time_is_the_same_text_after_reading_and_writing() {
        // Times a millisecond apart over a few seconds, as `now_unix` makes
        // them, and now itself.
        let times = (0..5000u64).map(|i| (1_797_104_880_000 + i) as f64 / 1000.0).chain([now_unix()]);
        for t in times {
            let text = serde_json::to_string(&t).unwrap();
            let back: f64 = serde_json::from_str(&text).unwrap();
            assert_eq!(serde_json::to_string(&back).unwrap(), text);
        }
    }

    #[test]
    fn an_evaluation_is_owed_when_due_and_the_newest_is_older() {
        // Due at 20 (every 10), the newest at 10: owed.
        assert!(eval_owed(Some(10), 20, 10));
        // Made already.
        assert!(!eval_owed(Some(20), 20, 10));
        // Not due at 25.
        assert!(!eval_owed(Some(10), 25, 10));
        // A record that does not say owes nothing.
        assert!(!eval_owed(None, 20, 10));
        // Every generation, and `eval_every = 0` read as 1.
        assert!(eval_owed(Some(4), 5, 1));
        assert!(eval_owed(Some(4), 5, 0));
        // Generation 0 is never owed.
        assert!(!eval_owed(Some(0), 0, 10));
    }

    fn gen_entry(g: u32) -> HistoryEntry {
        HistoryEntry::Gen(GenStats {
            run_id: "r".into(),
            generation: g,
            elapsed_secs: 0.0,
            fitness_best: 0.0,
            fitness_mean: 0.0,
            fitness_median: 0.0,
            champion_fitness: 0.0,
            champion_completion: 0.0,
            population_completion: 0.0,
            difficulty: 0.0,
            episodes: 1,
            sim_steps: 1.0,
            steps_per_sec: 0.0,
            sim_secs: 0.0,
        })
    }

    #[test]
    fn cutting_the_history_reads_it_once_and_rewrites_only_what_goes() {
        let tmp = std::env::temp_dir().join(format!("tobor-cut-history-{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();
        let dir = RunDir::new(&tmp, "r");
        fs::create_dir_all(&dir.dir).unwrap();
        // No file: nothing.
        assert_eq!(dir.truncate_history_split(3).unwrap(), (Vec::new(), Vec::new()));
        for g in 1..=5 {
            dir.append(&gen_entry(g)).unwrap();
        }
        let before = fs::read(dir.history_path()).unwrap();
        // Nothing after 5: the split, the file untouched.
        let (gens, evals) = dir.truncate_history_split(5).unwrap();
        assert_eq!(gens.iter().map(|g| g.generation).collect::<Vec<_>>(), [1, 2, 3, 4, 5]);
        assert!(evals.is_empty());
        assert_eq!(fs::read(dir.history_path()).unwrap(), before);
        // Cut back to 3: the split of what is left, which is what the file
        // now holds.
        let cut = dir.truncate_history_split(3).unwrap();
        assert_eq!(cut.0.iter().map(|g| g.generation).collect::<Vec<_>>(), [1, 2, 3]);
        assert_eq!(dir.history_split().unwrap(), cut);
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn run_ids() {
        assert_eq!(civil_from_days(0), (1970, 1, 1));
        assert_eq!(civil_from_days(20_428), (2025, 12, 6));
        let tmp = std::env::temp_dir().join(format!("tobor-runid-{}", std::process::id()));
        let _ = fs::create_dir_all(&tmp);
        // 2026-12-06 00:15:02 UTC
        let t = 1_796_516_102.0;
        let id = new_run_id(&tmp, "rover", t);
        assert_eq!(id, "20261206-001502-rover");
        fs::create_dir_all(tmp.join(&id)).unwrap();
        assert_eq!(new_run_id(&tmp, "rover", t), "20261206-001502-rover-2");
        assert!(crate::store::check_id(&new_run_id(&tmp, &"x".repeat(80), t)));
        assert!(crate::store::check_id(&new_run_id(&tmp, "../é", t)));
        let _ = fs::remove_dir_all(&tmp);
    }
}
