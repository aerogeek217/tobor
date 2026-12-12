//! On-disk layout of one body search, under `<data-dir>/searches/<id>/`:
//!
//! | file | content |
//! |---|---|
//! | `search.json` | [`SearchMeta`]: the reported `SearchInfo`, the newest training settings asked for, the design, the newest search settings asked for, the round limit and which run holds which body (rewritten atomically) |
//! | `state.json` | `tobor_train::search::SearchCheckpoint`: the family tree, every body's robot, every living body's trainer and any settings that wait for the end of a round, at the last consistent point (rewritten atomically) |
//! | `discarding` | present only while a Discard is in progress: written first, so a Discard cut short is recognised at start-up and finished |
//!
//! Each body's brain, history and checkpoints live in an ordinary run
//! folder (`<data-dir>/runs/<search-id>-bodyNNN/`, see `crate::runs`) whose
//! `RunSummary::search` names the search. Body 0's run is the robot's brain
//! and, for a search started from that brain, keeps the brain's own id:
//! `search.json` says which run holds which body. `state.json` is written whenever
//! a body finishes its training for a round, after every comparison and
//! when the search stops, and every living body's run then has a checkpoint
//! at the generation `state.json` holds for it: that is what crash recovery
//! rolls back to.

use crate::store::write_atomic;
use serde::{Deserialize, Serialize};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use tobor_model::{BodySearchConfig, RobotSpec, SearchInfo, TrainConfig};
use tobor_train::search::SearchCheckpoint;

/// Which run holds a body.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BodyRun {
    pub variant: u32,
    pub run_id: String,
}

/// `search.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SearchMeta {
    pub info: SearchInfo,
    /// The newest training settings asked for (`SearchDetail::config`):
    /// they win over `state.json`'s at a resume.
    pub config: TrainConfig,
    pub design: RobotSpec,
    /// The newest search settings asked for (`BodySearchSummary::config`
    /// as reported), likewise.
    pub search: BodySearchConfig,
    /// Stop by itself once this many rounds are complete; `None` = until
    /// stopped.
    pub stop_at_round: Option<u32>,
    pub bodies: Vec<BodyRun>,
}

impl SearchMeta {
    pub fn run_of(&self, variant: u32) -> Option<&str> {
        self.bodies.iter().find(|b| b.variant == variant).map(|b| b.run_id.as_str())
    }
}

fn invalid(e: impl std::fmt::Display) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, e.to_string())
}

/// Paths of one search directory.
#[derive(Debug, Clone)]
pub struct SearchDir {
    pub dir: PathBuf,
}

/// The marker a Discard writes in the search's folder before it changes
/// anything (see `crate::searches`).
pub const DISCARD_MARKER: &str = "discarding";

impl SearchDir {
    pub fn new(searches_dir: &Path, id: &str) -> SearchDir {
        SearchDir {
            dir: searches_dir.join(id),
        }
    }

    pub fn exists(&self) -> bool {
        self.dir.join("search.json").is_file()
    }

    pub fn create(&self) -> io::Result<()> {
        fs::create_dir_all(&self.dir)
    }

    pub fn read_meta(&self) -> io::Result<SearchMeta> {
        serde_json::from_slice(&fs::read(self.dir.join("search.json"))?).map_err(invalid)
    }

    pub fn write_meta(&self, meta: &SearchMeta) -> io::Result<()> {
        let mut bytes = serde_json::to_vec_pretty(meta).map_err(io::Error::other)?;
        bytes.push(b'\n');
        write_atomic(&self.dir.join("search.json"), &bytes)
    }

    pub fn read_state(&self) -> io::Result<SearchCheckpoint> {
        serde_json::from_slice(&fs::read(self.dir.join("state.json"))?).map_err(invalid)
    }

    pub fn write_state(&self, state: &SearchCheckpoint) -> io::Result<()> {
        let bytes = serde_json::to_vec(state).map_err(io::Error::other)?;
        write_atomic(&self.dir.join("state.json"), &bytes)
    }

    /// Removes the folder, `search.json` first: a removal cut short leaves
    /// a folder without a record, which start-up recognises.
    pub fn delete(&self) -> io::Result<()> {
        match fs::remove_file(self.dir.join("search.json")) {
            Err(e) if e.kind() != io::ErrorKind::NotFound => return Err(e),
            _ => {}
        }
        fs::remove_dir_all(&self.dir)
    }

    /// Writes the Discard marker (atomically).
    pub fn mark_discarding(&self) -> io::Result<()> {
        write_atomic(&self.dir.join(DISCARD_MARKER), b"discard in progress\n")
    }

    /// Removes the Discard marker (a Discard that failed before it changed
    /// anything).
    pub fn unmark_discarding(&self) -> io::Result<()> {
        match fs::remove_file(self.dir.join(DISCARD_MARKER)) {
            Err(e) if e.kind() != io::ErrorKind::NotFound => Err(e),
            _ => Ok(()),
        }
    }

    /// True while a Discard of this search is in progress or was cut short.
    pub fn is_discarding(&self) -> bool {
        self.dir.join(DISCARD_MARKER).is_file()
    }
}
