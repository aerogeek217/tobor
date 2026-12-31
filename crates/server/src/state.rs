//! Configuration and the state shared by every request and socket.

use crate::runs::RunManager;
use crate::searches::SearchManager;
use crate::store::Library;
use std::io;
use std::path::PathBuf;
use crate::source::Source;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use tobor_model::ServerMsg;
use tokio::sync::{broadcast, watch};

/// Server settings (the command-line flags).
#[derive(Debug, Clone)]
pub struct Config {
    /// User library and training runs.
    pub data_dir: PathBuf,
    /// Starter robots and courses, copied into an empty library.
    pub presets: Source,
    /// The built web app (`web/dist`).
    pub web: Source,
}

/// A message pushed to every connected socket (training stats, run updates).
#[derive(Debug, Clone)]
pub enum Broadcast {
    Msg(Arc<ServerMsg>),
    /// A binary trajectory message.
    Binary(axum::body::Bytes),
}

/// Capacity of the broadcast channel. A socket that falls further behind
/// skips the oldest messages (`RecvError::Lagged`).
pub const BROADCAST_CAPACITY: usize = 256;

/// Shared state. Cheap to clone.
#[derive(Clone)]
pub struct AppState {
    pub config: Arc<Config>,
    pub library: Arc<Library>,
    /// Fan-out to every WebSocket session.
    pub broadcast: broadcast::Sender<Broadcast>,
    pub runs: Arc<RunManager>,
    /// Body searches (see [`crate::searches`]).
    pub searches: Arc<SearchManager>,
    /// Worker threads the trainer uses (reported in `Hello`).
    pub threads: u32,
    /// Live playground simulation threads (for diagnostics and tests).
    pub playgrounds: Arc<AtomicUsize>,
    /// Set to true when the server shuts down; sockets close themselves.
    pub shutdown: Arc<watch::Sender<bool>>,
}

impl AppState {
    /// Opens the library (seeding it from the presets if empty), the runs
    /// and searches (recovering any interrupted by a crash), and brings
    /// older data under "one robot, one brain" ([`crate::migrate`]).
    pub fn new(config: Config) -> io::Result<AppState> {
        std::fs::create_dir_all(&config.data_dir)?;
        let library = Arc::new(Library::open(&config.data_dir, &config.presets)?);
        let (broadcast, _) = broadcast::channel(BROADCAST_CAPACITY);
        let runs = Arc::new(RunManager::open(config.data_dir.join("runs"), broadcast.clone(), library.clone())?);
        let searches = Arc::new(SearchManager::open(
            config.data_dir.join("searches"),
            runs.clone(),
            library.clone(),
            broadcast.clone(),
        )?);
        // After crash recovery of runs and searches, before anything is
        // served: one robot, one brain.
        match crate::migrate::run(&config.data_dir, &library) {
            Ok(moves) if !moves.is_empty() => eprintln!(
                "tobor-server: one robot, one brain: {} move(s), listed in {}",
                moves.len(),
                config.data_dir.join(crate::migrate::LOG_FILE).display()
            ),
            Ok(_) => {}
            Err(e) => eprintln!(
                "tobor-server: one robot, one brain: cannot bring the saved data under the rule ({e}); it is tried again at the next start"
            ),
        }
        let threads = std::thread::available_parallelism()
            .map(|n| n.get() as u32)
            .unwrap_or(1);
        Ok(AppState {
            config: Arc::new(config),
            library,
            broadcast,
            runs,
            searches,
            threads,
            playgrounds: Arc::new(AtomicUsize::new(0)),
            shutdown: Arc::new(watch::channel(false).0),
        })
    }

    /// Number of playground simulation threads currently alive.
    pub fn live_playgrounds(&self) -> usize {
        self.playgrounds.load(Ordering::SeqCst)
    }

    /// Sends a message to every connected socket (no-op if none).
    pub fn broadcast(&self, msg: ServerMsg) {
        let _ = self.broadcast.send(Broadcast::Msg(Arc::new(msg)));
    }
}
