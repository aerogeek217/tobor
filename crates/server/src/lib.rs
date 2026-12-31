//! Tobor's HTTP + WebSocket server.
//!
//! - `/api/...` — REST ([`api`]): the robot/course library ([`store`]),
//!   course generation, training defaults, runs.
//! - `/ws` — WebSocket ([`ws`]): live playground; training and replays in
//!   stage 2.
//! - everything else — the built web app ([`static_files`]).
//!
//! At start-up, [`AppState::new`] recovers interrupted runs and searches and
//! brings older data under "one robot, one brain" ([`migrate`]).
//!
//! Build the app with [`build_app`] or run it with [`serve`]; both take an
//! [`AppState`] so tests can start a server in-process on an ephemeral port.
//! The server is unauthenticated and meant to listen on 127.0.0.1 only; pages
//! of other websites are refused ([`local_only`]).

pub mod api;
pub mod local_only;
pub mod migrate;
pub mod runs;
pub mod searches;
pub mod source;
pub mod state;
pub mod static_files;
pub mod store;
pub mod ws;

pub use source::Source;
pub use state::{AppState, Config};

use axum::Router;
use axum::routing::get;
use std::future::Future;
use tokio::net::TcpListener;

/// The complete router: `/api` and `/ws` take precedence over static files.
pub fn build_app(state: AppState) -> Router {
    Router::new()
        .nest("/api", api::router())
        .route("/ws", get(ws::handler))
        .fallback(static_files::handler)
        .layer(axum::middleware::from_fn(local_only::check))
        .with_state(state)
}

/// Serves until `shutdown` resolves, then stops the active training run
/// (writing a final checkpoint), tells every WebSocket session to close and
/// finishes in-flight requests.
pub async fn serve(
    listener: TcpListener,
    state: AppState,
    shutdown: impl Future<Output = ()> + Send + 'static,
) -> std::io::Result<()> {
    let notify = state.shutdown.clone();
    let runs = state.runs.clone();
    let runs_on_signal = runs.clone();
    let searches = state.searches.clone();
    let searches_on_signal = searches.clone();
    let app = build_app(state);
    let result = axum::serve(listener, app)
        .with_graceful_shutdown(async move {
            shutdown.await;
            // Stop training first (final checkpoint, `Stopped` broadcast),
            // then close the sockets.
            searches_on_signal.stop_active().await;
            runs_on_signal.stop_active().await;
            let _ = notify.send(true);
        })
        .await;
    // In case serving failed before the shutdown signal.
    searches.stop_active().await;
    runs.stop_active().await;
    result
}
