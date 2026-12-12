//! WebSocket `/ws`: one [`Session`] per connection.
//!
//! Each connection has two tasks: the session task reads and dispatches
//! [`ClientMsg`]s, and a writer task owns the socket's sending half. Every
//! outgoing message goes through one ordered queue ([`Outbound`]), so a reply
//! sent before a stream starts always arrives first. The writer also forwards
//! the server-wide [`Broadcast`] channel (training stats in stage 2).
//!
//! Message handlers live in submodules: [`playground`] (live simulation) and
//! [`training`] (runs and replays). To add a message, add a match arm in
//! [`Session::dispatch`] that calls into the relevant module.

pub mod playground;
pub mod training;

use crate::state::{AppState, Broadcast};
use axum::body::Bytes;
use axum::extract::State;
use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::response::Response;
use futures_util::{SinkExt, StreamExt};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use tobor_model::{ClientMsg, Issue, PROTOCOL_VERSION, ServerMsg};
use tokio::sync::{broadcast, mpsc};

/// Largest accepted incoming WebSocket message.
pub const MAX_MESSAGE_BYTES: usize = 16 * 1024 * 1024;

/// At most this many playground frames may wait in a connection's outgoing
/// queue; further frames are dropped until the client catches up.
pub const MAX_FRAMES_IN_FLIGHT: usize = 2;

pub async fn handler(ws: WebSocketUpgrade, State(state): State<AppState>) -> Response {
    ws.max_message_size(MAX_MESSAGE_BYTES)
        .on_upgrade(move |socket| run(socket, state))
}

/// Something queued for the writer task.
#[derive(Debug)]
pub enum Outbound {
    Text(String),
    Binary(Bytes),
    /// A playground frame; dropped by the writer if `gen` is no longer the
    /// session's current playground generation.
    Frame { generation: u64, bytes: Bytes },
    /// A JSON message immediately followed by a binary one (replays).
    Pair(String, Bytes),
}

/// The sending side shared by the session and its simulation thread.
#[derive(Clone)]
pub struct Outbox {
    tx: mpsc::UnboundedSender<Outbound>,
    /// Generation of the current playground; frames of older ones are stale.
    pub generation: Arc<AtomicU64>,
    frames_in_flight: Arc<AtomicUsize>,
}

impl Outbox {
    /// Queues a JSON message. Returns false once the connection is gone.
    pub fn send(&self, msg: &ServerMsg) -> bool {
        match serde_json::to_string(msg) {
            Ok(s) => self.tx.send(Outbound::Text(s)).is_ok(),
            Err(e) => {
                eprintln!("tobor-server: cannot serialise a message: {e}");
                true
            }
        }
    }

    pub fn error(&self, message: impl Into<String>, request_id: Option<u32>, issues: Vec<Issue>) -> bool {
        self.send(&ServerMsg::Error {
            message: message.into(),
            request_id,
            issues,
        })
    }

    /// Queues a binary message (never dropped).
    pub fn binary(&self, bytes: Bytes) -> bool {
        self.tx.send(Outbound::Binary(bytes)).is_ok()
    }

    /// Queues `msg` and then `bytes` as one unit: nothing else is sent
    /// between them.
    pub fn replay(&self, msg: &ServerMsg, bytes: Bytes) -> bool {
        match serde_json::to_string(msg) {
            Ok(s) => self.tx.send(Outbound::Pair(s, bytes)).is_ok(),
            Err(e) => {
                eprintln!("tobor-server: cannot serialise a message: {e}");
                true
            }
        }
    }

    /// Queues a playground frame unless the client is behind. Returns false
    /// once the connection is gone (a dropped frame still returns true).
    pub fn frame(&self, generation: u64, bytes: Bytes) -> bool {
        if self.tx.is_closed() {
            return false;
        }
        if self.frames_in_flight.load(Ordering::Acquire) >= MAX_FRAMES_IN_FLIGHT {
            return true;
        }
        self.frames_in_flight.fetch_add(1, Ordering::AcqRel);
        self.tx.send(Outbound::Frame { generation, bytes }).is_ok()
    }

    pub fn is_closed(&self) -> bool {
        self.tx.is_closed()
    }
}

/// Per-connection state.
pub struct Session {
    pub state: AppState,
    pub out: Outbox,
    pub playground: Option<playground::Playground>,
    pub replays: training::Replays,
}

async fn run(socket: WebSocket, state: AppState) {
    let (mut sink, mut stream) = socket.split();
    let (tx, mut rx) = mpsc::unbounded_channel::<Outbound>();
    let out = Outbox {
        tx,
        generation: Arc::new(AtomicU64::new(0)),
        frames_in_flight: Arc::new(AtomicUsize::new(0)),
    };

    // Subscribe first, so nothing broadcast after the summary below is read
    // can be missed; then queue Hello before the writer starts, so it is
    // always the first message (the writer drains the queue before
    // broadcasts).
    let mut bcast = state.broadcast.subscribe();
    let runs = state.runs.clone();
    let searches = state.searches.clone();
    let (active_run, active_search) = tokio::task::spawn_blocking(move || (runs.active_report(), searches.active_report()))
        .await
        .unwrap_or((None, None));
    out.send(&ServerMsg::Hello {
        protocol_version: PROTOCOL_VERSION,
        threads: state.threads,
        active_run,
        active_search,
    });

    // Writer task.
    let generation = out.generation.clone();
    let in_flight = out.frames_in_flight.clone();
    let writer = tokio::spawn(async move {
        loop {
            let msg = tokio::select! {
                biased;
                item = rx.recv() => match item {
                    None => break,
                    Some(Outbound::Text(s)) => Message::Text(s.into()),
                    Some(Outbound::Binary(b)) => Message::Binary(b),
                    Some(Outbound::Pair(text, bytes)) => {
                        if sink.send(Message::Text(text.into())).await.is_err() {
                            break;
                        }
                        Message::Binary(bytes)
                    }
                    Some(Outbound::Frame { generation: g, bytes }) => {
                        in_flight.fetch_sub(1, Ordering::AcqRel);
                        if g != generation.load(Ordering::Acquire) {
                            continue;
                        }
                        Message::Binary(bytes)
                    }
                },
                b = bcast.recv() => match b {
                    Ok(Broadcast::Msg(m)) => match serde_json::to_string(&*m) {
                        Ok(s) => Message::Text(s.into()),
                        Err(_) => continue,
                    },
                    Ok(Broadcast::Binary(b)) => Message::Binary(b),
                    Err(broadcast::error::RecvError::Lagged(_)) => continue,
                    Err(broadcast::error::RecvError::Closed) => continue,
                },
            };
            if sink.send(msg).await.is_err() {
                break;
            }
        }
        let _ = sink.close().await;
    });

    let mut session = Session {
        out: out.clone(),
        playground: None,
        replays: training::Replays::default(),
        state: state.clone(),
    };

    let mut shutdown = state.shutdown.subscribe();
    loop {
        let incoming = tokio::select! {
            m = stream.next() => m,
            _ = shutdown.wait_for(|&s| s) => break,
        };
        match incoming {
            None | Some(Err(_)) | Some(Ok(Message::Close(_))) => break,
            Some(Ok(Message::Text(text))) => match serde_json::from_str::<ClientMsg>(&text) {
                Ok(msg) => session.dispatch(msg).await,
                Err(e) => {
                    session
                        .out
                        .error(format!("Malformed message: {e}"), None, Vec::new());
                }
            },
            Some(Ok(Message::Binary(_))) => {
                session.out.error(
                    "Binary messages from the client are not supported.",
                    None,
                    Vec::new(),
                );
            }
            Some(Ok(Message::Ping(_) | Message::Pong(_))) => {}
        }
        if session.out.is_closed() {
            break;
        }
    }

    // Stops the simulation thread (it notices within one tick).
    session.playground = None;
    drop(session);
    drop(out);
    // The writer ends once every Outbox clone is gone (the simulation thread
    // holds one until it exits); don't wait for that.
    let _ = tokio::time::timeout(std::time::Duration::from_millis(100), writer).await;
}

impl Session {
    async fn dispatch(&mut self, msg: ClientMsg) {
        match msg {
            ClientMsg::PlaygroundStart { robot, course } => {
                playground::start(self, robot, course).await
            }
            ClientMsg::PlaygroundInput { actions } => playground::input(self, actions),
            ClientMsg::PlaygroundReset => playground::reset(self),
            ClientMsg::PlaygroundStop => playground::stop(self),
            msg @ (ClientMsg::TrainStart { .. }
            | ClientMsg::TrainResume { .. }
            | ClientMsg::TrainPause { .. }
            | ClientMsg::TrainUnpause { .. }
            | ClientMsg::TrainStop { .. }
            | ClientMsg::SearchStart { .. }
            | ClientMsg::SearchResume { .. }
            | ClientMsg::SearchPause { .. }
            | ClientMsg::SearchUnpause { .. }
            | ClientMsg::SearchStop { .. }
            | ClientMsg::SearchEvolve { .. }
            | ClientMsg::ReplayRequest { .. }) => training::handle(self, msg).await,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frames_are_dropped_when_the_client_is_behind() {
        let (tx, mut rx) = mpsc::unbounded_channel();
        let out = Outbox {
            tx,
            generation: Arc::new(AtomicU64::new(1)),
            frames_in_flight: Arc::new(AtomicUsize::new(0)),
        };
        for _ in 0..100 {
            assert!(out.frame(1, Bytes::from_static(b"f")));
        }
        // Control messages are never dropped.
        assert!(out.send(&ServerMsg::PlaygroundStopped));
        let mut frames = 0;
        let mut texts = 0;
        while let Ok(m) = rx.try_recv() {
            match m {
                Outbound::Frame { .. } => frames += 1,
                Outbound::Text(_) => texts += 1,
                Outbound::Binary(_) | Outbound::Pair(..) => unreachable!(),
            }
        }
        assert_eq!(frames, MAX_FRAMES_IN_FLIGHT);
        assert_eq!(texts, 1);
        drop(rx);
        assert!(!out.frame(1, Bytes::from_static(b"f")), "closed connection");
    }
}
