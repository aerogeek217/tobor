//! In-process test server on an ephemeral port with a temporary data dir.
#![allow(dead_code)]

use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use tobor_model::{CourseSpec, RobotSpec};
use tobor_server::{AppState, Config, Source, serve};
use tokio::sync::oneshot;
use futures_util::{SinkExt, StreamExt};
use std::time::Duration;
use tobor_model::{ClientMsg, PROTOCOL_VERSION, ServerMsg, TRAJ_HEADER_BYTES, TrajHeader};
use tokio::net::TcpStream;
use tokio_tungstenite::tungstenite::Message;
use tokio_tungstenite::{MaybeTlsStream, WebSocketStream, connect_async};

pub fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

pub fn presets_dir() -> PathBuf {
    repo_root().join("presets")
}

pub fn preset_robot(id: &str) -> RobotSpec {
    let p = presets_dir().join("robots").join(format!("{id}.json"));
    serde_json::from_slice(&std::fs::read(p).unwrap()).unwrap()
}

pub fn preset_course(id: &str) -> CourseSpec {
    let p = presets_dir().join("courses").join(format!("{id}.json"));
    serde_json::from_slice(&std::fs::read(p).unwrap()).unwrap()
}

pub struct TestServer {
    pub addr: SocketAddr,
    pub state: AppState,
    pub data_dir: PathBuf,
    _tmp: Option<tempfile::TempDir>,
    stop: Option<oneshot::Sender<()>>,
    task: Option<tokio::task::JoinHandle<std::io::Result<()>>>,
}

impl TestServer {
    /// A server with a fresh temp data dir and a web dir that does not exist.
    pub async fn start() -> TestServer {
        let tmp = tempfile::tempdir().unwrap();
        let data = tmp.path().join("data");
        let web = tmp.path().join("no-web");
        let mut s = Self::start_with(data, web).await;
        s._tmp = Some(tmp);
        s
    }

    pub async fn start_with(data_dir: PathBuf, web_dir: PathBuf) -> TestServer {
        let config = Config {
            data_dir: data_dir.clone(),
            presets: Source::Dir(presets_dir()),
            web: Source::Dir(web_dir),
        };
        let state = AppState::new(config).unwrap();
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let (stop, rx) = oneshot::channel::<()>();
        let task = tokio::spawn(serve(listener, state.clone(), async move {
            let _ = rx.await;
        }));
        TestServer {
            addr,
            state,
            data_dir,
            _tmp: None,
            stop: Some(stop),
            task: Some(task),
        }
    }

    pub fn url(&self, path: &str) -> String {
        format!("http://{}{}", self.addr, path)
    }

    pub fn ws_url(&self) -> String {
        format!("ws://{}/ws", self.addr)
    }

    /// Graceful shutdown; waits for the server task to finish.
    pub async fn shutdown(mut self) {
        if let Some(s) = self.stop.take() {
            let _ = s.send(());
        }
        if let Some(t) = self.task.take() {
            tokio::time::timeout(std::time::Duration::from_secs(5), t)
                .await
                .expect("server did not shut down")
                .unwrap()
                .unwrap();
        }
    }
}

impl Drop for TestServer {
    fn drop(&mut self) {
        if let Some(s) = self.stop.take() {
            let _ = s.send(());
        }
    }
}

pub type Ws = WebSocketStream<MaybeTlsStream<TcpStream>>;

#[derive(Debug)]
pub enum In {
    Json(ServerMsg),
    Frame(TrajHeader, Vec<f32>),
}

pub struct Client {
    pub ws: Ws,
}

impl Client {
    /// Connects and checks that Hello comes first with no active run.
    pub async fn connect(s: &TestServer) -> Client {
        let (c, active) = Client::connect_hello(s).await;
        assert!(active.is_none(), "unexpected active run {active:?}");
        c
    }

    /// Connects; returns the client and `Hello.active_run`.
    pub async fn connect_hello(s: &TestServer) -> (Client, Option<tobor_model::RunSummary>) {
        let (ws, _) = connect_async(s.ws_url()).await.unwrap();
        let mut c = Client { ws };
        match c.recv().await {
            In::Json(ServerMsg::Hello {
                protocol_version,
                threads,
                active_run,
                ..
            }) => {
                assert_eq!(protocol_version, PROTOCOL_VERSION);
                assert!(threads >= 1);
                (c, active_run)
            }
            other => panic!("expected hello first, got {other:?}"),
        }
    }

    pub async fn send(&mut self, msg: &ClientMsg) {
        self.ws
            .send(Message::Text(serde_json::to_string(msg).unwrap().into()))
            .await
            .unwrap();
    }

    pub async fn send_raw(&mut self, text: &str) {
        self.ws.send(Message::Text(text.into())).await.unwrap();
    }

    pub async fn try_recv(&mut self, timeout: Duration) -> Option<In> {
        let deadline = tokio::time::Instant::now() + timeout;
        loop {
            let msg = tokio::time::timeout_at(deadline, self.ws.next())
                .await
                .ok()?
                .expect("socket closed")
                .expect("socket error");
            match msg {
                Message::Text(t) => return Some(In::Json(serde_json::from_str(&t).unwrap())),
                Message::Binary(b) => {
                    let h = TrajHeader::from_bytes(&b).expect("bad trajectory header");
                    assert_eq!(b.len(), TRAJ_HEADER_BYTES + 4 * h.data_len());
                    let data = b[TRAJ_HEADER_BYTES..]
                        .chunks_exact(4)
                        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                        .collect();
                    return Some(In::Frame(h, data));
                }
                Message::Ping(_) | Message::Pong(_) => continue,
                other => panic!("unexpected {other:?}"),
            }
        }
    }

    pub async fn recv(&mut self) -> In {
        self.try_recv(Duration::from_secs(5))
            .await
            .expect("timed out waiting for a message")
    }

    /// Next JSON message, skipping frames.
    pub async fn json(&mut self) -> ServerMsg {
        loop {
            if let In::Json(m) = self.recv().await {
                return m;
            }
        }
    }

    /// Next frame; panics on any JSON message.
    pub async fn frame(&mut self) -> (TrajHeader, Vec<f32>) {
        match self.recv().await {
            In::Frame(h, d) => (h, d),
            In::Json(m) => panic!("expected a frame, got {m:?}"),
        }
    }

    pub async fn start(&mut self, robot: &str, course: &str) -> (tobor_model::IoLayout, u32, bool) {
        self.send(&ClientMsg::PlaygroundStart {
            robot: preset_robot(robot),
            course: preset_course(course),
        })
        .await;
        match self.json().await {
            ServerMsg::PlaygroundStarted {
                layout,
                n_parts,
                mirrored,
                ..
            } => (layout, n_parts, mirrored),
            other => panic!("expected playground_started, got {other:?}"),
        }
    }
}

impl Client {
    /// Waits (skipping everything else) for a JSON message for which `f`
    /// returns `Some`.
    pub async fn until<T>(&mut self, timeout: Duration, mut f: impl FnMut(&ServerMsg) -> Option<T>) -> T {
        let deadline = std::time::Instant::now() + timeout;
        loop {
            let left = deadline.saturating_duration_since(std::time::Instant::now());
            match self.try_recv(left).await {
                Some(In::Json(m)) => {
                    if let Some(v) = f(&m) {
                        return v;
                    }
                }
                Some(In::Frame(..)) => {}
                None => panic!("timed out after {timeout:?}"),
            }
        }
    }
}
