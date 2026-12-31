//! The Tobor server inside this program.

use crate::folder::Folder;
use std::net::Ipv4Addr;
use std::time::Duration;
use tobor_server::{AppState, Config, Source};
use tokio::net::TcpListener;
use tokio::runtime::Runtime;
use tokio::sync::oneshot;
use tokio::task::JoinHandle;

include!(concat!(env!("OUT_DIR"), "/files.rs"));

/// The first free one is used, unless the program is told which. Always the
/// same one if possible, because the page's remembered choices belong to its
/// address. Not 7717, which `tobor-server` and `tobor.bat` use: a Tobor that
/// was passed on can run beside them.
const PORTS: std::ops::Range<u16> = 7750..7760;

/// Saving takes a second or two. After this, something is stuck.
const STOP_WITHIN: Duration = Duration::from_secs(30);

pub struct Server {
    /// `http://127.0.0.1:7750`
    pub url: String,
    running: Option<(oneshot::Sender<()>, JoinHandle<std::io::Result<()>>)>,
    /// `None` after it was given up.
    runtime: Option<Runtime>,
}

impl Server {
    pub fn start(folder: &Folder, port: Option<u16>) -> Result<Server, String> {
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()
            .map_err(|e| e.to_string())?;
        let config = Config {
            data_dir: folder.data().into(),
            presets: Source::Files(PRESETS),
            web: Source::Files(WEB),
        };
        let (listener, state) = runtime.block_on(async {
            let listener = listen(port).await?;
            let state = AppState::new(config).map_err(|e| {
                format!("Tobor can't open your robots in {}.\n\n{e}", folder.data().display())
            })?;
            Ok::<_, String>((listener, state))
        })?;
        let url = format!("http://{}", listener.local_addr().map_err(|e| e.to_string())?);
        eprintln!("tobor: {url}, data in {}", folder.data().display());
        let (stop, stopped) = oneshot::channel();
        let task = runtime.spawn(tobor_server::serve(listener, state, async {
            let _ = stopped.await;
        }));
        Ok(Server { url, running: Some((stop, task)), runtime: Some(runtime) })
    }

    /// Stops a training, which saves it, and then the server. Returns when
    /// both are done.
    pub fn stop(&mut self) {
        let (Some((stop, task)), Some(runtime)) = (self.running.take(), &self.runtime) else {
            return;
        };
        let _ = stop.send(());
        match runtime.block_on(async { tokio::time::timeout(STOP_WITHIN, task).await }) {
            Ok(Ok(Ok(()))) => eprintln!("tobor: closed"),
            Ok(Ok(Err(e))) => eprintln!("tobor: the server failed: {e}"),
            Ok(Err(e)) => eprintln!("tobor: the server failed: {e}"),
            Err(_) => {
                eprintln!("tobor: gave up waiting for the server to stop");
                // Dropping it would go on waiting for whatever is stuck.
                self.runtime.take().map(Runtime::shutdown_background);
            }
        }
    }
}

async fn listen(port: Option<u16>) -> Result<TcpListener, String> {
    let on = |port| TcpListener::bind((Ipv4Addr::LOCALHOST, port));
    if let Some(port) = port {
        // No other one instead: whoever has it may be a Tobor that works on
        // the same robots.
        return on(port).await.map_err(|e| {
            format!(
                "Port {port} is taken. Tobor is probably running already, in a black window \
                 or for the browser. Close that one, then open Tobor again.\n\n{e}"
            )
        });
    }
    for port in PORTS {
        if let Ok(l) = on(port).await {
            return Ok(l);
        }
    }
    on(0).await.map_err(|e| format!("Tobor can't open a connection to its own window.\n\n{e}"))
}
