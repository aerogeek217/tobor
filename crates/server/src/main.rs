//! `tobor-server` binary: parses flags, binds 127.0.0.1, serves until Ctrl+C.

use clap::Parser;
use std::net::{Ipv4Addr, SocketAddr};
use std::path::PathBuf;
use std::process::ExitCode;
use tobor_server::{AppState, Config, serve};

#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

/// Tobor backend: robot/course library, live playground, training.
#[derive(Parser, Debug)]
#[command(name = "tobor-server", version)]
struct Args {
    /// Port to listen on (127.0.0.1 only).
    #[arg(long, default_value_t = tobor_model::DEFAULT_PORT)]
    port: u16,
    /// Directory for the user library and training runs.
    #[arg(long, default_value = "./data")]
    data_dir: PathBuf,
    /// Starter robots and courses, copied into an empty library.
    #[arg(long, default_value = "./presets")]
    presets_dir: PathBuf,
    /// The built web app.
    #[arg(long, default_value = "./web/dist")]
    web_dir: PathBuf,
}

fn main() -> ExitCode {
    let args = Args::parse();
    let runtime = match tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
    {
        Ok(r) => r,
        Err(e) => {
            eprintln!("tobor-server: cannot start the async runtime: {e}");
            return ExitCode::FAILURE;
        }
    };
    runtime.block_on(run(args))
}

async fn run(args: Args) -> ExitCode {
    let addr = SocketAddr::from((Ipv4Addr::LOCALHOST, args.port));
    let listener = match tokio::net::TcpListener::bind(addr).await {
        Ok(l) => l,
        Err(e) if e.kind() == std::io::ErrorKind::AddrInUse => {
            eprintln!(
                "tobor-server: port {} is already in use (is another tobor-server running?). \
                 Stop it or pick another port with --port.",
                args.port
            );
            return ExitCode::FAILURE;
        }
        Err(e) => {
            eprintln!("tobor-server: cannot listen on {addr}: {e}");
            return ExitCode::FAILURE;
        }
    };

    let config = Config {
        data_dir: args.data_dir,
        presets_dir: args.presets_dir,
        web_dir: args.web_dir,
    };
    if !config.web_dir.join("index.html").is_file() {
        eprintln!(
            "tobor-server: no web app at {} (build it with `npm --prefix web run build`); \
             the API still works.",
            config.web_dir.display()
        );
    }
    let state = match AppState::new(config.clone()) {
        Ok(s) => s,
        Err(e) => {
            eprintln!(
                "tobor-server: cannot open the data directory {}: {e}",
                config.data_dir.display()
            );
            return ExitCode::FAILURE;
        }
    };

    let url = format!("http://{}", listener.local_addr().unwrap_or(addr));
    eprintln!(
        "tobor-server: listening on {url}  (data: {}, web: {}) - press Ctrl+C to stop",
        config.data_dir.display(),
        config.web_dir.display()
    );

    let shutdown = async {
        let _ = tokio::signal::ctrl_c().await;
        eprintln!("tobor-server: shutting down");
    };
    match serve(listener, state, shutdown).await {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("tobor-server: server error: {e}");
            ExitCode::FAILURE
        }
    }
}
