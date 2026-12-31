//! Tobor as one program: the server, the page and the starter robots in a
//! single file, shown in a window of its own. `tobor.bat` builds it for this
//! computer, `build-app.ps1` for passing on.
//!
//! The server is the same as `tobor-server` and is reached the same way, over
//! 127.0.0.1. What it saves goes to `%LOCALAPPDATA%\Tobor` unless it is told
//! otherwise ([`folder::Options`]), never beside the program: opened from
//! inside a zip, that folder is thrown away.

// No console window. Messages go to log.txt in Tobor's folder.
#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]

#[cfg(windows)]
mod folder;
#[cfg(windows)]
mod server;
#[cfg(windows)]
mod win32;
#[cfg(windows)]
mod window;

#[cfg(windows)]
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

#[cfg(windows)]
fn main() -> std::process::ExitCode {
    let code = match run() {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(why) => {
            eprintln!("tobor: {why}");
            win32::message("Tobor can't start", &why);
            std::process::ExitCode::FAILURE
        }
    };
    win32::end_log();
    code
}

#[cfg(windows)]
fn run() -> Result<(), String> {
    let options = folder::Options::from_args(std::env::args_os().skip(1))?;
    let Some(folder) = folder::Folder::claim(&options)? else {
        return Ok(()); // open already, and in front now
    };
    let server = server::Server::start(&folder, options.port)?;
    if wry::webview_version().is_err() {
        return in_the_browser(folder, server);
    }
    window::run(folder, server)
}

/// Without the part of Windows that draws the window: Tobor in the browser,
/// for as long as a message stays open.
#[cfg(windows)]
fn in_the_browser(folder: folder::Folder, mut server: server::Server) -> Result<(), String> {
    folder.shown_at(&server.url);
    win32::open_in_browser(&server.url);
    win32::message(
        "Tobor is open in your browser",
        "Tobor can't open a window of its own, because this computer doesn't have \
         Microsoft's WebView2. So it's open in your browser.\n\n\
         Leave this message open while you use Tobor. When you choose OK, Tobor saves \
         your training and closes.\n\n\
         If you want Tobor in its own window, get WebView2 from\n\
         https://developer.microsoft.com/microsoft-edge/webview2",
    );
    folder.not_shown();
    server.stop();
    Ok(())
}

#[cfg(not(windows))]
fn main() {
    eprintln!("This program is for Windows. Elsewhere, run tobor-server and open it in a browser.");
}
