//! Tobor's window.

use crate::folder::Folder;
use crate::server::Server;
use std::time::{Duration, Instant};
use tao::dpi::{LogicalSize, PhysicalPosition};
use tao::event::{Event, StartCause, WindowEvent};
use tao::event_loop::{ControlFlow, EventLoopBuilder};
use tao::platform::windows::{IconExtWindows, WindowExtWindows};
use tao::window::{Icon, Theme, WindowBuilder};
use wry::{NewWindowResponse, WebContext, WebViewBuilder};

/// The page's own background (`--bg` in web/src/styles.css), so that nothing
/// flashes white before it is there.
const BACKGROUND: (u8, u8, u8, u8) = (0x0f, 0x12, 0x15, 0xff);

/// Right-clicking does nothing in Tobor, except in a field, where the menu
/// has cut and paste.
const NO_BROWSER_MENU: &str = "addEventListener('contextmenu', (e) => { \
    if (!(e.target instanceof Element && e.target.closest('input, textarea'))) e.preventDefault(); });";

/// Closing the window asks the page first, which warns about unsaved changes
/// when it is left (`beforeunload` in web/src/App.tsx). So the page is told to
/// go to an address that doesn't exist. Getting there means that it may close;
/// the window never really goes there.
const LEAVE: &str = "/leave";
const ASK: &str = "window.ipc.postMessage('asking'); location.href = '/leave'; \
    setTimeout(() => window.ipc.postMessage('stayed'), 300);";

/// A page that doesn't even answer that it is asking has crashed.
const ANSWER_WITHIN: Duration = Duration::from_secs(2);

enum Msg {
    /// The page asks about unsaved changes, if there are any.
    Asking,
    /// The answer was to stay.
    Stayed,
    Close,
}

/// Shows Tobor until its window is closed. Ends the program.
pub fn run(folder: Folder, mut server: Server) -> Result<(), String> {
    let failed = |e: &dyn std::fmt::Display| format!("Tobor can't open its window.\n\n{e}");
    let events = EventLoopBuilder::<Msg>::with_user_event().build();

    let mut builder = WindowBuilder::new()
        .with_title("Tobor")
        .with_theme(Some(Theme::Dark))
        .with_background_color(BACKGROUND)
        .with_window_icon(Icon::from_resource(1, None).ok())
        .with_min_inner_size(LogicalSize::new(800.0, 600.0));
    let mut size = LogicalSize::new(1400.0f64, 900.0);
    if let Some(m) = events.primary_monitor() {
        // Smaller on a small screen, and in the middle.
        let screen = m.size().to_logical::<f64>(m.scale_factor());
        size.width = size.width.min(screen.width * 0.9).max(800.0);
        size.height = size.height.min(screen.height * 0.85).max(600.0);
        let at = |screen: f64, size: f64| ((screen - size) / 2.0 * m.scale_factor()).max(0.0);
        builder = builder.with_position(PhysicalPosition::new(
            m.position().x as f64 + at(screen.width, size.width),
            m.position().y as f64 + at(screen.height, size.height) / 2.0,
        ));
    }
    let window = builder.with_inner_size(size).build(&events).map_err(|e| failed(&e))?;

    let mut context = WebContext::new(Some(folder.window()));
    let (from_page, from_navigation) = (events.create_proxy(), events.create_proxy());
    let home = format!("{}/", server.url);
    let leave = format!("{}{LEAVE}", server.url);
    let page = WebViewBuilder::new_with_web_context(&mut context)
        .with_url(&home)
        .with_background_color(BACKGROUND)
        .with_hotkeys_zoom(true)
        .with_initialization_script(NO_BROWSER_MENU)
        .with_ipc_handler(move |request| {
            let _ = match request.body().as_str() {
                "asking" => from_page.send_event(Msg::Asking),
                "stayed" => from_page.send_event(Msg::Stayed),
                _ => Ok(()),
            };
        })
        .with_navigation_handler(move |to| {
            if to == leave {
                let _ = from_navigation.send_event(Msg::Close);
                return false;
            }
            to.starts_with(&home)
        })
        .with_new_window_req_handler(|_, _| NewWindowResponse::Deny)
        .build(&window)
        .map_err(|e| failed(&e))?;
    folder.shown_at(&(window.hwnd() as isize).to_string());

    let mut asking = false;
    let mut no_answer_at: Option<Instant> = None;
    events.run(move |event, _, flow| {
        let close = match event {
            Event::WindowEvent { event: WindowEvent::CloseRequested, .. } => {
                // A second click while the page asks changes nothing.
                if !asking && no_answer_at.is_none() {
                    no_answer_at = Some(Instant::now() + ANSWER_WITHIN);
                    let _ = page.evaluate_script(ASK);
                }
                false
            }
            Event::UserEvent(Msg::Asking) => {
                asking = true;
                no_answer_at = None;
                false
            }
            Event::UserEvent(Msg::Stayed) => {
                asking = false;
                false
            }
            Event::UserEvent(Msg::Close) => true,
            Event::NewEvents(StartCause::ResumeTimeReached { .. }) => {
                no_answer_at.is_some_and(|t| t <= Instant::now())
            }
            // Also when Windows shuts down.
            Event::LoopDestroyed => {
                server.stop();
                return;
            }
            _ => false,
        };
        *flow = if close {
            // Gone at once; the training is saved behind it.
            window.set_visible(false);
            folder.not_shown();
            server.stop();
            ControlFlow::Exit
        } else {
            no_answer_at.map_or(ControlFlow::Wait, ControlFlow::WaitUntil)
        };
    })
}
