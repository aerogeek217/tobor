//! Tobor's window.

use crate::folder::Folder;
use crate::server::Server;
use crate::win32;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tao::dpi::{LogicalSize, PhysicalPosition};
use tao::event::{Event, StartCause, WindowEvent};
use tao::event_loop::{ControlFlow, EventLoopBuilder, EventLoopProxy};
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
///
/// Something else can be in the way: the page has crashed, is busy, or waits
/// for the answer to another question. Then Windows asks instead, because
/// there may be unsaved changes.
const LEAVE: &str = "/leave";
const ANSWER_WITHIN: Duration = Duration::from_secs(3);

enum Msg {
    /// The page asks about unsaved changes, if there are any.
    Asking,
    /// The answer was to stay.
    Stay,
    Close,
}

#[derive(Clone, Copy)]
enum Closing {
    No,
    /// The page was told, and has not answered yet.
    Told(Instant),
    /// The page's question is open.
    Asking(Instant),
    /// The question of Windows is open.
    WindowsAsks,
}

/// Tells the page to leave. A page that comes to it too late does nothing:
/// by then Windows has asked.
fn tell(leave: &str) -> String {
    let until = SystemTime::now() + ANSWER_WITHIN;
    let until = until.duration_since(UNIX_EPOCH).map_or(0, |t| t.as_millis());
    format!(
        "if (Date.now() < {until}) {{ window.ipc.postMessage('asking'); location.href = '{leave}'; \
         setTimeout(() => window.ipc.postMessage('stayed'), 300); }}"
    )
}

/// Asks in a window of its own, and sends the answer.
fn windows_asks(answer: EventLoopProxy<Msg>) -> Closing {
    std::thread::spawn(move || {
        let close = win32::ask(
            "Close Tobor?",
            "Tobor's window hasn't answered. Close it anyway?\n\n\
             Changes in an editor that you haven't saved would be lost. \
             A training is saved.",
        );
        let _ = answer.send_event(if close { Msg::Close } else { Msg::Stay });
    });
    Closing::WindowsAsks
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
    let (from_page, from_navigation, answer) =
        (events.create_proxy(), events.create_proxy(), events.create_proxy());
    let home = format!("{}/", server.url);
    let leave = format!("{}{LEAVE}", server.url);
    let left = leave.clone();
    let page = WebViewBuilder::new_with_web_context(&mut context)
        .with_url(&home)
        .with_background_color(BACKGROUND)
        .with_hotkeys_zoom(true)
        .with_initialization_script(NO_BROWSER_MENU)
        .with_ipc_handler(move |request| {
            let _ = match request.body().as_str() {
                "asking" => from_page.send_event(Msg::Asking),
                "stayed" => from_page.send_event(Msg::Stay),
                _ => Ok(()),
            };
        })
        .with_navigation_handler(move |to| {
            if to == left {
                let _ = from_navigation.send_event(Msg::Close);
                return false;
            }
            to.starts_with(&home)
        })
        .with_new_window_req_handler(|_, _| NewWindowResponse::Deny)
        .build(&window)
        .map_err(|e| failed(&e))?;
    folder.shown_at(&(window.hwnd() as isize).to_string());

    let mut closing = Closing::No;
    events.run(move |event, _, flow| {
        let mut close = false;
        match (event, closing) {
            (Event::WindowEvent { event: WindowEvent::CloseRequested, .. }, now) => match now {
                Closing::No => {
                    let _ = page.evaluate_script(&tell(&leave));
                    closing = Closing::Told(Instant::now());
                }
                // Clicked again long after the page began to ask: it may have
                // crashed since.
                Closing::Asking(since) if since.elapsed() > ANSWER_WITHIN => {
                    closing = windows_asks(answer.clone());
                }
                _ => {}
            },
            (Event::UserEvent(Msg::Asking), Closing::Told(_)) => {
                closing = Closing::Asking(Instant::now());
            }
            (Event::UserEvent(Msg::Stay), _) => closing = Closing::No,
            (Event::UserEvent(Msg::Close), _) => close = true,
            (Event::NewEvents(StartCause::ResumeTimeReached { .. }), Closing::Told(since))
                if since.elapsed() >= ANSWER_WITHIN =>
            {
                closing = windows_asks(answer.clone());
            }
            // Also when Windows shuts down.
            (Event::LoopDestroyed, _) => {
                server.stop();
                win32::end_log();
                return;
            }
            _ => {}
        }
        *flow = if close {
            // Gone at once; the training is saved behind it.
            window.set_visible(false);
            folder.not_shown();
            server.stop();
            ControlFlow::Exit
        } else {
            match closing {
                Closing::Told(since) => ControlFlow::WaitUntil(since + ANSWER_WITHIN),
                _ => ControlFlow::Wait,
            }
        };
    })
}
