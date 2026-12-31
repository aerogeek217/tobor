//! The few Windows functions that need no package.

use std::ffi::{OsStr, c_void};
use std::fs::File;
use std::io::{PipeWriter, Read, Write};
use std::os::windows::ffi::OsStrExt;
use std::os::windows::io::AsRawHandle;
use std::ptr::null_mut;
use std::sync::Mutex;
use std::thread::JoinHandle;

type Handle = *mut c_void;

#[link(name = "user32")]
unsafe extern "system" {
    fn MessageBoxW(owner: Handle, text: *const u16, title: *const u16, kind: u32) -> i32;
    fn IsWindowVisible(window: Handle) -> i32;
    fn IsIconic(window: Handle) -> i32;
    fn ShowWindow(window: Handle, how: i32) -> i32;
    fn SetForegroundWindow(window: Handle) -> i32;
}

#[link(name = "shell32")]
unsafe extern "system" {
    fn ShellExecuteW(
        owner: Handle,
        verb: *const u16,
        what: *const u16,
        parameters: *const u16,
        dir: *const u16,
        show: i32,
    ) -> Handle;
}

#[link(name = "kernel32")]
unsafe extern "system" {
    fn SetStdHandle(which: u32, handle: Handle) -> i32;
}

fn wide(s: &str) -> Vec<u16> {
    OsStr::new(s).encode_wide().chain([0]).collect()
}

/// Shows a message and waits until it is closed.
pub fn message(title: &str, text: &str) {
    const MB_ICONINFORMATION: u32 = 0x40;
    const MB_SETFOREGROUND: u32 = 0x1_0000;
    // SAFETY: both texts end with 0 and outlive the call.
    unsafe {
        MessageBoxW(
            null_mut(),
            wide(text).as_ptr(),
            wide(title).as_ptr(),
            MB_ICONINFORMATION | MB_SETFOREGROUND,
        );
    }
}

pub fn open_in_browser(url: &str) {
    const SW_SHOWNORMAL: i32 = 1;
    // SAFETY: the texts end with 0 and outlive the call; the rest may be null.
    unsafe {
        ShellExecuteW(
            null_mut(),
            wide("open").as_ptr(),
            wide(url).as_ptr(),
            null_mut(),
            null_mut(),
            SW_SHOWNORMAL,
        );
    }
}

/// Brings a window of another program to the front. False if it isn't shown.
pub fn bring_to_front(window: isize) -> bool {
    const SW_RESTORE: i32 = 9;
    let window = window as Handle;
    // SAFETY: Windows checks the number; one that is no window is refused.
    unsafe {
        if IsWindowVisible(window) == 0 {
            return false;
        }
        if IsIconic(window) != 0 {
            ShowWindow(window, SW_RESTORE);
        }
        SetForegroundWindow(window);
    }
    true
}

const STD_ERROR_HANDLE: u32 = -12i32 as u32;
static LOG: Mutex<Option<(PipeWriter, JoinHandle<()>)>> = Mutex::new(None);

/// From now on `eprintln!` and panics write to `log`: this program has no
/// console. They go through a pipe, because `eprintln!` panics when it cannot
/// write, and a full disk must not end a training.
pub fn log_to(mut log: File) {
    let Ok((mut lines, stderr)) = std::io::pipe() else { return };
    let writing = std::thread::spawn(move || {
        let mut buf = [0; 4096];
        while let Ok(n @ 1..) = lines.read(&mut buf) {
            let _ = log.write_all(&buf[..n]);
        }
    });
    // SAFETY: the handle is valid, and stays open until `end_log` takes it back.
    unsafe {
        SetStdHandle(STD_ERROR_HANDLE, stderr.as_raw_handle());
    }
    *LOG.lock().unwrap() = Some((stderr, writing));
}

/// Waits until everything is in the log. What comes later is dropped.
pub fn end_log() {
    if let Some((stderr, writing)) = LOG.lock().unwrap().take() {
        // SAFETY: without a handle, `eprintln!` does nothing.
        unsafe {
            SetStdHandle(STD_ERROR_HANDLE, null_mut());
        }
        drop(stderr);
        let _ = writing.join();
    }
}

/// Asks a question that is answered with Yes or No.
pub fn ask(title: &str, text: &str) -> bool {
    const MB_YESNO: u32 = 0x4;
    const MB_ICONWARNING: u32 = 0x30;
    const MB_DEFBUTTON2: u32 = 0x100;
    const MB_SETFOREGROUND: u32 = 0x1_0000;
    const IDYES: i32 = 6;
    // SAFETY: both texts end with 0 and outlive the call.
    unsafe {
        MessageBoxW(
            null_mut(),
            wide(text).as_ptr(),
            wide(title).as_ptr(),
            MB_YESNO | MB_ICONWARNING | MB_DEFBUTTON2 | MB_SETFOREGROUND,
        ) == IDYES
    }
}
