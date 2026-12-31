//! The few Windows functions that need no package.

use std::ffi::{OsStr, c_void};
use std::fs::File;
use std::os::windows::ffi::OsStrExt;
use std::os::windows::io::IntoRawHandle;
use std::ptr::null_mut;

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

/// From now on `eprintln!` and panics write to `log`: this program has no
/// console.
pub fn log_to(log: File) {
    const STD_ERROR_HANDLE: u32 = -12i32 as u32;
    // SAFETY: the handle is valid and stays open until the program ends.
    unsafe {
        SetStdHandle(STD_ERROR_HANDLE, log.into_raw_handle());
    }
}
