//! Tobor's folder, and that only one Tobor uses it at a time.

use crate::win32;
use std::ffi::OsString;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, Write};
use std::os::windows::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

const FILE_SHARE_READ: u32 = 1;
const FILE_SHARE_WRITE: u32 = 2;
const ERROR_SHARING_VIOLATION: i32 = 32;
/// How long to wait for a Tobor that is still starting or closing. Closing
/// waits this long for the training to be saved ([`crate::server`]).
const PATIENCE: Duration = Duration::from_secs(35);

/// What the program was started with. Without options it is for somebody who
/// was given the file; `tobor.bat` gives all three.
#[derive(Debug, PartialEq)]
pub struct Options {
    /// `--folder DIR`, or `%LOCALAPPDATA%\Tobor`.
    folder: PathBuf,
    /// `--data-dir DIR`: robots, courses and brains, or `data` in the folder.
    data: Option<PathBuf>,
    /// `--port N`: this one or none.
    pub port: Option<u16>,
}

impl Options {
    pub fn from_args(mut args: impl Iterator<Item = OsString>) -> Result<Options, String> {
        let (mut folder, mut data, mut port) = (None, None, None);
        while let Some(option) = args.next() {
            let mut value = |what| args.next().ok_or(format!("{} needs {what}.", option.display()));
            if option == "--folder" {
                folder = Some(value("the name of a folder")?.into());
            } else if option == "--data-dir" {
                data = Some(value("the name of a folder")?.into());
            } else if option == "--port" {
                let n = value("a number")?;
                let n = n.to_str().and_then(|n| n.parse().ok()).filter(|n| *n != 0);
                port = Some(n.ok_or("--port needs a number from 1 to 65535.")?);
            } else {
                return Err(format!("Tobor doesn't know the option {}.", option.display()));
            }
        }
        let folder = folder
            .or_else(|| Some(Path::new(&std::env::var_os("LOCALAPPDATA")?).join("Tobor")))
            .ok_or("Windows doesn't say where programs keep their files (LOCALAPPDATA is not set).")?;
        Ok(Options { folder, data, port })
    }
}

/// The folder, held by this program until it ends. `open.lock` in it is kept
/// open so that no other Tobor can write to it, and says where this one is
/// shown: the number of its window, or the address open in the browser.
/// Empty while it starts or closes.
pub struct Folder {
    dir: PathBuf,
    data: PathBuf,
    lock: File,
}

impl Folder {
    /// Takes the folder. `None` if another Tobor has it: that one is brought
    /// to the front.
    pub fn claim(options: &Options) -> Result<Option<Folder>, String> {
        let dir = &options.folder;
        // The whole path: WebView2 takes a relative one from the program's own
        // folder, not from the current one.
        let dir = std::path::absolute(dir)
            .and_then(|full| fs::create_dir_all(&full).map(|()| full))
            .map_err(|e| format!("Tobor can't create its folder {}.\n\n{e}", dir.display()))?;
        let path = dir.join("open.lock");
        let since = Instant::now();
        let lock = loop {
            match OpenOptions::new()
                .write(true)
                .create(true)
                .truncate(false)
                .share_mode(FILE_SHARE_READ)
                .open(&path)
            {
                Ok(f) => break f,
                Err(e) if e.raw_os_error() == Some(ERROR_SHARING_VIOLATION) => {
                    if show_other(&path) {
                        return Ok(None);
                    }
                    if since.elapsed() > PATIENCE {
                        return Err("Tobor is still closing. Wait a moment, then open it again.".into());
                    }
                    std::thread::sleep(Duration::from_millis(100));
                }
                Err(e) => return Err(format!("Tobor can't write to its folder {}.\n\n{e}", dir.display())),
            }
        };
        let data = match &options.data {
            Some(data) => std::path::absolute(data).map_err(|e| e.to_string())?,
            None => dir.join("data"),
        };
        let folder = Folder { dir, data, lock };
        folder.not_shown();
        if let Ok(log) = File::create(folder.dir.join("log.txt")) {
            win32::log_to(log);
        }
        Ok(Some(folder))
    }

    /// Robots, courses and brains.
    pub fn data(&self) -> &Path {
        &self.data
    }

    /// What the window itself keeps, such as remembered choices.
    pub fn window(&self) -> PathBuf {
        self.dir.join("window")
    }

    pub fn shown_at(&self, place: &str) {
        self.not_shown();
        let _ = (&self.lock).write_all(place.as_bytes());
    }

    pub fn not_shown(&self) {
        let _ = self.lock.set_len(0);
        let _ = (&self.lock).rewind();
    }
}

/// Brings the Tobor that holds the lock to the front, if it is shown yet.
fn show_other(lock: &Path) -> bool {
    let mut place = String::new();
    let read = OpenOptions::new()
        .read(true)
        .share_mode(FILE_SHARE_READ | FILE_SHARE_WRITE)
        .open(lock)
        .and_then(|mut f| f.read_to_string(&mut place));
    if read.is_err() {
        return false;
    }
    if place.starts_with("http://") {
        win32::open_in_browser(&place);
        return true;
    }
    place.parse().is_ok_and(win32::bring_to_front)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn options() {
        let args = |a: &[&str]| {
            Options::from_args(a.iter().map(OsString::from).collect::<Vec<_>>().into_iter())
        };
        let none = args(&[]).unwrap();
        assert!(none.folder.ends_with("Tobor") && none.data.is_none() && none.port.is_none());
        assert_eq!(
            args(&["--port", "7743", "--folder", "x", "--data-dir", "y z"]).unwrap(),
            Options { folder: "x".into(), data: Some("y z".into()), port: Some(7743) }
        );
        for bad in [&["--folder"][..], &["--port"], &["--port", "0"], &["--port", "many"]] {
            assert!(args(bad).unwrap_err().contains(bad[0]), "{bad:?}");
        }
        assert!(args(&["robot.json"]).unwrap_err().contains("robot.json"));
    }

    /// The lock is held as long as the folder is, says where Tobor is shown,
    /// and is free again afterwards, also with something left in it.
    #[test]
    fn one_at_a_time() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("open.lock");
        let taken = || {
            OpenOptions::new().write(true).open(&path).err().and_then(|e| e.raw_os_error())
                == Some(ERROR_SHARING_VIOLATION)
        };
        let place = || {
            let mut s = String::new();
            let mut f = OpenOptions::new()
                .read(true)
                .share_mode(FILE_SHARE_READ | FILE_SHARE_WRITE)
                .open(&path)
                .unwrap();
            f.read_to_string(&mut s).unwrap();
            s
        };
        let lock = OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(false)
            .share_mode(FILE_SHARE_READ)
            .open(&path)
            .unwrap();
        let folder = Folder { dir: tmp.path().into(), data: tmp.path().join("data"), lock };
        assert!(taken());
        assert!(!show_other(&path), "nothing is shown yet");
        folder.shown_at("1234567");
        folder.shown_at("12");
        assert_eq!(place(), "12");
        folder.not_shown();
        assert_eq!(place(), "");
        drop(folder);
        assert!(!taken());
    }
}
