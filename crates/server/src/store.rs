//! On-disk library: robots and courses as pretty JSON files.
//!
//! Layout: `<data-dir>/robots/<id>.json` and `<data-dir>/courses/<id>.json`.
//! Ids are client-chosen and checked by [`check_id`] before they ever touch a
//! path. Writes go to a temporary file in the same directory and are then
//! renamed over the target, so a crash never leaves a half-written spec.

use serde::Serialize;
use serde::de::DeserializeOwned;
use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use tobor_model::{CourseSpec, RobotSpec};

/// Longest accepted id, in bytes.
pub const MAX_ID_LEN: usize = 64;

/// True if `id` is a safe library id: 1–64 ASCII letters, digits, `-` or `_`
/// (the same rule the web client's local backend applies). This excludes
/// path separators, dots (so no `..`) and drive letters. Windows reserved
/// device names (`con`, `nul`, `com1`, ...) are rejected too, since they
/// cannot be used as file names there.
pub fn check_id(id: &str) -> bool {
    if id.is_empty() || id.len() > MAX_ID_LEN {
        return false;
    }
    if !id
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
    {
        return false;
    }
    // Windows reserved device names cannot be used as file stems.
    const RESERVED: [&str; 4] = ["con", "prn", "aux", "nul"];
    let lower = id.to_ascii_lowercase();
    if RESERVED.contains(&lower.as_str()) {
        return false;
    }
    if (lower.starts_with("com") || lower.starts_with("lpt"))
        && lower.len() == 4
        && lower.as_bytes()[3].is_ascii_digit()
    {
        return false;
    }
    true
}

/// A spec type stored in the library.
pub trait Spec: Serialize + DeserializeOwned + Clone + Send + Sync + 'static {
    /// Directory name under the data dir, also used in messages.
    const DIR: &'static str;
    /// Singular noun for messages.
    const NOUN: &'static str;
    fn id(&self) -> &str;
    fn name(&self) -> &str;
}

impl Spec for RobotSpec {
    const DIR: &'static str = "robots";
    const NOUN: &'static str = "robot";
    fn id(&self) -> &str {
        &self.id
    }
    fn name(&self) -> &str {
        &self.name
    }
}

impl Spec for CourseSpec {
    const DIR: &'static str = "courses";
    const NOUN: &'static str = "course";
    fn id(&self) -> &str {
        &self.id
    }
    fn name(&self) -> &str {
        &self.name
    }
}

/// One directory of specs of type `T`.
pub struct Collection<T> {
    dir: PathBuf,
    /// Serialises writers and deleters within this process.
    lock: Mutex<()>,
    _t: std::marker::PhantomData<fn() -> T>,
}

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Writes `bytes` to `path` atomically (temp file in the same directory, then
/// rename).
pub fn write_atomic(path: &Path, bytes: &[u8]) -> io::Result<()> {
    let dir = path.parent().unwrap_or(Path::new("."));
    let stem = path
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    let n = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let tmp = dir.join(format!(".{stem}.{}.{n}.tmp", std::process::id()));
    let result = (|| {
        let mut f = fs::File::create(&tmp)?;
        f.write_all(bytes)?;
        f.sync_all()?;
        drop(f);
        fs::rename(&tmp, path)
    })();
    if result.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    result
}

impl<T: Spec> Collection<T> {
    /// Opens (creating if needed) `<data_dir>/<T::DIR>`. If the directory
    /// holds no specs, it is seeded with every valid `*.json` spec in
    /// `<presets_dir>/<T::DIR>`. Returns the collection and how many presets
    /// were seeded.
    pub fn open(data_dir: &Path, presets_dir: &Path) -> io::Result<(Self, usize)> {
        let dir = data_dir.join(T::DIR);
        fs::create_dir_all(&dir)?;
        let c = Collection {
            dir,
            lock: Mutex::new(()),
            _t: std::marker::PhantomData,
        };
        let mut seeded = 0;
        if c.json_files()?.is_empty() {
            let src = presets_dir.join(T::DIR);
            if let Ok(entries) = fs::read_dir(&src) {
                let mut paths: Vec<PathBuf> = entries
                    .filter_map(|e| e.ok().map(|e| e.path()))
                    .filter(|p| p.extension().is_some_and(|x| x == "json"))
                    .collect();
                paths.sort();
                for p in paths {
                    let parsed = fs::read(&p)
                        .ok()
                        .and_then(|b| serde_json::from_slice::<T>(&b).ok());
                    match parsed {
                        Some(spec) if check_id(spec.id()) => {
                            c.put(&spec)?;
                            seeded += 1;
                        }
                        _ => eprintln!(
                            "tobor-server: skipping preset {} (not a valid {})",
                            p.display(),
                            T::NOUN
                        ),
                    }
                }
            }
        }
        Ok((c, seeded))
    }

    fn json_files(&self) -> io::Result<Vec<PathBuf>> {
        let mut out = Vec::new();
        for e in fs::read_dir(&self.dir)? {
            let p = e?.path();
            let is_spec = p.extension().is_some_and(|x| x == "json")
                && p
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .is_some_and(check_id);
            if is_spec && p.is_file() {
                out.push(p);
            }
        }
        Ok(out)
    }

    fn path(&self, id: &str) -> PathBuf {
        debug_assert!(check_id(id));
        self.dir.join(format!("{id}.json"))
    }

    /// Every readable spec, sorted by name (case-insensitive), then id.
    /// Files that do not parse are skipped with a log line.
    pub fn list(&self) -> io::Result<Vec<T>> {
        let mut out = Vec::new();
        for p in self.json_files()? {
            match fs::read(&p).map(|b| serde_json::from_slice::<T>(&b)) {
                Ok(Ok(spec)) => out.push(spec),
                Ok(Err(e)) => eprintln!("tobor-server: ignoring {}: {e}", p.display()),
                Err(e) => eprintln!("tobor-server: cannot read {}: {e}", p.display()),
            }
        }
        out.sort_by(|a, b| {
            a.name()
                .to_lowercase()
                .cmp(&b.name().to_lowercase())
                .then_with(|| a.id().cmp(b.id()))
        });
        Ok(out)
    }

    /// The spec with this id; `Ok(None)` if there is none. `id` must pass
    /// [`check_id`].
    pub fn get(&self, id: &str) -> io::Result<Option<T>> {
        match fs::read(self.path(id)) {
            Ok(bytes) => serde_json::from_slice(&bytes)
                .map(Some)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e)),
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(e),
        }
    }

    /// Creates or replaces a spec. Its id must pass [`check_id`].
    pub fn put(&self, spec: &T) -> io::Result<()> {
        let mut bytes = serde_json::to_vec_pretty(spec).map_err(io::Error::other)?;
        bytes.push(b'\n');
        let _g = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        write_atomic(&self.path(spec.id()), &bytes)
    }

    /// Deletes a spec; `Ok(false)` if it did not exist.
    pub fn delete(&self, id: &str) -> io::Result<bool> {
        let _g = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        match fs::remove_file(self.path(id)) {
            Ok(()) => Ok(true),
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(false),
            Err(e) => Err(e),
        }
    }
}

/// The whole library.
pub struct Library {
    pub robots: Collection<RobotSpec>,
    pub courses: Collection<CourseSpec>,
}

impl Library {
    pub fn open(data_dir: &Path, presets_dir: &Path) -> io::Result<Library> {
        let (robots, nr) = Collection::open(data_dir, presets_dir)?;
        let (courses, nc) = Collection::open(data_dir, presets_dir)?;
        if nr + nc > 0 {
            eprintln!(
                "tobor-server: seeded the library with {nr} robot(s) and {nc} course(s) from {}",
                presets_dir.display()
            );
        }
        Ok(Library { robots, courses })
    }
}

#[cfg(test)]
mod tests {
    use super::check_id;

    #[test]
    fn ids() {
        for ok in ["rover", "my-robot_2", "A", &"x".repeat(64), "console", "com", "com10"] {
            assert!(check_id(ok), "{ok}");
        }
        for bad in [
            "", "..", "../x", "a/b", "a\\b", "a.b", "c:", "x y", "é", "con", "NUL", "com1",
            "LPT9", &"x".repeat(65),
        ] {
            assert!(!check_id(bad), "{bad}");
        }
    }
}
