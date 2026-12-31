//! Where the server's own files come from: the web app and the starter
//! robots and courses.
//!
//! `tobor-server` reads them from folders, so a new build of the page shows
//! at the next reload. The Tobor app (`crates/app`) has them compiled in, so
//! it is a single file.

use axum::body::Bytes;
use std::fmt;
use std::io;
use std::path::PathBuf;

/// A folder, or files compiled into the program.
#[derive(Debug, Clone)]
pub enum Source {
    Dir(PathBuf),
    /// (name relative to the folder with `/` between its parts, contents)
    Files(&'static [(&'static str, &'static [u8])]),
}

impl Source {
    /// The file called `name` (`assets/x.js`); `None` if there is none. The
    /// caller makes sure that `name` cannot lead out of the folder.
    pub fn read(&self, name: &str) -> io::Result<Option<Bytes>> {
        match self {
            Source::Dir(dir) => {
                let path = dir.join(name);
                if name.is_empty() || !path.is_file() {
                    return Ok(None);
                }
                std::fs::read(path).map(|b| Some(b.into()))
            }
            Source::Files(files) => Ok(files
                .iter()
                .find(|(n, _)| *n == name)
                .map(|(_, b)| Bytes::from_static(b))),
        }
    }

    pub fn has(&self, name: &str) -> bool {
        match self {
            Source::Dir(dir) => dir.join(name).is_file(),
            Source::Files(files) => files.iter().any(|(n, _)| *n == name),
        }
    }

    /// The names of the files directly under `dir`, sorted; none if there is
    /// no such folder.
    pub fn list(&self, dir: &str) -> Vec<String> {
        let mut names: Vec<String> = match self {
            Source::Dir(root) => std::fs::read_dir(root.join(dir))
                .into_iter()
                .flatten()
                .filter_map(|e| Some(format!("{dir}/{}", e.ok()?.file_name().to_str()?)))
                .collect(),
            Source::Files(files) => files
                .iter()
                .filter(|(n, _)| n.rsplit_once('/').is_some_and(|(d, _)| d == dir))
                .map(|(n, _)| n.to_string())
                .collect(),
        };
        names.sort();
        names
    }
}

impl fmt::Display for Source {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Source::Dir(dir) => dir.display().fmt(f),
            Source::Files(_) => f.write_str("(built in)"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Source;

    const FILES: Source = Source::Files(&[
        ("index.html", b"page"),
        ("robots/b.json", b"{}"),
        ("robots/a.json", b"[]"),
        ("robots/old/c.json", b""),
    ]);

    /// The same files in a folder and compiled in behave the same.
    #[test]
    fn a_folder_and_built_in_files_agree() {
        let tmp = tempfile::tempdir().unwrap();
        let Source::Files(files) = FILES else { unreachable!() };
        for (name, bytes) in files {
            let p = tmp.path().join(name);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(p, bytes).unwrap();
        }
        for s in [FILES, Source::Dir(tmp.path().to_path_buf())] {
            assert_eq!(s.read("index.html").unwrap().unwrap(), "page", "{s}");
            assert_eq!(s.read("robots/a.json").unwrap().unwrap(), "[]", "{s}");
            for none in ["", "robots", "robots/x.json", "a.json"] {
                assert!(s.read(none).unwrap().is_none(), "{s}: {none:?}");
                assert!(!s.has(none), "{s}: {none:?}");
            }
            let robots = s.list("robots").into_iter().filter(|n| n.ends_with(".json"));
            assert_eq!(robots.collect::<Vec<_>>(), ["robots/a.json", "robots/b.json"], "{s}");
            assert!(s.list("courses").is_empty(), "{s}");
        }
    }
}
