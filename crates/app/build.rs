//! Compiles the web app (`web/dist`) and the starter robots and courses
//! (`presets`) into the program, and gives the Windows program its icon.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::{env, fs};

fn main() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let mut code = String::new();
    // No web/dist yet is fine for `cargo test`: the window then says how to
    // build it. build-app.ps1 always builds it first.
    for (name, dir) in [("WEB", "web/dist"), ("PRESETS", "presets")] {
        let dir = root.join(dir);
        println!("cargo::rerun-if-changed={}", dir.display());
        let mut files = Vec::new();
        collect(&dir, "", &mut files);
        files.sort();
        writeln!(code, "pub static {name}: &[(&str, &[u8])] = &[").unwrap();
        for (name, path) in files {
            writeln!(code, "    ({name:?}, include_bytes!({path:?})),").unwrap();
        }
        writeln!(code, "];").unwrap();
    }
    fs::write(out.join("files.rs"), code).unwrap();

    println!("cargo::rerun-if-changed=tobor.ico");
    if env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows")
        && env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc")
    {
        let res = out.join("icon.res");
        fs::write(&res, icon_resource(&fs::read("tobor.ico").unwrap())).unwrap();
        println!("cargo::rustc-link-arg-bins={}", res.display());
    }
}

fn collect(dir: &Path, prefix: &str, out: &mut Vec<(String, PathBuf)>) {
    for e in fs::read_dir(dir).into_iter().flatten().flatten() {
        let name = format!("{prefix}{}", e.file_name().to_str().expect("a plain file name"));
        let path = e.path();
        if path.is_dir() {
            collect(&path, &format!("{name}/"), out);
        } else {
            out.push((name, fs::canonicalize(path).unwrap()));
        }
    }
}

/// An `.ico` file as a compiled Windows resource (`.res`), which the linker
/// takes as it is: one resource for each picture and one that lists them,
/// number 1. The two formats differ only in how a picture is found, by its
/// place in the file or by its number.
fn icon_resource(ico: &[u8]) -> Vec<u8> {
    const RT_ICON: u16 = 3;
    const RT_GROUP_ICON: u16 = 14;
    let u16_at = |i: usize| u16::from_le_bytes(ico[i..i + 2].try_into().unwrap());
    let u32_at = |i: usize| u32::from_le_bytes(ico[i..i + 4].try_into().unwrap()) as usize;
    let mut res = Vec::new();
    add(&mut res, 0, 0, &[]); // every .res file starts with an empty entry
    let mut group = ico[..6].to_vec();
    for i in 0..u16_at(4) {
        let entry = 6 + 16 * i as usize;
        let (size, at) = (u32_at(entry + 8), u32_at(entry + 12));
        add(&mut res, RT_ICON, i + 1, &ico[at..at + size]);
        group.extend(&ico[entry..entry + 12]);
        group.extend((i + 1).to_le_bytes());
    }
    add(&mut res, RT_GROUP_ICON, 1, &group);
    res
}

fn add(res: &mut Vec<u8>, kind: u16, number: u16, data: &[u8]) {
    res.extend((data.len() as u32).to_le_bytes());
    res.extend(32u32.to_le_bytes()); // size of this header
    for id in [kind, number] {
        res.extend(0xffffu16.to_le_bytes()); // a number, not a name
        res.extend(id.to_le_bytes());
    }
    res.extend([0; 16]); // version, flags, language: none
    res.extend(data);
    res.resize(res.len().next_multiple_of(4), 0);
}
