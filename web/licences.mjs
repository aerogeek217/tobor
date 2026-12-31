// Collects the licences of everything that is inside Tobor into
// licences/licences.txt, which the page shows under "Licences". A part of
// `vite build` (see vite.config.ts), which knows what the page is made of.
//
// It reads what cargo, npm and Rust say about the packages and the licence
// files that they bring along. licences/ has the texts that no package brings.
//
// If something is missing, or a package may not be passed on, it says so.
// With LICENCES_REQUIRED set, as in build-app.ps1, the build then stops.
//
// Not in the list: Microsoft's C runtime, which is linked in. Its terms let
// programs carry it and ask for no text.
import { execFileSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const WEB = path.dirname(fileURLToPath(import.meta.url));
const OWN = path.join(WEB, "licences");
const TARGET = "x86_64-pc-windows-msvc";

/** Licences under which the program may be passed on, with their text. */
const FINE = new Set(["MIT", "MIT-0", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause", "ISC", "Zlib", "BSL-1.0", "Unicode-3.0", "Unlicense", "CC0-1.0", "OFL-1.1"]);

/** Texts that a package needs and doesn't bring as a file. With a name and a
 * licence of their own if they are about somebody else's part in it. */
const EXTRA = {
  "ts-rs": ["ts-rs.txt"],
  "ts-rs-macros": ["ts-rs.txt"],
  "webview2-com": ["webview2-rs.txt"],
  "webview2-com-macros": ["webview2-rs.txt"],
  "webview2-com-sys": [
    "webview2-rs.txt",
    ["webview2-loader.txt", "Microsoft's WebView2 loader", "BSD-3-Clause"],
    ["webview2-loader-notice.txt", "Microsoft's WebView2 loader, about parts of others", "see below"],
  ],
  // Only in a comment of its source.
  tao: [["tao-w3c.txt", "the names of the keys in tao", "W3C Software License"]],
};

/** The parts of Rust's standard library that are Rust's own. */
const RUSTS_OWN = /^(alloc|compiler_builtins|core|panic_\w+|proc_macro|profiler_builtins|rustc_std_workspace_\w+|std|std_detect|sysroot|test|unwind)$/;

/** Folders of a package that don't get into a program. */
const NOT_BUILT = new Set(["tests", "test", "examples", "benches", "fuzz", "target", "node_modules", ".git"]);

const LICENCE_FILE = /^(licen[sc]e|copying|copyright|notice|unlicense|third.?party)/i;

let problems = [];
/** Text -> who uses it. Many packages share one text word for word. */
let texts = new Map();

function add(who, licence, text) {
  const clean = text.replaceAll("\r", "").replace(/[ \t]+$/gm, "").replace(/^\n+|\n+$/g, "");
  const key = clean.replace(/\s+/g, " ");
  const entry = texts.get(key) ?? { text: clean, who: new Map() };
  entry.who.set(who, licence);
  texts.set(key, entry);
}

const read = (...p) => fs.readFileSync(path.join(...p), "utf8");
const run = (cmd, args) => execFileSync(cmd, args, { cwd: path.join(WEB, ".."), encoding: "utf8", maxBuffer: 1 << 28, stdio: ["ignore", "pipe", "pipe"] });

/** Whether an expression such as `(MIT OR Apache-2.0) AND Unicode-3.0` lets it be passed on. */
export function isFine(expression) {
  const words = expression.replaceAll("/", " OR ").match(/[()]|[\w.+-]+/g) ?? [];
  const one = () => {
    const w = words.shift();
    if (w !== "(") {
      // An exception only ever allows more.
      if (words[0] === "WITH" && /exception/i.test(words[1])) words.splice(0, 2);
      return FINE.has(w);
    }
    const inside = either();
    return words.shift() === ")" && inside;
  };
  const all = () => {
    let ok = one();
    while (words[0] === "AND") ok = (words.shift(), one()) && ok;
    return ok;
  };
  function either() {
    let ok = all();
    while (words[0] === "OR") ok = (words.shift(), all()) || ok;
    return ok;
  }
  return either() && words.length === 0;
}

function addPackage(name, version, licence, dir) {
  const who = `${name} ${version}`;
  if (!licence || !isFine(licence)) problems.push(`${who} may not be passed on as it is: its licence is ${licence || "not given"}`);
  let found = licenceFiles(dir).map((f) => read(f));
  // Of "MIT or Apache", the short one is enough.
  const isMit = (t) => /Permission is hereby granted, free of charge/.test(t);
  if (/MIT( OR |\/)Apache-2\.0|Apache-2\.0( OR |\/)MIT/.test(licence) && found.some(isMit)) found = found.filter((t) => !/^\s*Apache License\s+Version 2\.0/.test(t));
  for (const extra of EXTRA[name] ?? []) {
    const [file, part, theirs] = [extra].flat();
    if (part) add(part, theirs, read(OWN, file));
    else found.push(read(OWN, file));
  }
  if (found.length === 0) problems.push(`${who} brings no licence text; add it to web/licences`);
  for (const t of found) add(who, licence, t);
}

/** Also those in its folders, where the code of others may be. */
function licenceFiles(dir) {
  return fs.readdirSync(dir, { withFileTypes: true }).flatMap((e) => {
    if (e.isDirectory()) return NOT_BUILT.has(e.name) ? [] : licenceFiles(path.join(dir, e.name));
    return LICENCE_FILE.test(e.name) && !/\.(spdx|rs|[ch])$/.test(e.name) ? [path.join(dir, e.name)] : [];
  });
}

function crates() {
  const shown = run("cargo", ["tree", "-p", "tobor-app", "--target", TARGET, "-e", "normal", "--prefix", "none", "-f", "{p}"]);
  const used = new Set(shown.split("\n").map((l) => l.trim().split(" ").slice(0, 2).join(" ")).filter(Boolean));
  const { packages } = JSON.parse(run("cargo", ["metadata", "--format-version", "1", "--filter-platform", TARGET]));
  for (const p of packages) {
    if (used.delete(`${p.name} v${p.version}`) && !p.name.startsWith("tobor-")) addPackage(p.name, p.version, p.license, path.dirname(p.manifest_path));
  }
  for (const left of used) problems.push(`cargo says nothing about ${left}`);
}

/** `modules` are the files that Vite put into the page, `fonts` its typefaces. */
function page(modules, fonts) {
  const dirs = new Set();
  for (const id of modules) {
    // Vite's own ones, which are no files, begin with \0; some have a path after it.
    let file = id.replace(/^\0/, "").split("?")[0];
    if (!id.startsWith("\0")) file = path.resolve(WEB, file);
    file = file.replaceAll("\\", "/");
    const inPackage = file.match(/^(.*\/node_modules\/(?:@[^/]+\/)?[^/]+)\//);
    if (inPackage) dirs.add(inPackage[1]);
    else if (/^\0(vite\/|commonjs)/.test(id)) dirs.add(path.join(WEB, "node_modules/vite"));
    else if (!file.startsWith(path.join(WEB, "..").replaceAll("\\", "/") + "/")) problems.push(`nobody knows where ${JSON.stringify(id)} in the page comes from`);
  }
  for (const dir of dirs) {
    const info = JSON.parse(read(dir, "package.json"));
    if (info.name === "vite") vite(info, dir);
    else addPackage(info.name, info.version, info.license, dir);
  }
  const texts = fs.readdirSync(OWN).filter((f) => f.endsWith("-OFL.txt"));
  for (const font of fonts) {
    const f = texts.find((f) => path.basename(font).startsWith(f.replace("-OFL.txt", "-").toLowerCase()));
    if (f) add(`the typeface ${f.replace("-OFL.txt", "").replaceAll("-", " ")}`, "OFL-1.1", read(OWN, f));
    else problems.push(`the typeface ${path.basename(font)} has no licence text; add it to web/licences`);
  }
}

/** Vite adds a few lines of its own and of a Rollup plugin. Its licence file
 * is mostly about what it needs itself. */
function vite(info, dir) {
  const all = read(dir, "LICENSE.md").replaceAll("\r", "");
  const own = all.split("# Licenses of bundled dependencies")[0];
  const plugin = all.split(/^## /m).find((s) => s.split("\n")[0].includes("@rollup/plugin-commonjs"));
  if (!/MIT License/.test(own) || !plugin) throw new Error("Vite's licence file looks different now");
  add(`vite ${info.version}`, info.license, own.slice(own.indexOf("MIT License")));
  add("@rollup/plugin-commonjs", "MIT", plugin.split("\n").filter((l) => l.startsWith(">")).map((l) => l.replace(/^> ?/, "")).join("\n"));
}

/** Rust comes with one long page about its standard library. */
function standardLibrary() {
  const docs = path.join(run("rustc", ["--print", "sysroot"]).trim(), "share/doc/rust");
  const page = read(docs, "COPYRIGHT-library.html");
  const plain = (h) => h.replace(/<[^>]+>/g, "").replace(/&#(\d+);/g, (_, n) => String.fromCodePoint(n)).replaceAll("&lt;", "<").replaceAll("&gt;", ">").replaceAll("&quot;", '"').replaceAll("&amp;", "&");
  const [inside, others] = page.slice(page.indexOf('id="in-tree-files">')).split('id="out-of-tree-dependencies"');
  const parts = [...inside.matchAll(/<code>(.*?)<\/code>|<b>(License|Copyright):<\/b>(.*?)<\/p>/g)].map((m) => (m[1] ? `\n${plain(m[1])}` : `  ${m[2]}: ${plain(m[3]).trim()}`));
  if (!others || parts.length < 3) throw new Error("Rust's page about its licences looks different now");
  const who = `Rust's standard library ${run("rustc", ["--version"]).split(" ")[1]}`;
  add(who, "MIT OR Apache-2.0", `The files of the library and who holds the copyright:\n${parts.join("\n")}`);
  for (const f of ["MIT.txt", "Apache-2.0.txt", "LLVM-exception.txt", "Unicode-3.0.txt"]) add(who, "MIT OR Apache-2.0", read(docs, "licenses", f));
  // The page is about every system. What is there for this one:
  const here = fs.readdirSync(run("rustc", ["--print", "target-libdir", "--target", TARGET]).trim()).map((f) => f.match(/^lib(\w+)-[0-9a-f]+\.rlib$/)?.[1]);
  const wanted = new Set(here.filter((n) => n && !RUSTS_OWN.test(n)));
  if (here.filter(Boolean).length < 5) throw new Error("Rust's library is kept somewhere else now");
  const missing = new Set(wanted);
  for (const part of others.split("<h3>").slice(1)) {
    const name = part.match(/([\w-]+?)-\d[^<]*<\/h3>/)?.[1].replaceAll("-", "_");
    if (!wanted.has(name)) continue;
    const licence = plain(part.match(/License:<\/b>(.*?)<\/p>/)?.[1] ?? "").trim();
    for (const [, file, text] of part.matchAll(/<code>([^<]*)<\/code><\/summary>\s*<pre>([\s\S]*?)<\/pre>/g)) {
      if (!/apache/i.test(file) || !/MIT/.test(licence)) {
        add(`${name} (in Rust's standard library)`, licence, plain(text));
        missing.delete(name);
      }
    }
  }
  for (const name of missing) problems.push(`${name}, a part of Rust's standard library, has no licence text on Rust's page`);
}

function list() {
  const line = "=".repeat(78);
  const entries = [...texts.values()].map((e) => ({ ...e, names: [...e.who.keys()].sort((a, b) => a.localeCompare(b)) }));
  entries.sort((a, b) => b.names.length - a.names.length || a.names[0].localeCompare(b.names[0]));
  const out = ["Tobor", "", read(WEB, "../LICENSE").replaceAll("\r", "").trim(), ""];
  for (const e of entries) out.push(line, ...wrap(e.names.join(", ")), `Licence: ${[...new Set(e.who.values())].join("; ")}`, line, "", e.text, "");
  return { text: out.join("\n"), parts: new Set(entries.flatMap((e) => e.names)).size };
}

function wrap(s) {
  const lines = [""];
  for (const w of s.split(" ")) {
    if ((lines.at(-1) + " " + w).length > 78) lines.push(w);
    else lines[lines.length - 1] += (lines.at(-1) ? " " : "") + w;
  }
  return lines;
}

export function collect(modules, fonts) {
  problems = [];
  texts = new Map();
  for (const part of [crates, () => page(modules, fonts), standardLibrary]) {
    try {
      part();
    } catch (e) {
      problems.push(String(e.stderr || e.message).trim());
    }
  }
  return { ...list(), texts: texts.size, problems };
}

/** The plugin for Vite. */
export function licences() {
  return {
    name: "tobor-licences",
    apply: "build",
    generateBundle(_, bundle) {
      const files = Object.values(bundle);
      const isFont = (f) => /\.(woff2?|ttf|otf)$/.test(f);
      const { text, parts, texts, problems } = collect(
        // The files read as well: a style sheet that another one imports is no
        // module, and a very small typeface becomes a part of the style sheet.
        new Set([...files.flatMap((f) => Object.keys(f.modules ?? {})), ...this.getWatchFiles()]),
        [...files.map((f) => f.fileName).filter(isFont), ...fs.readdirSync(path.join(WEB, "src/fonts")).filter(isFont)],
      );
      for (const p of problems) this.warn(`Licences: ${p}`);
      if (problems.length && process.env.LICENCES_REQUIRED) this.error("Tobor can't be passed on without these licences.");
      this.emitFile({ type: "asset", fileName: "licences/licences.txt", source: text });
      this.info(`Licences: ${parts} building blocks, ${texts} texts, ${Math.round(text.length / 1024)} KB`);
    },
  };
}
