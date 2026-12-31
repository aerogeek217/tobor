// Collects the licences of everything that is inside Tobor into
// public/licences/licences.txt, which the page shows under "Licences".
// `npm run build` runs it, so the list belongs to what is being built.
//
// It reads what cargo and npm know about the packages and the licence files
// that they bring along. licences/ has the texts that no package brings.
//
// If something is missing, or a package may not be passed on, it says so.
// With LICENCES_REQUIRED set, as in build-app.ps1, the build then stops.
import { execFileSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const WEB = path.dirname(fileURLToPath(import.meta.url));
const OUT = path.join(WEB, "public/licences/licences.txt");
const TARGET = "x86_64-pc-windows-msvc";

/** Licences under which the program may be passed on, with their text. */
const FINE = new Set(["MIT", "MIT-0", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause", "ISC", "Zlib", "BSL-1.0", "Unicode-3.0", "Unlicense", "CC0-1.0", "OFL-1.1"]);

/** Packages without a licence file: the text from their repository. */
const FROM_REPOSITORY = {
  "ts-rs": "ts-rs.txt",
  "ts-rs-macros": "ts-rs.txt",
  "webview2-com": "webview2-rs.txt",
  "webview2-com-macros": "webview2-rs.txt",
  "webview2-com-sys": "webview2-rs.txt",
};

/** What Rust's standard library contains of others on Windows. */
const IN_STD = ["addr2line", "adler2", "cfg-if", "foldhash", "gimli", "hashbrown", "libm", "memchr", "miniz_oxide", "object", "rustc-demangle"];

const LICENCE_FILE = /^(licen[sc]e|copying|copyright|notice|unlicense)/i;

const problems = [];
/** Text -> who uses it. Many packages share one text word for word. */
const texts = new Map();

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
    if (w !== "(") return FINE.has(w);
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
  let files = [];
  for (const sub of ["", "c_src/mimalloc/v2", "c_src/mimalloc/v3"]) {
    const d = path.join(dir, sub);
    if (fs.existsSync(d)) files.push(...fs.readdirSync(d).filter((f) => LICENCE_FILE.test(f)).map((f) => path.join(d, f)));
  }
  files = files.filter((f) => fs.statSync(f).isFile() && !f.endsWith(".spdx"));
  let found = files.map((f) => read(f));
  // Of "MIT or Apache", the short one is enough.
  const isMit = (t) => /Permission is hereby granted, free of charge/.test(t);
  if (/MIT( OR |\/)Apache-2\.0|Apache-2\.0( OR |\/)MIT/.test(licence) && found.some(isMit)) found = found.filter((t) => !/Apache License\s+Version 2\.0/.test(t));
  if (FROM_REPOSITORY[name]) found.push(read(WEB, "licences", FROM_REPOSITORY[name]));
  if (found.length === 0) problems.push(`${who} brings no licence text; add it to web/licences`);
  for (const t of found) add(who, licence, t);
}

function crates() {
  const shown = run("cargo", ["tree", "-p", "tobor-app", "--target", TARGET, "-e", "normal", "--prefix", "none", "-f", "{p}"]);
  const used = new Set(shown.split("\n").map((l) => l.trim().split(" ").slice(0, 2).join(" ")).filter(Boolean));
  const { packages } = JSON.parse(run("cargo", ["metadata", "--format-version", "1", "--filter-platform", TARGET]));
  for (const p of packages) {
    if (used.delete(`${p.name} v${p.version}`) && p.source) addPackage(p.name, p.version, p.license, path.dirname(p.manifest_path));
  }
  for (const left of used) problems.push(`cargo says nothing about ${left}`);
  add("Microsoft's WebView2 loader", "BSD-3-Clause", read(WEB, "licences/webview2-loader.txt"));
}

function pagePackages() {
  const { packages } = JSON.parse(read(WEB, "package-lock.json"));
  for (const [where, p] of Object.entries(packages)) {
    if (!where || p.dev || p.devOptional || p.optional || !fs.existsSync(path.join(WEB, where))) continue;
    const info = JSON.parse(read(WEB, where, "package.json"));
    addPackage(info.name, info.version, info.license, path.join(WEB, where));
  }
  for (const f of fs.readdirSync(path.join(WEB, "public/licences")).filter((f) => f.endsWith("-OFL.txt"))) {
    add(`the typeface ${f.replace("-OFL.txt", "").replaceAll("-", " ")}`, "OFL-1.1", read(WEB, "public/licences", f));
  }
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
  for (const f of ["MIT.txt", "Apache-2.0.txt", "LLVM-exception.txt", "Unicode-3.0.txt"]) if (fs.existsSync(path.join(docs, "licenses", f))) add(who, "MIT OR Apache-2.0", read(docs, "licenses", f));
  for (const part of others.split("<h3>").slice(1)) {
    const [, name, version] = part.match(/([\w-]+?)-(\d[^<]*)<\/h3>/) ?? [];
    if (!IN_STD.includes(name)) continue;
    const licence = plain(part.match(/License:<\/b>(.*?)<\/p>/)?.[1] ?? "").trim();
    for (const [, file, text] of part.matchAll(/<code>([^<]*)<\/code><\/summary>\s*<pre>([\s\S]*?)<\/pre>/g)) {
      if (!/apache/i.test(file) || !/MIT/.test(licence)) add(`${name} ${version} (in Rust's standard library)`, licence, plain(text));
    }
  }
}

function write() {
  const line = "=".repeat(78);
  const entries = [...texts.values()].map((e) => ({ ...e, names: [...e.who.keys()].sort((a, b) => a.localeCompare(b)) }));
  entries.sort((a, b) => b.names.length - a.names.length || a.names[0].localeCompare(b.names[0]));
  const out = ["Tobor", "", read(WEB, "../LICENSE").replaceAll("\r", "").trim(), ""];
  for (const e of entries) out.push(line, ...wrap(e.names.join(", ")), `Licence: ${[...new Set(e.who.values())].join("; ")}`, line, "", e.text, "");
  fs.writeFileSync(OUT, out.join("\n"));
  return new Set(entries.flatMap((e) => e.names)).size;
}

function wrap(s) {
  const lines = [""];
  for (const w of s.split(" ")) {
    if ((lines.at(-1) + " " + w).length > 78) lines.push(w);
    else lines[lines.length - 1] += (lines.at(-1) ? " " : "") + w;
  }
  return lines;
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  for (const part of [crates, pagePackages, standardLibrary]) {
    try {
      part();
    } catch (e) {
      problems.push(`${part.name}: ${String(e.stderr || e.message).trim()}`);
    }
  }
  const n = write();
  console.log(`Licences: ${n} building blocks, ${texts.size} texts, ${Math.round(fs.statSync(OUT).size / 1024)} KB`);
  for (const p of problems) console.error(`Licences: ${p}`);
  if (problems.length && process.env.LICENCES_REQUIRED) process.exit(1);
}
