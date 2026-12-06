//! Serves the built web app with SPA fallback.
//!
//! - An existing file under the web dir is served with its content type.
//! - Any other path whose last segment has no file extension gets
//!   `index.html` (client-side routes); a missing asset (`/x.js`) is a 404.
//! - If the web dir has no `index.html`, every page shows a short note on how
//!   to build the web app.

use crate::state::AppState;
use axum::extract::State;
use axum::http::{HeaderValue, Method, StatusCode, Uri, header};
use axum::response::{Html, IntoResponse, Response};
use std::path::{Path, PathBuf};

const NOT_BUILT: &str = r#"<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Tobor server</title>
<style>body{font:16px/1.5 system-ui,sans-serif;max-width:40em;margin:4em auto;padding:0 1em;color:#222}
code{background:#eee;padding:.1em .3em;border-radius:3px}</style></head>
<body><h1>Tobor server is running</h1>
<p>The web app has not been built yet, so there is nothing to show here.</p>
<p>From the repository root run <code>npm --prefix web install</code> (once) and then
<code>npm --prefix web run build</code>, and reload this page.</p>
<p>The API is available under <code>/api</code> and the WebSocket at <code>/ws</code>.
Web directory looked in: <code>{WEB_DIR}</code></p>
</body></html>
"#;

fn content_type(path: &Path) -> &'static str {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_ascii_lowercase())
        .unwrap_or_default();
    match ext.as_str() {
        "html" | "htm" => "text/html; charset=utf-8",
        "js" | "mjs" => "text/javascript; charset=utf-8",
        "css" => "text/css; charset=utf-8",
        "json" | "map" => "application/json",
        "svg" => "image/svg+xml",
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        "gif" => "image/gif",
        "webp" => "image/webp",
        "ico" => "image/x-icon",
        "woff" => "font/woff",
        "woff2" => "font/woff2",
        "ttf" => "font/ttf",
        "wasm" => "application/wasm",
        "txt" => "text/plain; charset=utf-8",
        "webmanifest" => "application/manifest+json",
        _ => "application/octet-stream",
    }
}

fn percent_decode(s: &str) -> Option<String> {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%' {
            let hex = std::str::from_utf8(b.get(i + 1..i + 3)?).ok()?;
            out.push(u8::from_str_radix(hex, 16).ok()?);
            i += 3;
        } else {
            out.push(b[i]);
            i += 1;
        }
    }
    String::from_utf8(out).ok()
}

/// Maps a URL path to a path under `root`, refusing anything that could
/// escape it. `None` = reject.
fn resolve(root: &Path, url_path: &str) -> Option<PathBuf> {
    let decoded = percent_decode(url_path)?;
    let mut out = root.to_path_buf();
    for seg in decoded.split('/') {
        if seg.is_empty() || seg == "." {
            continue;
        }
        if seg == ".."
            || seg.contains('\\')
            || seg.contains(':')
            || seg.contains('\0')
            || seg.starts_with('.')
        {
            return None;
        }
        out.push(seg);
    }
    Some(out)
}

fn file_response(path: &Path, bytes: Vec<u8>, head: bool) -> Response {
    let mut res = if head {
        ().into_response()
    } else {
        bytes.into_response()
    };
    let h = res.headers_mut();
    h.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static(content_type(path)),
    );
    // Vite fingerprints everything under /assets; index.html must revalidate.
    let immutable = path
        .parent()
        .and_then(|p| p.file_name())
        .is_some_and(|n| n == "assets");
    h.insert(
        header::CACHE_CONTROL,
        HeaderValue::from_static(if immutable {
            "public, max-age=31536000, immutable"
        } else {
            "no-cache"
        }),
    );
    res
}

pub async fn handler(State(state): State<AppState>, method: Method, uri: Uri) -> Response {
    // Paths the API router did not match (e.g. `/api/`) must never get a page.
    let p = uri.path();
    if p == "/api" || p.starts_with("/api/") || p == "/ws" || p.starts_with("/ws/") {
        return crate::api::ApiErr::new(StatusCode::NOT_FOUND, "No such API endpoint.")
            .into_response();
    }
    if method != Method::GET && method != Method::HEAD {
        return StatusCode::METHOD_NOT_ALLOWED.into_response();
    }
    let head = method == Method::HEAD;
    let root = state.config.web_dir.clone();
    let index = root.join("index.html");

    let Some(target) = resolve(&root, uri.path()) else {
        return (StatusCode::BAD_REQUEST, "Bad path").into_response();
    };
    let has_ext = uri
        .path()
        .rsplit('/')
        .next()
        .is_some_and(|last| last.contains('.'));

    let result = tokio::task::spawn_blocking(move || {
        if target.is_file() {
            return std::fs::read(&target).map(|b| Some((target, b)));
        }
        if has_ext {
            return Ok(None);
        }
        match std::fs::read(&index) {
            Ok(b) => Ok(Some((index, b))),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(e),
        }
    })
    .await;

    match result {
        Ok(Ok(Some((path, bytes)))) => file_response(&path, bytes, head),
        Ok(Ok(None)) if !state.config.web_dir.join("index.html").is_file() => (
            StatusCode::OK,
            Html(NOT_BUILT.replace(
                "{WEB_DIR}",
                &html_escape(&state.config.web_dir.display().to_string()),
            )),
        )
            .into_response(),
        Ok(Ok(None)) => (StatusCode::NOT_FOUND, "Not found").into_response(),
        Ok(Err(e)) => (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response(),
    }
}

fn html_escape(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

#[cfg(test)]
mod tests {
    use super::resolve;
    use std::path::Path;

    #[test]
    fn resolve_rejects_escapes() {
        let root = Path::new("/web");
        assert_eq!(resolve(root, "/a/b.js").unwrap(), root.join("a").join("b.js"));
        assert_eq!(resolve(root, "/").unwrap(), root.to_path_buf());
        for bad in ["/../x", "/a/%2e%2e/x", "/a%5c..%5cx", "/c:/x", "/.env", "/%zz"] {
            assert!(resolve(root, bad).is_none(), "{bad}");
        }
    }
}
