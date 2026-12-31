//! Serves the built web app with SPA fallback.
//!
//! - An existing file of the web app (a folder, or compiled into the program:
//!   [`crate::source`]) is served with its content type.
//! - Any other path whose last segment has no file extension gets
//!   `index.html` (client-side routes); a missing asset (`/x.js`) is a 404.
//! - If there is no `index.html`, every page shows a short note on how
//!   to build the web app.

use crate::state::AppState;
use axum::body::Bytes;
use axum::extract::State;
use axum::http::{HeaderValue, Method, StatusCode, Uri, header};
use axum::response::{Html, IntoResponse, Response};
use std::path::Path;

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

/// Maps a URL path to the name of a file of the web app (`assets/x.js`, empty
/// for `/`), refusing anything that could escape its folder. `None` = reject.
fn resolve(url_path: &str) -> Option<String> {
    let decoded = percent_decode(url_path)?;
    let mut out = String::new();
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
        if !out.is_empty() {
            out.push('/');
        }
        out.push_str(seg);
    }
    Some(out)
}

fn file_response(name: &str, bytes: Bytes, head: bool) -> Response {
    let path = Path::new(name);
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
    let Some(target) = resolve(uri.path()) else {
        return (StatusCode::BAD_REQUEST, "Bad path").into_response();
    };
    let has_ext = uri
        .path()
        .rsplit('/')
        .next()
        .is_some_and(|last| last.contains('.'));

    let config = state.config.clone();
    let result = tokio::task::spawn_blocking(move || {
        if let Some(b) = config.web.read(&target)? {
            return Ok(Some((target, b)));
        }
        if has_ext {
            return Ok(None);
        }
        let index = "index.html".to_string();
        Ok::<_, std::io::Error>(config.web.read(&index)?.map(|b| (index, b)))
    })
    .await;

    match result {
        Ok(Ok(Some((name, bytes)))) => file_response(&name, bytes, head),
        Ok(Ok(None)) if !state.config.web.has("index.html") => (
            StatusCode::OK,
            Html(NOT_BUILT.replace(
                "{WEB_DIR}",
                &html_escape(&state.config.web.to_string()),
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

    #[test]
    fn resolve_rejects_escapes() {
        assert_eq!(resolve("/a/b.js").unwrap(), "a/b.js");
        assert_eq!(resolve("//a/./b%20c.js").unwrap(), "a/b c.js");
        assert_eq!(resolve("/").unwrap(), "");
        for bad in ["/../x", "/a/%2e%2e/x", "/a%5c..%5cx", "/c:/x", "/.env", "/%zz"] {
            assert!(resolve(bad).is_none(), "{bad}");
        }
    }
}
