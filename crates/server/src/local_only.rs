//! Refuses requests that come from a page of another website.
//!
//! The server listens on 127.0.0.1, so no other computer reaches it. But a
//! browser on this one runs pages from everywhere, and any of them may open a
//! WebSocket to 127.0.0.1, or get there under a host name of its own that it
//! points here. The browser says where a page is from (`Origin`) and which
//! host it asked for (`Host`); both must be this computer. Programs that are
//! no browser send no `Origin` and are let in.

use axum::extract::Request;
use axum::http::{HeaderValue, StatusCode, header};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};

pub async fn check(request: Request, next: Next) -> Response {
    let headers = request.headers();
    let host = headers.get(header::HOST).is_none_or(|h| text(h).is_some_and(is_here));
    let origin = headers.get(header::ORIGIN).is_none_or(|o| {
        text(o)
            .and_then(|o| o.strip_prefix("http://").or(o.strip_prefix("https://")))
            .is_some_and(is_here)
    });
    if host && origin {
        next.run(request).await
    } else {
        (StatusCode::FORBIDDEN, "Tobor only answers pages of this computer.").into_response()
    }
}

fn text(v: &HeaderValue) -> Option<&str> {
    v.to_str().ok()
}

/// Whether `host[:port]` is this computer.
fn is_here(authority: &str) -> bool {
    let host = match authority.rsplit_once(':') {
        Some((host, port)) if port.bytes().all(|b| b.is_ascii_digit()) => host,
        _ => authority,
    };
    ["127.0.0.1", "[::1]"].contains(&host) || host.eq_ignore_ascii_case("localhost")
}

#[cfg(test)]
mod tests {
    use super::is_here;

    #[test]
    fn this_computer() {
        for yes in ["127.0.0.1", "127.0.0.1:7717", "localhost:7718", "LOCALHOST", "[::1]", "[::1]:7717"] {
            assert!(is_here(yes), "{yes}");
        }
        for no in [
            "", "example.com", "example.com:7717", "127.0.0.1.example.com", "localhost.example.com:80",
            "example.com/127.0.0.1", "127.0.0.1@example.com", "192.168.1.5:7717", "::1", "null",
        ] {
            assert!(!is_here(no), "{no}");
        }
    }
}
