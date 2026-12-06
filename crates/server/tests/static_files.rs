mod common;

use common::TestServer;
use reqwest::StatusCode;

const INDEX: &str = "<!doctype html><title>Tobor test</title><div id=root></div>";

async fn server_with_web() -> (TestServer, tempfile::TempDir) {
    let tmp = tempfile::tempdir().unwrap();
    let web = tmp.path().join("dist");
    std::fs::create_dir_all(web.join("assets")).unwrap();
    std::fs::write(web.join("index.html"), INDEX).unwrap();
    std::fs::write(web.join("assets/app-1234.js"), "console.log(1)").unwrap();
    std::fs::write(web.join("favicon.svg"), "<svg/>").unwrap();
    std::fs::write(tmp.path().join("secret.txt"), "secret").unwrap();
    let s = TestServer::start_with(tmp.path().join("data"), web).await;
    (s, tmp)
}

async fn get(s: &TestServer, path: &str) -> (StatusCode, String, String) {
    let res = reqwest::get(s.url(path)).await.unwrap();
    let status = res.status();
    let ct = res
        .headers()
        .get("content-type")
        .map(|v| v.to_str().unwrap().to_string())
        .unwrap_or_default();
    (status, ct, res.text().await.unwrap())
}

#[tokio::test(flavor = "multi_thread")]
async fn serves_index_assets_and_spa_fallback() {
    let (s, _tmp) = server_with_web().await;

    let (st, ct, body) = get(&s, "/").await;
    assert_eq!(st, StatusCode::OK);
    assert!(ct.starts_with("text/html"), "{ct}");
    assert_eq!(body, INDEX);

    let (st, ct, body) = get(&s, "/assets/app-1234.js").await;
    assert_eq!(st, StatusCode::OK);
    assert!(ct.starts_with("text/javascript"), "{ct}");
    assert_eq!(body, "console.log(1)");

    let (st, ct, _) = get(&s, "/favicon.svg").await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(ct, "image/svg+xml");

    // Client-side routes fall back to index.html.
    for path in ["/build", "/train/some-run", "/index.html"] {
        let (st, ct, body) = get(&s, path).await;
        assert_eq!(st, StatusCode::OK, "{path}");
        assert!(ct.starts_with("text/html"), "{path}: {ct}");
        assert_eq!(body, INDEX, "{path}");
    }

    // Missing assets are 404, not index.html.
    let (st, _, _) = get(&s, "/assets/missing.js").await;
    assert_eq!(st, StatusCode::NOT_FOUND);

    // Escapes are refused.
    for path in ["/..%2Fsecret.txt", "/%2e%2e/secret.txt", "/..%5Csecret.txt"] {
        let (st, _, body) = get(&s, path).await;
        assert_ne!(body, "secret", "{path}");
        assert!(st.is_client_error(), "{path}: {st}");
    }

    // /api and /ws take precedence.
    let (st, ct, _) = get(&s, "/api/robots").await;
    assert_eq!(st, StatusCode::OK);
    assert!(ct.contains("json"));
    let (st, ct, _) = get(&s, "/api/does-not-exist").await;
    assert_eq!(st, StatusCode::NOT_FOUND);
    assert!(ct.contains("json"), "{ct}");
    let (st, _, _) = get(&s, "/ws").await;
    assert!(st.is_client_error(), "plain GET /ws must not serve the page: {st}");
}

#[tokio::test(flavor = "multi_thread")]
async fn missing_web_dir_shows_build_instructions() {
    let s = TestServer::start().await;
    for path in ["/", "/build"] {
        let (st, ct, body) = get(&s, path).await;
        assert_eq!(st, StatusCode::OK);
        assert!(ct.starts_with("text/html"), "{ct}");
        assert!(body.contains("npm --prefix web run build"), "{body}");
    }
    // The API still works.
    let (st, _, _) = get(&s, "/api/courses").await;
    assert_eq!(st, StatusCode::OK);
}
