mod common;

use common::{Client, In, TestServer, preset_course, preset_robot};
use futures_util::SinkExt;
use std::time::{Duration, Instant};
use tobor_model::{
    ClientMsg, IssueTarget, PartShape, ServerMsg, TRAJ_FPS, TRAJ_KIND_PLAYGROUND, TrajHeader,
};
use tokio_tungstenite::tungstenite::client::IntoClientRequest;
use tokio_tungstenite::tungstenite::{Error, Message};

/// Pictures, scripts and frames of another website come without `Origin`.
#[tokio::test(flavor = "multi_thread")]
async fn other_websites_may_only_link_here() {
    let s = TestServer::start().await;
    for (site, mode, dest, status) in [
        ("cross-site", "no-cors", "image", 403),
        ("cross-site", "no-cors", "script", 403),
        ("cross-site", "navigate", "iframe", 403),
        ("cross-site", "navigate", "document", 200),
        ("same-origin", "cors", "empty", 200),
        ("none", "navigate", "document", 200),
    ] {
        let r = reqwest::Client::new()
            .get(s.url("/api/robots"))
            .header("sec-fetch-site", site)
            .header("sec-fetch-mode", mode)
            .header("sec-fetch-dest", dest)
            .send()
            .await
            .unwrap();
        assert_eq!(r.status().as_u16(), status, "{site} {mode} {dest}");
        assert_eq!(r.headers()["content-security-policy"], "frame-ancestors 'none'");
    }
}

/// A page of another website may not use Tobor, whether it asks 127.0.0.1 or
/// a host name of its own that leads there. Tobor's own page, also from the
/// dev server on another port, and programs that are no browser may.
#[tokio::test(flavor = "multi_thread")]
async fn only_pages_of_this_computer_are_let_in() {
    let s = TestServer::start().await;
    let own = s.addr.to_string();
    for (origin, host, allowed) in [
        (None, own.as_str(), true),
        (Some("http://127.0.0.1:7718"), &own, true),
        (Some("http://localhost:7718"), &own, true),
        (Some("https://example.com"), &own, false),
        (Some("null"), &own, false),
        (None, "example.com:7717", false),
        (Some("http://example.com:7717"), "example.com:7717", false),
    ] {
        let mut ws = s.ws_url().into_client_request().unwrap();
        let mut get = reqwest::Client::new().get(s.url("/api/robots")).header("host", host);
        ws.headers_mut().insert("host", host.parse().unwrap());
        if let Some(o) = origin {
            ws.headers_mut().insert("origin", o.parse().unwrap());
            get = get.header("origin", o);
        }
        match tokio_tungstenite::connect_async(ws).await {
            Ok(_) => assert!(allowed, "let in: {origin:?} {host}"),
            Err(Error::Http(r)) => {
                assert_eq!((allowed, r.status().as_u16()), (false, 403), "{origin:?} {host}");
            }
            Err(e) => panic!("{origin:?} {host}: {e}"),
        }
        let status = get.send().await.unwrap().status().as_u16();
        assert_eq!(status, if allowed { 200 } else { 403 }, "{origin:?} {host}");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn hello_first_and_malformed_input_keeps_the_socket_usable() {
    let s = TestServer::start().await;
    let mut c = Client::connect(&s).await;

    for bad in [
        "not json",
        "{}",
        r#"{"type":"bogus"}"#,
        r#"{"type":"playground_input","actions":"x"}"#,
        r#"{"type":"playground_start","robot":{},"course":{}}"#,
    ] {
        c.send_raw(bad).await;
        match c.json().await {
            ServerMsg::Error {
                request_id, issues, ..
            } => {
                assert_eq!(request_id, None);
                assert!(issues.is_empty());
            }
            other => panic!("{bad}: expected error, got {other:?}"),
        }
    }
    c.ws.send(Message::Binary(vec![1u8, 2, 3].into()))
        .await
        .unwrap();
    assert!(matches!(c.json().await, ServerMsg::Error { .. }));

    // Commands that need a playground.
    c.send(&ClientMsg::PlaygroundInput { actions: vec![] }).await;
    assert!(matches!(c.json().await, ServerMsg::Error { .. }));
    c.send(&ClientMsg::PlaygroundReset).await;
    assert!(matches!(c.json().await, ServerMsg::Error { .. }));

    // Still usable.
    let (layout, n_parts, _) = c.start("rover", "flat-run").await;
    assert_eq!(n_parts, 3);
    assert_eq!(layout.n_outputs(), 2);
}

#[tokio::test(flavor = "multi_thread")]
async fn playground_frames_carry_moving_parts() {
    let s = TestServer::start().await;
    let mut c = Client::connect(&s).await;
    c.send(&ClientMsg::PlaygroundStart {
        robot: common::preset_robot("rover"),
        course: common::preset_course("moving-parts"),
    })
    .await;
    let (layout, n_parts, n_movers) = match c.json().await {
        ServerMsg::PlaygroundStarted {
            layout,
            n_parts,
            n_movers,
            mirrored,
        } => {
            assert!(!mirrored);
            (layout, n_parts, n_movers)
        }
        other => panic!("expected playground_started, got {other:?}"),
    };
    assert_eq!(n_movers, 5);
    let (h, d) = c.frame().await;
    assert_eq!(h.n_movers, 5);
    assert_eq!(h.extra as usize, layout.n_inputs() + layout.n_outputs());
    assert_eq!(d.len(), 3 * (n_parts + n_movers) as usize + h.extra as usize);
    // The sliding platform (third moving part) moves between frames: its
    // x offset is `1.25 × (1 − cos(2π t / 3)) / 2`, which is never
    // negative and reaches 1.25 m.
    let slide_x = 3 * n_parts as usize + 3 * 2;
    let mut max_x = 0.0f32;
    let t0 = Instant::now();
    while t0.elapsed() < Duration::from_millis(1800) {
        let (_, d) = c.frame().await;
        assert!(d[slide_x] >= 0.0 && d[slide_x] <= 1.25 + 1e-4, "{}", d[slide_x]);
        max_x = max_x.max(d[slide_x]);
    }
    assert!(max_x > 0.5, "the platform moved: {max_x}");
}

#[tokio::test(flavor = "multi_thread")]
async fn playground_streams_frames_at_60hz_and_input_drives_the_rover() {
    let s = TestServer::start().await;
    let mut c = Client::connect(&s).await;
    let (layout, n_parts, mirrored) = c.start("rover", "flat-run").await;
    assert!(!mirrored);
    let n_in = layout.n_inputs();
    let n_out = layout.n_outputs();
    assert_eq!(n_out, 2);

    // Shape of every frame, and the rate.
    let (h, d) = c.frame().await;
    assert_eq!(
        h,
        TrajHeader {
            id: 0,
            n_robots: 1,
            n_parts,
            n_frames: 1,
            extra: (n_in + n_out) as u32,
            fps: TRAJ_FPS,
            kind: TRAJ_KIND_PLAYGROUND,
            n_movers: 0,
        }
    );
    assert_eq!(d.len(), 3 * n_parts as usize + n_in + n_out);
    assert!(d.iter().all(|v| v.is_finite()));
    let x0 = d[0];
    let t0 = Instant::now();
    let mut frames = 0;
    while t0.elapsed() < Duration::from_secs(2) {
        let (h2, d2) = c.frame().await;
        assert_eq!(h2, h);
        // Actions block is all zeros until driven.
        assert!(d2[d2.len() - n_out..].iter().all(|&a| a == 0.0));
        frames += 1;
    }
    let hz = frames as f64 / t0.elapsed().as_secs_f64();
    println!("playground rate: {hz:.1} Hz ({frames} frames)");
    assert!((50.0..=70.0).contains(&hz), "{hz} Hz");

    // Idle rover stays put.
    let (_, d) = c.frame().await;
    assert!((d[0] - x0).abs() < 0.05, "idle rover drifted {} → {}", x0, d[0]);

    // Out-of-range commands are clamped; drive forward.
    c.send(&ClientMsg::PlaygroundInput {
        actions: vec![5.0, 1.0],
    })
    .await;
    let mut last = None;
    let t = Instant::now();
    while t.elapsed() < Duration::from_millis(1500) {
        let (_, d) = c.frame().await;
        last = Some(d);
    }
    let d = last.unwrap();
    assert_eq!(&d[d.len() - n_out..], &[1.0, 1.0]);
    let x_driven = d[0];
    assert!(x_driven > x0 + 1.0, "rover did not move in +x: {x0} → {x_driven}");

    // Wrong length: error, stream continues.
    c.send(&ClientMsg::PlaygroundInput {
        actions: vec![1.0],
    })
    .await;
    match c.json().await {
        ServerMsg::Error { message, .. } => assert!(message.contains("Expected 2"), "{message}"),
        other => panic!("{other:?}"),
    }
    c.frame().await;

    // Reverse.
    c.send(&ClientMsg::PlaygroundInput {
        actions: vec![-1.0, -0.5],
    })
    .await;
    tokio::time::sleep(Duration::from_millis(100)).await;
    let mut d = c.frame().await.1;
    for _ in 0..10 {
        d = c.frame().await.1;
    }
    assert_eq!(&d[d.len() - n_out..], &[-1.0, -0.5]);

    // Reset: back near the start.
    c.send(&ClientMsg::PlaygroundReset).await;
    tokio::time::sleep(Duration::from_millis(100)).await;
    // Skip frames that may have been queued before the reset.
    for _ in 0..3 {
        c.frame().await;
    }
    let (_, d) = c.frame().await;
    assert!(
        (d[0] - x0).abs() < 0.5,
        "reset did not respawn: x = {} (start {x0})",
        d[0]
    );

    // Stop: acknowledged, no more frames afterwards.
    c.send(&ClientMsg::PlaygroundStop).await;
    loop {
        match c.recv().await {
            In::Frame(..) => continue,
            In::Json(ServerMsg::PlaygroundStopped) => break,
            In::Json(m) => panic!("{m:?}"),
        }
    }
    assert!(c.try_recv(Duration::from_millis(300)).await.is_none());
    wait_for_playgrounds(&s, 0).await;
}

async fn wait_for_playgrounds(s: &TestServer, n: usize) {
    let t = Instant::now();
    while s.state.live_playgrounds() != n {
        assert!(
            t.elapsed() < Duration::from_secs(2),
            "expected {n} live playground(s), have {}",
            s.state.live_playgrounds()
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn restart_replaces_the_playground() {
    let s = TestServer::start().await;
    let mut c = Client::connect(&s).await;
    let (_, rover_parts, _) = c.start("rover", "flat-run").await;
    for _ in 0..5 {
        assert_eq!(c.frame().await.0.n_parts, rover_parts);
    }
    let biped = preset_robot("biped");
    c.send(&ClientMsg::PlaygroundStart {
        robot: biped.clone(),
        course: preset_course("flat-run"),
    })
    .await;
    // Rover frames may still be in flight before the reply; none after it.
    let biped_parts = loop {
        match c.recv().await {
            In::Frame(h, _) => assert_eq!(h.n_parts, rover_parts),
            In::Json(ServerMsg::PlaygroundStarted { n_parts, .. }) => break n_parts,
            In::Json(m) => panic!("{m:?}"),
        }
    };
    assert_eq!(biped_parts as usize, biped.parts.len());
    assert_ne!(biped_parts, rover_parts);
    for _ in 0..30 {
        assert_eq!(c.frame().await.0.n_parts, biped_parts);
    }
    wait_for_playgrounds(&s, 1).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn invalid_specs_are_rejected_with_issues() {
    let s = TestServer::start().await;
    let mut c = Client::connect(&s).await;
    let mut robot = preset_robot("rover");
    if let PartShape::Circle { radius, .. } = &mut robot.parts[2].shape {
        *radius = -1.0;
    }
    let bad_part = robot.parts[2].id;
    c.send(&ClientMsg::PlaygroundStart {
        robot,
        course: preset_course("flat-run"),
    })
    .await;
    match c.json().await {
        ServerMsg::Error {
            request_id, issues, ..
        } => {
            assert_eq!(request_id, None);
            assert!(
                issues
                    .iter()
                    .any(|i| i.target == IssueTarget::Part { id: bad_part }),
                "{issues:?}"
            );
        }
        other => panic!("{other:?}"),
    }

    let mut course = preset_course("flat-run");
    course.goal = course.start;
    c.send(&ClientMsg::PlaygroundStart {
        robot: preset_robot("rover"),
        course,
    })
    .await;
    match c.json().await {
        ServerMsg::Error { issues, .. } => {
            assert!(issues.iter().any(|i| i.target == IssueTarget::Course))
        }
        other => panic!("{other:?}"),
    }
    // No stream started.
    assert!(c.try_recv(Duration::from_millis(200)).await.is_none());
    assert_eq!(s.state.live_playgrounds(), 0);
}

#[tokio::test(flavor = "multi_thread")]
async fn mirrored_course_sets_the_flag_and_rover_still_moves_in_plus_x() {
    let s = TestServer::start().await;
    let mut c = Client::connect(&s).await;
    let (_, _, mirrored) = c.start("rover", "westward").await;
    assert!(mirrored);
    let x0 = c.frame().await.1[0];
    c.send(&ClientMsg::PlaygroundInput {
        actions: vec![1.0, 1.0],
    })
    .await;
    let mut x = x0;
    let t = Instant::now();
    while t.elapsed() < Duration::from_millis(1200) {
        x = c.frame().await.1[0];
    }
    assert!(x > x0 + 1.0, "{x0} → {x}");
}

#[tokio::test(flavor = "multi_thread")]
async fn disconnect_stops_the_simulation() {
    let s = TestServer::start().await;
    let mut a = Client::connect(&s).await;
    let mut b = Client::connect(&s).await;
    a.start("rover", "flat-run").await;
    b.start("dog", "rolling-hills").await;
    a.frame().await;
    b.frame().await;
    wait_for_playgrounds(&s, 2).await;

    // Clean close.
    a.ws.close(None).await.unwrap();
    drop(a);
    wait_for_playgrounds(&s, 1).await;
    // Abrupt drop (no close frame).
    drop(b);
    wait_for_playgrounds(&s, 0).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn shutdown_closes_sockets_and_stops_playgrounds() {
    let s = TestServer::start().await;
    let mut c = Client::connect(&s).await;
    c.start("rover", "flat-run").await;
    c.frame().await;
    let state = s.state.clone();
    s.shutdown().await;
    let t = Instant::now();
    while state.live_playgrounds() != 0 {
        assert!(t.elapsed() < Duration::from_secs(2));
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}
