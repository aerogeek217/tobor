//! Tests that pin the contract: presets parse and validate, the I/O layout has
//! the documented shape, and the JSON wire format is what the web expects.

use std::path::PathBuf;
use tobor_model::*;

fn presets_dir(kind: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../presets")
        .join(kind)
}

fn load_all<T: serde::de::DeserializeOwned>(kind: &str) -> Vec<(String, T)> {
    let mut out = Vec::new();
    for entry in std::fs::read_dir(presets_dir(kind)).expect("presets dir") {
        let path = entry.unwrap().path();
        if path.extension().and_then(|e| e.to_str()) != Some("json") {
            continue;
        }
        let text = std::fs::read_to_string(&path).unwrap();
        let value: T = serde_json::from_str(&text)
            .unwrap_or_else(|e| panic!("{} does not parse: {e}", path.display()));
        out.push((path.file_stem().unwrap().to_string_lossy().into_owned(), value));
    }
    assert!(!out.is_empty(), "no presets found in {kind}");
    out
}

fn robot(name: &str) -> RobotSpec {
    load_all::<RobotSpec>("robots")
        .into_iter()
        .find(|(n, _)| n == name)
        .unwrap_or_else(|| panic!("preset robot {name} missing"))
        .1
}

#[test]
fn preset_robots_are_valid() {
    for (name, r) in load_all::<RobotSpec>("robots") {
        let issues = validate_robot(&r);
        assert!(!has_errors(&issues), "{name}: {issues:?}");
        assert_eq!(r.id, name, "preset id must match its file name");
    }
}

#[test]
fn preset_courses_are_valid() {
    for (name, c) in load_all::<CourseSpec>("courses") {
        let issues = validate_course(&c);
        assert!(!has_errors(&issues), "{name}: {issues:?}");
        assert_eq!(c.id, name, "preset id must match its file name");
    }
}

#[test]
fn layout_matches_documented_shape() {
    let brain = BrainSpec::default();

    // Rover: 5 core + 3 goal + 2 clock + 2 free joints × 3 + 3 rangefinders.
    let rover = robot("rover");
    let l = io_layout(&rover, &brain);
    assert_eq!(l.n_inputs(), 5 + 3 + 2 + 6 + 3);
    assert_eq!(l.n_outputs(), 2);
    assert!(l.outputs.iter().all(|o| o.name == "target_speed"));

    // Biped: 5 core + 3 goal + 2 clock + 4 limited joints × 2 + 3 rangefinders + 2 contacts.
    let biped = robot("biped");
    let l = io_layout(&biped, &brain);
    assert_eq!(l.n_inputs(), 5 + 3 + 2 + 8 + 3 + 2);
    assert_eq!(l.n_outputs(), 4);
    assert!(l.outputs.iter().all(|o| o.name == "target_angle"));

    // No clock inputs when the clock is off.
    let no_clock = BrainSpec {
        hidden: vec![8],
        clock_hz: 0.0,
    };
    assert_eq!(io_layout(&biped, &no_clock).n_inputs(), 5 + 3 + 8 + 3 + 2);
}

#[test]
fn param_count_matches_layer_sizes() {
    let spec = BrainSpec {
        hidden: vec![32, 32],
        clock_hz: 1.5,
    };
    assert_eq!(spec.layer_sizes(23, 4), vec![23, 32, 32, 4]);
    assert_eq!(
        spec.param_count(23, 4),
        23 * 32 + 32 + 32 * 32 + 32 + 32 * 4 + 4
    );
    let linear = BrainSpec {
        hidden: vec![],
        clock_hz: 0.0,
    };
    assert_eq!(linear.param_count(10, 3), 33);
}

#[test]
fn scale_and_mass_are_sensible() {
    let rover = robot("rover");
    assert!((rover.scale() - 0.5).abs() < 1e-4, "{}", rover.scale());
    let biped = robot("biped");
    assert!((biped.scale() - 1.55).abs() < 1e-3, "{}", biped.scale());
    assert!(biped.mass() > 15.0 && biped.mass() < 35.0, "{}", biped.mass());
}

#[test]
fn default_train_config_is_valid() {
    let issues = validate_train_config(&TrainConfig::default());
    assert!(issues.is_empty(), "{issues:?}");
}

#[test]
fn validation_catches_broken_robots() {
    let mut r = robot("biped");
    r.joints.retain(|j| j.id != 2); // disconnect the left shin
    let issues = validate_robot(&r);
    assert!(issues.iter().any(|i| i.severity == Severity::Error
        && i.target == IssueTarget::Part { id: 3 }));

    let mut r = robot("biped");
    r.joints[0].limits = None; // servo without limits
    assert!(has_errors(&validate_robot(&r)));

    let mut r = robot("rover");
    r.core = 99;
    assert!(has_errors(&validate_robot(&r)));
}

#[test]
fn mirroring_is_an_involution() {
    for (_, c) in load_all::<CourseSpec>("courses") {
        assert_eq!(c.mirrored().mirrored(), c);
        assert_ne!(c.mirrored().is_leftward(), c.is_leftward());
    }
    let west = load_all::<CourseSpec>("courses")
        .into_iter()
        .find(|(n, _)| n == "westward")
        .unwrap()
        .1;
    assert!(west.is_leftward());
}

#[test]
fn wire_format_is_tagged_snake_case() {
    let msg: ClientMsg =
        serde_json::from_str(r#"{"type":"playground_input","actions":[0.5,-1.0]}"#).unwrap();
    assert_eq!(
        msg,
        ClientMsg::PlaygroundInput {
            actions: vec![0.5, -1.0]
        }
    );

    let json = serde_json::to_value(ClientMsg::ReplayRequest {
        request_id: 7,
        run_id: "r1".into(),
        generation: None,
        course: CourseRef::Library { id: "ledges".into() },
        who: ReplayWho::Swarm { count: 64 },
    })
    .unwrap();
    assert_eq!(json["type"], "replay_request");
    assert_eq!(json["generation"], serde_json::Value::Null);
    assert_eq!(json["course"]["type"], "library");
    assert_eq!(json["who"]["type"], "swarm");
    assert_eq!(json["who"]["count"], 64);

    let json = serde_json::to_value(ServerMsg::PlaygroundStopped).unwrap();
    assert_eq!(json["type"], "playground_stopped");

    let json = serde_json::to_value(MotorSpec::Servo {
        max_torque: 10.0,
        max_speed: 5.0,
    })
    .unwrap();
    assert_eq!(json["type"], "servo");

    assert_eq!(TRAJ_MAGIC.to_le_bytes(), *b"TRJ1");
}
