//! Brain inheritance by id.

use tobor_brain::inherit::{inherit_brain, match_labels};
use tobor_brain::rng::fill_normal;
use tobor_brain::Mlp;
use tobor_model::{BrainSnapshot, BrainSpec, IoGroup, IoLabel, IoLayout};

fn lab(group: IoGroup, name: &str, target: Option<u32>) -> IoLabel {
    IoLabel {
        group,
        name: name.into(),
        target,
    }
}

fn run(b: &BrainSnapshot, obs: &[f32]) -> Vec<f32> {
    let (mlp, p) = Mlp::from_snapshot(b).unwrap();
    let mut out = vec![0.0; mlp.n_outputs()];
    mlp.forward(&p, obs, &mut out, &mut mlp.scratch());
    out
}

#[test]
fn surviving_outputs_are_kept_and_new_ones_are_zero() {
    let spec = BrainSpec {
        hidden: vec![6, 5],
        clock_hz: 0.0,
    };
    let parent_layout = IoLayout {
        inputs: vec![
            lab(IoGroup::Core, "tilt_sin", None),
            lab(IoGroup::Joint, "angle", Some(1)),
            lab(IoGroup::Rangefinder, "proximity", Some(3)),
        ],
        outputs: vec![lab(IoGroup::Motor, "target_angle", Some(1)), lab(IoGroup::Motor, "target_angle", Some(2))],
    };
    let mlp = Mlp::new(&spec, 3, 2);
    let parent = BrainSnapshot {
        spec: spec.clone(),
        layout: parent_layout.clone(),
        params: mlp.init_params_scaled(4, 1.0),
    };
    // Joint 2 removed (its output), a joint 9 added (input and output), a
    // rangefinder 7 appended.
    let child_layout = IoLayout {
        inputs: vec![
            lab(IoGroup::Core, "tilt_sin", None),
            lab(IoGroup::Joint, "angle", Some(1)),
            lab(IoGroup::Rangefinder, "proximity", Some(3)),
            lab(IoGroup::Joint, "angle", Some(9)),
            lab(IoGroup::Rangefinder, "proximity", Some(7)),
        ],
        outputs: vec![lab(IoGroup::Motor, "target_angle", Some(1)), lab(IoGroup::Motor, "target_angle", Some(9))],
    };
    assert_eq!(match_labels(&parent_layout.outputs, &child_layout.outputs), vec![Some(0), None]);
    let child = inherit_brain(&parent, &child_layout);
    assert_eq!(child.layout, child_layout);
    for k in 0..30 {
        let mut obs = vec![0.0; 5];
        fill_normal(k, 0, &mut obs);
        let p = run(&parent, &obs[..3]);
        let c = run(&child, &obs);
        // Survivors at the same positions: exactly equal, whatever the new
        // inputs read.
        assert_eq!(c[0], p[0]);
        assert_eq!(c[1], 0.0);
    }
    // Identity: the same layout gives the same brain.
    assert_eq!(inherit_brain(&parent, &parent_layout), parent);
}
