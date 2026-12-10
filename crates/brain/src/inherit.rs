//! Brain inheritance by id (evolving bodies, stage 2): a changed body's
//! brain made from its parent's.
//!
//! Inputs and outputs are matched by their [`IoLabel`] (group, name and
//! target id), not by position. In the child:
//!
//! - an input that matches one of the parent's keeps its column of
//!   first-layer weights; a new input gets a zero column, so whatever it
//!   reads changes nothing until training gives it weight;
//! - an output that matches keeps its row of last-layer weights and its
//!   bias; a new output gets a zero row and a zero bias, so its command is
//!   exactly `tanh(0) = 0` (a servo holds its rest pose, a wheel does not
//!   turn);
//! - removed inputs and outputs are dropped;
//! - hidden layers are copied unchanged.
//!
//! So on any observation where the new inputs read 0 and the removed ones
//! would have read 0, the surviving outputs are exactly the parent's.

use crate::mlp::Mlp;
use tobor_model::{BrainSnapshot, IoLabel, IoLayout};

/// For each label of `child`, the index of the equal label in `parent`.
pub fn match_labels(parent: &[IoLabel], child: &[IoLabel]) -> Vec<Option<usize>> {
    child.iter().map(|c| parent.iter().position(|p| p == c)).collect()
}

/// The child's parameters for network `child` from the parent's `params`
/// on network `parent` (same hidden widths): `inputs[i]` / `outputs[o]` is
/// the parent's input / output that the child's input `i` / output `o` is,
/// if any. See the module docs.
///
/// # Panics
/// If the hidden widths differ, or a map's length does not match `child`.
pub fn inherit_params(
    parent: &Mlp,
    params: &[f32],
    child: &Mlp,
    inputs: &[Option<usize>],
    outputs: &[Option<usize>],
) -> Vec<f32> {
    let ps = parent.layer_sizes();
    let cs = child.layer_sizes();
    let nl = cs.len() - 1;
    assert_eq!(ps.len(), cs.len(), "layer count");
    assert_eq!(ps[1..nl], cs[1..nl], "hidden widths");
    assert_eq!(inputs.len(), cs[0], "input map length");
    assert_eq!(outputs.len(), cs[nl], "output map length");
    assert_eq!(params.len(), parent.param_count(), "parameter count");
    let mut out = vec![0.0f32; child.param_count()];
    for l in 0..nl {
        let (pw, pb) = parent.layer_params(params, l);
        let (p_in, c_in, c_out) = (ps[l], cs[l], cs[l + 1]);
        let start = child.layer_offset(l);
        // Which parent row each child row is, and which parent column each
        // child column is.
        let row = |o: usize| if l + 1 == nl { outputs[o] } else { Some(o) };
        let col = |i: usize| if l == 0 { inputs[i] } else { Some(i) };
        for o in 0..c_out {
            let Some(po) = row(o) else { continue };
            for i in 0..c_in {
                if let Some(pi) = col(i) {
                    out[start + o * c_in + i] = pw[po * p_in + pi];
                }
            }
            out[start + c_in * c_out + o] = pb[po];
        }
    }
    out
}

/// The child's brain from `parent` for a body with input/output layout
/// `layout` (same brain settings). See the module docs.
pub fn inherit_brain(parent: &BrainSnapshot, layout: &IoLayout) -> BrainSnapshot {
    let pm = Mlp::new(&parent.spec, parent.layout.n_inputs(), parent.layout.n_outputs());
    let cm = Mlp::new(&parent.spec, layout.n_inputs(), layout.n_outputs());
    let inputs = match_labels(&parent.layout.inputs, &layout.inputs);
    let outputs = match_labels(&parent.layout.outputs, &layout.outputs);
    BrainSnapshot {
        spec: parent.spec.clone(),
        layout: layout.clone(),
        params: inherit_params(&pm, &parent.params, &cm, &inputs, &outputs),
    }
}
