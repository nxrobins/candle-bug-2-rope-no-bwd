//! Tests for the bug-2 reproducer.

use candle_core::{Device, Tensor, Var};

#[test]
fn bug_2_rope_severs_autograd_at_pinned_version() {
    // Per C8: this exercises candle-nn/src/rotary_emb.rs:537 at commit
    // 7c7a8c570e. If this test fails, the bug was likely fixed upstream
    // (retire this reproducer + update pin) or candle's autograd API
    // changed shape under our feet.
    let device = Device::Cpu;
    let xs = Var::from_tensor(
        &Tensor::from_vec(
            (1..=8).map(|i| i as f32).collect::<Vec<_>>(),
            (1, 1, 2, 4),
            &device,
        )
        .unwrap(),
    )
    .unwrap();
    let cos = Tensor::from_vec(vec![1.0f32, 1.0, 1.0, 1.0], (2, 2), &device).unwrap();
    let sin = Tensor::from_vec(vec![0.0f32, 0.0, 0.0, 0.0], (2, 2), &device).unwrap();

    let out =
        candle_nn::rotary_emb::rope(&xs.as_tensor().contiguous().unwrap(), &cos, &sin).unwrap();
    let loss = out.sum_all().unwrap();
    let grads = loss.backward().unwrap();

    // The bug: rope is apply_op3_no_bwd, so grads.get(xs) returns None.
    // Asserting None means: bug is present (autograd severed at rope).
    assert!(
        grads.get(xs.as_tensor()).is_none(),
        "BUG_2_FIXED_OR_REPRO_BROKEN: candle-nn rotary_emb::rope at \
         candle-nn/src/rotary_emb.rs:537 (commit 7c7a8c570e) propagated \
         a gradient. Either bug was fixed upstream (retire reproducer + \
         update pin) or candle's autograd shape changed."
    );
}

#[test]
fn positive_control_rope_slow_propagates_gradient() {
    let device = Device::Cpu;
    let xs = Var::from_tensor(
        &Tensor::from_vec(
            (1..=8).map(|i| i as f32).collect::<Vec<_>>(),
            (1, 1, 2, 4),
            &device,
        )
        .unwrap(),
    )
    .unwrap();
    let cos = Tensor::from_vec(vec![1.0f32, 1.0, 1.0, 1.0], (2, 2), &device).unwrap();
    let sin = Tensor::from_vec(vec![0.0f32, 0.0, 0.0, 0.0], (2, 2), &device).unwrap();

    let out =
        candle_nn::rotary_emb::rope_slow(&xs.as_tensor().contiguous().unwrap(), &cos, &sin)
            .unwrap();
    let loss = out.sum_all().unwrap();
    let grads = loss.backward().unwrap();

    assert!(
        grads.get(xs.as_tensor()).is_some(),
        "POSITIVE_CONTROL_FAILED: rope_slow did NOT propagate gradient. \
         Reproducer is broken (the known-correct alternative also failed)."
    );

    // Per C10: gradient must be non-degenerate.
    let g = grads.get(xs.as_tensor()).unwrap();
    let g_max = g.abs().unwrap().max_all().unwrap().to_scalar::<f32>().unwrap();
    assert!(
        g_max > 1e-6,
        "POSITIVE_CONTROL_FAILED: rope_slow gradient is degenerate (max(|g|) = {g_max:.3e} < 1e-6)"
    );
}
