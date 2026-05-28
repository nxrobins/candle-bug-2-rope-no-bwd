//! Reproducer for huggingface/candle Bug #2: `rotary_emb::rope` is
//! `apply_op3_no_bwd`, severing autograd.
//!
//! Severity: HIGH — silently fails any training / gradient-based score
//! selection / Var-touching pipeline that passes through RoPE. The caller
//! gets `None` from `grads.get(var)` after `loss.backward()` with no
//! indication anything went wrong.
//!
//! Upstream file (at pinned commit 7c7a8c570e):
//!   candle-nn/src/rotary_emb.rs:537 (`rope`)
//!   Same pattern at line 266 (`rope_i`) and line 808 (`rope_thd`).
//!
//! Workaround exists: `rope_slow` is pure-Candle differentiable ops.
//!
//! Exit codes (per C2):
//!   0 = bug appears fixed (`rope` now propagates gradient)
//!   1 = bug present (rope severs autograd) — expected at pinned commit
//!   2..255 = environmental error

use std::process::ExitCode;

use candle_core::{Device, Tensor, Var};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BugStatus {
    Present,
    Fixed,
}

/// Probe: build a Var, run it through `f` (the function under test),
/// reduce to a scalar, backward, and check if the gradient appears
/// for the input Var. If it doesn't appear, autograd was severed.
fn check_propagates_gradient(
    name: &str,
    f: impl Fn(&Tensor, &Tensor, &Tensor) -> candle_core::Result<Tensor>,
) -> candle_core::Result<BugStatus> {
    let device = Device::Cpu;
    // [batch=1, heads=1, seq=2, n_embd=4]
    let xs = Var::from_tensor(
        &Tensor::from_vec(
            (1..=8).map(|i| i as f32).collect::<Vec<_>>(),
            (1, 1, 2, 4),
            &device,
        )?,
    )?;
    let cos = Tensor::from_vec(vec![1.0f32, 1.0, 1.0, 1.0], (2, 2), &device)?;
    let sin = Tensor::from_vec(vec![0.0f32, 0.0, 0.0, 0.0], (2, 2), &device)?;

    let out = f(&xs.as_tensor().contiguous()?, &cos, &sin)?;
    let loss = out.sum_all()?;
    let grads = loss.backward()?;

    match grads.get(xs.as_tensor()) {
        Some(g) => {
            // Per C10: also assert non-degenerate magnitude.
            let g_max = g.abs()?.max_all()?.to_scalar::<f32>()?;
            if g_max < 1e-6 {
                println!(
                    "  {} backward returned grad with max(|g|) = {:.3e} < 1e-6 (degenerate)",
                    name, g_max
                );
                Ok(BugStatus::Present)
            } else {
                println!(
                    "  {} propagated gradient: max(|g|) = {:.3e}",
                    name, g_max
                );
                Ok(BugStatus::Fixed)
            }
        }
        None => {
            println!(
                "  {} did NOT propagate gradient: grads.get(xs) returned None (autograd severed)",
                name
            );
            Ok(BugStatus::Present)
        }
    }
}

fn main() -> ExitCode {
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(run_repro));
    match result {
        Ok(Ok(BugStatus::Present)) => {
            eprintln!();
            eprintln!("=====================================================================");
            eprintln!("BUG #2 PRESENT at candle commit 7c7a8c570e (release 0.10.2)");
            eprintln!("  upstream candle-nn/src/rotary_emb.rs:537");
            eprintln!("  rope uses apply_op3_no_bwd; gradient does not flow through it");
            eprintln!("=====================================================================");
            eprintln!("Symptom: any model using `rope` in a backward-required path");
            eprintln!("(training, gradient-based selection) silently fails.");
            ExitCode::from(1)
        }
        Ok(Ok(BugStatus::Fixed)) => {
            eprintln!();
            eprintln!("=====================================================================");
            eprintln!("BUG #2 NOT PRESENT — upstream may have fixed it.");
            eprintln!("  Retire this reproducer and update the pinned commit.");
            eprintln!("=====================================================================");
            ExitCode::from(0)
        }
        Ok(Err(e)) => {
            eprintln!("REPRO_ENV_ERROR: candle returned an unexpected error: {e}");
            ExitCode::from(2)
        }
        Err(_) => {
            eprintln!("REPRO_ENV_ERROR: panic outside the assertion path.");
            ExitCode::from(2)
        }
    }
}

fn run_repro() -> candle_core::Result<BugStatus> {
    println!("Reproducer for huggingface/candle Bug #2 (rotary_emb::rope no-bwd)");
    println!("Pinned to commit 7c7a8c570e6a16ea24cc30a7501c8ffbbdb51680 (release 0.10.2)");
    println!();

    println!("Positive control: rope_slow (pure-Candle differentiable ops)");
    let pc = check_propagates_gradient("rope_slow", |xs, cos, sin| {
        candle_nn::rotary_emb::rope_slow(xs, cos, sin)
    })?;
    if pc != BugStatus::Fixed {
        eprintln!("POSITIVE CONTROL FAILED: rope_slow does not propagate gradient. Repro broken.");
        return Err(candle_core::Error::Msg(
            "REPRO_INVALID: positive control failed".to_string(),
        ));
    }

    println!("Probe: rope (the upstream fused fast-path)");
    let status = check_propagates_gradient("rope", |xs, cos, sin| {
        candle_nn::rotary_emb::rope(xs, cos, sin)
    })?;
    Ok(status)
}
