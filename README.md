# candle-bug-2-rope-no-bwd

Standalone reproducer for **huggingface/candle Bug #2**: `candle_nn::rotary_emb::rope`
is `apply_op3_no_bwd`, severing autograd.

**Severity:** HIGH — any model that uses `rope` in a backward-required
path (training, gradient-based score selection) silently fails. The caller
gets `None` from `grads.get(var)` after `loss.backward()` with no
actionable indication.

## Run

```bash
cargo run --release
# Expected: exit code 1, prints "BUG #2 PRESENT at candle commit 7c7a8c570e"

cargo test --release
# Expected: 2 tests pass
```

## Pinned candle commit

`7c7a8c570e6a16ea24cc30a7501c8ffbbdb51680` — the "Bump candle version to
0.10.2" commit (PR #3441), dated 2026-04-01.

## Exit codes

- `0` — bug appears FIXED at the pinned commit.
- `1` — bug PRESENT (expected at the pinned commit).
- `2..255` — environmental error (reproducer broken, not the bug).

## Approach

Builds a small `Var` tensor, runs it through `candle_nn::rotary_emb::rope`,
calls `loss.backward()`, and asserts that `grads.get(var)` returns
`None` (the autograd chain was severed). Positive control uses
`rope_slow` (pure-Candle differentiable ops) and asserts that the
gradient DOES appear with a non-degenerate magnitude (per C10).

The same pattern is present at:
- `candle-nn/src/rotary_emb.rs:266` (`rope_i`)
- `candle-nn/src/rotary_emb.rs:808` (`rope_thd`)

These are not exercised in this reproducer but should be patched in the
same upstream PR.

## Suggested fix

Two options (see [the bug report](https://github.com/nxrobins/wave-agent/blob/main/docs/upstream-candle-bugs.md#bug-2-rotary_embrope-is-apply_op3_no_bwd) Bug #2 section for full discussion):

- **Doc-only (floor):** add `#[doc]` warning on `rope`/`rope_i`/`rope_thd`
  pointing users to the `_slow` variants for training.
- **Backward impl (supremum):** implement `Op::Rope` backward (the math
  is the inverse rotation applied to the incoming gradient). Tracked as
  Bug #2 axes B2.2–B2.8 in the supremum tracker.

## License

Apache-2.0 OR MIT (matches upstream candle).
