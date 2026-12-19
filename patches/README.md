# patches/ — fork deltas to upstream SmallTide

The CUDA-image workflow clones `https://github.com/raspy135/SmallTide` and applies every
`patches/*.patch` with `git -C upstream apply`, then reverse-checks each patch. Patches are
generated against upstream `v0.4.1` (`f9173c8`) and apply in filename order.

- **`smalltide-decensor-0-core.patch`** — generic runtime decensor core + Qwen4/CLI wiring:
  - `crates/smalltide-core/src/decensor.rs`: shared controlvector GGUF map parser/writer,
    upload state, extraction state, geometry-based map compatibility (differing
    `controlvector.model_hint` is only a warning), re-exported from `smalltide-core`.
  - `crates/smalltide-core/src/backend.rs`: generic backend trait op `decensor_apply` (renamed
    from `qwen4_decensor_apply`) with default `Unsupported`; generic over `n_embd`, residual
    stream count, layers and 1–4 mode directions.
  - `crates/smalltide-backend-cuda` + `kernels/qwen4_ops.cuh`: `smalltide_decensor_f32` kernel
    (grid `(n_streams, rows, 1)`, generic per-stream projection).
  - `crates/smalltide-model-qwen4`: hyper-stream prefill/decode hooks, engine config and
    extraction; `decensor.rs` is a re-export shim of `smalltide_core::decensor`.
  - `crates/smalltide-cli/src/decensor.rs`: editable JSON/YAML/text prompt files
    (`harmless`/`refusal`/`prose`/`language`), `SMALLTIDE_DECENSOR_PROMPTS`,
    `SMALLTIDE_DECENSOR_LANGUAGE`, prompt-hash cache keys, Qwen4 auto-extraction/eval helpers.
  - CLI/server env/config wiring and GpuBackend forwarding.
- **`smalltide-decensor-1-glm5.patch`** — GLM-5 runtime hook: `Glm5EngineConfig` map/strength
  fields, upload in `Glm5Engine::load`, projection of every mHC residual stream after each
  layer (`decensor_apply` with `cfg.hc_mult`), and `SMALLTIDE_DECENSOR=<map.gguf>` /
  `SMALLTIDE_DECENSOR_STRENGTH` env wiring in `glm5_server.rs`. GLM-5 auto-extraction is not yet
  implemented; pass an explicit compatible controlvector map.

## Regenerating after an upstream bump

1. Clone the new upstream tag and apply the patches; resolve conflicts on top.
2. Keep generic core/backend/CLI/Qwen4 changes in patch 0 and model-specific hooks in tiny
   `-1-<model>.patch` files so future model hooks stay easy to rebase.
3. Generate each with `git diff --binary HEAD -- <files>` from a clean commit.
4. Dispatch the workflow with the matching `upstream_ref`; the reverse-check step fails loudly
   if a patch did not apply.
