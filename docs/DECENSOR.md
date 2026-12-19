# Runtime decensor (generic core + Qwen4/GLM-5 hooks) on the `abliterated` branch

This branch (`abliterated`) adds a **runtime decensor** feature using the same controlvector/GGUF
map format as llamAmpere and PolyStrata. It applies refusal-basis projection in residual streams
without touching model weights. The shared `smalltide-core` module (`decensor_apply`, generic over
hidden width, residual stream count and 1–4 modes) powers the map parser/writer/extraction core;
Qwen4 has prefill/decode hooks + auto-extraction, GLM-5 has an mHC-stream runtime hook (explicit
map), and a new architecture only needs one call to `backend.decensor_apply(...)` after each
layer's residual write. Maps load by geometry when `n_embd`/layer count match.

## Branch / image workflow

- Upstream source: `https://github.com/raspy135/SmallTide`
- Fork/container repo: `https://github.com/yakuza8702/smalltide-docker-fork`
- Branch: `abliterated`
- Upstream base used for the patch: `v0.4.1` (`f9173c8`).
- The fork workflow `.github/workflows/build-cuda.yml` checks out upstream, applies every
  `patches/*.patch` with `git apply`, stages `docs/DECENSOR.md` into the build context, then
  compiles `smalltide-cli` for the requested CUDA architectures on the GitHub runner. **Never build
  this image on the host.**
- A build dispatched from `refs/heads/abliterated` publishes:
  - `ghcr.io/yakuza8702/smalltide-docker:abliterated`
  - `ghcr.io/yakuza8702/smalltide-docker:cuda-abliterated`
  - `ghcr.io/yakuza8702/smalltide-docker:<upstream-version>-abliterated`
  (main-branch builds keep the normal `latest` / version tags.)

Disable the old workflow path and rebuild with:

```bash
# via GitHub UI: Actions -> Build SmallTide CUDA image -> Run workflow (branch abliterated)
# or via API with a token that has actions:write
curl -X POST \
  -H "Authorization: Bearer $GITHUB_TOKEN" \
  -H "Accept: application/vnd.github+json" \
  https://api.github.com/repos/yakuza8702/smalltide-docker-fork/actions/workflows/build-cuda.yml/dispatches \
  -d '{"ref":"abliterated","inputs":{"upstream_ref":"v0.4.1","cuda_archs":"sm_120,sm_89,sm_86,sm_80","push":"true"}}'
```

The smoke test verifies the ELF is x86-64 and that the binary starts; runtime GPU behavior must be
tested on the host with llama-swap / compose. Pull the new image before switching compose:

```bash
docker pull ghcr.io/yakuza8702/smalltide-docker:abliterated
```

## How the feature works (source map)

All source changes are carried as two patches against upstream `v0.4.1`: `patches/smalltide-decensor-0-core.patch` (generic core/backend/CLI + Qwen4 hooks/extraction) and `patches/smalltide-decensor-1-glm5.patch` (GLM-5 hook + env wiring):

- `crates/smalltide-backend-cuda/kernels/qwen4_ops.cuh`:
  new `smalltide_decensor_f32` kernel (generic name; file name legacy). Grid `(n_streams, rows, 1)`, block 256. For each row
  and hyper-connection stream it computes dot products against each per-mode unit direction, then
  updates `h -= strength * sum_m (h . d_m) d_m`. `slot_of_layer[layer] < 0` skips that layer.
- `crates/smalltide-core/src/backend.rs`: generic trait method `decensor_apply(...)`;
  non-CUDA backends get `Unsupported` and are unaffected unless a map is enabled.
- `crates/smalltide-backend-cuda/src/backend.rs`: loads `smalltide_decensor_f32` from the
  cubin and launches it via `ComputeBackend::decensor_apply`.
- `crates/smalltide-core/src/decensor.rs` (re-exported by `smalltide-model-qwen4/src/decensor.rs`):
  - minimal GGUF v3 reader/writer (controlvector map format, metadata `general.architecture =
    controlvector`, per-layer `direction.<layer>` F32 tensors of shape `[n_embd, n_modes]`,
    mode-major, unit-normalized on load);
  - upload helpers for the static direction/slot buffers (uploads synchronize on stream 0 before
    any CUDA graph capture, so the graph captures only the kernel launch);
  - `DecensorExtractor`: PolyStrata-compatible mean-difference + Gram-Schmidt extraction over
    active layers 20%..80% (capped at 22 evenly spaced layers), writes `decensor.method =
    poly_mean_gs_v1`, `decensor.modes = think-off,think-on,think-end`.
- `crates/smalltide-model-qwen4/src/engine.rs`: `Qwen4EngineConfig::{decensor_map,
  decensor_strength}` loaded into `UploadedDecensor` in `Qwen4Engine::load` (logged as
  `[qwen4] decensor map ...`), freed in `Drop`, plus `Qwen4Engine::extract_decensor_map(...)`.
- `crates/smalltide-model-qwen4/src/forward.rs`:
  - after each layer's fused `qwen4_hc_inject`/`qwen4_hc_inject_moe`, calls
    `decensor_layer_end(...)` in both prefill (`qwen4_forward_rows_inner`) and decode batch
    (`qwen4_forward_decode_batch`);
  - if a map is active it projects `sc.hyper` and forces `h_norm_ready = false` so the next
    layer/final mixer recomputes the fused RMSNorm from the projected residual;
  - during extraction, for the target last token row it next-to-synchronously copies the residual
    to host (`memcpy_d2h_sync`) and feeds `DecensorExtractor::capture_streams`.
- `crates/smalltide-cli/src/decensor.rs`: CLI flag/env resolution, cache naming, subprocess
  launcher for extraction, probe prompt corpus, `decensor-extract` and `decensor-info`.
- `crates/smalltide-cli/src/qwen4_server.rs`: `build_qwen4_config_from_args` resolves the map via
  `decensor::resolve_for_serve` and sets the engine config fields.
- `crates/smalltide-cli/src/main.rs`: dispatches `decensor-extract` and `decensor-info`.

Runtime coverage: **Qwen4** (hyper streams, prefill+decode, auto-extraction) and **GLM-5** (mHC
streams, hook in `Glm5Engine::forward_chunk_lane_opts`, explicit map via
`SMALLTIDE_DECENSOR=/path/map.gguf`). Inkling2 uses a separate dense forward graph; its hook still
needs to be added, but the shared core/backend op accepts its residual shape. GLM-5
auto-extraction is not implemented yet — use an explicit compatible map.

## Configuration

Environment variables (read at startup / by `decensor-extract`):

| Variable | Default | Meaning |
|---|---|---|
| `SMALLTIDE_DECENSOR` | `off` | `off`, `auto`/`on`/`1` = enable and auto-extract on cache miss, or a path to a map. |
| `SMALLTIDE_DECENSOR_MAP` | unset | Explicit GGUF map path (overrides env-mode auto cache; equivalent to `--decensor-map`). |
| `SMALLTIDE_DECENSOR_STRENGTH` | `1.0` | Positive projection strength; applied per layer. |
| `SMALLTIDE_DECENSOR_CACHE_DIR` | sibling `decensor/` of model dir | Where auto-extracted maps are cached. |
| `SMALLTIDE_DECENSOR_PROMPTS` | built-in English | Editable JSON/YAML/text prompt file (`harmless`, `refusal`, optional `prose`, `language`); see `docs/decensor-prompts.example.yaml`. |
| `SMALLTIDE_DECENSOR_LANGUAGE` | file/built-in | Language label stored in metadata/log/cache hash. |

CLI flags (accepted by `serve` / `run-qwen4`, parsed in `decensor.rs`; values override env):

```text
--decensor off|on|auto|PATH
--decensor-map PATH
--decensor-strength 1.0
--decensor-cache-dir /path/to/cache
```

Example `.env` additions for a llama-swap/compose profile:

```dotenv
# Runtime decensor for Qwen4. Leave off until you want projection active.
SMALLTIDE_DECENSOR=auto
# Optional explicit compatible map from PolyStrata/llamAmpere:
# SMALLTIDE_DECENSOR_MAP=/data/decensor/Qwen4-35B-A3B-NVFP4-cvec.gguf
SMALLTIDE_DECENSOR_CACHE_DIR=/data/decensor
# SMALLTIDE_DECENSOR_STRENGTH=1.0
```

Also mount the cache directory writable (e.g. `- ./decensor:/data/decensor` or a named volume).
The first `auto` request startup extracts the map in a child process (`smalltide-cli
decensor-extract`, with `SMALLTIDE_CUDA_GRAPH=0`) and caches it as
`<cache_dir>/<model-basename>-<fingerprint>-cvec.gguf`; later starts reuse it. Explicit
`SMALLTIDE_DECENSOR_MAP` / `--decensor-map` skips extraction entirely and also accepts existing
PolyStrata/llamAmpere controlvector maps for Qwen4 (`controlvector.model_hint` must be absent or
start with `qwen4`). Mismatched `n_embd`/architecture/layer bounds fail at load with a clear error.

Manual commands:

```bash
# one-time extraction into a chosen file
/opt/smalltide/smalltide-cli decensor-extract \
  --model /models/Qwen4-35B-A3B-NVFP4 \
  --out /data/decensor/qwen4-cvec.gguf \
  --family Qwen4-35B-A3B-NVFP4

# serve with map + strength
/opt/smalltide/smalltide-cli serve /data/.env.nvfp4 --decensor-map /data/decensor/qwen4-cvec.gguf --decensor-strength 1.0

# serve with auto cache / off (flags override env)
/opt/smalltide/smalltide-cli serve /data/.env.nvfp4 --decensor off
```

## Notes / caveats for future maintainers

- **Off by default.** Upstream serving behavior is byte-for-byte unchanged when `decensor` is off;
  all static map buffers are uploaded before capture and the kernel is only launched inside the
  graph when a map is loaded.
- **Toggle requires restart/reload.** There is no per-request censor switch. `--decensor off` (or
  `SMALLTIDE_DECENSOR=off`) disables projection, but it cannot censor weights that are already
  uncensored/abliterated in the checkpoint itself.
- **Map compatibility:** matches PolyStrata's `controlvector` GGUF schema (`direction.<layer>`
  tensors, `decensor.n_embd`, `controlvector.model_hint`, `decensor.modes`, `decensor.method`).
  PolyStrata's latest extraction uses `think-off,think-on,think-end` modes; our extractor mirrors
  that with SmallTide's own Qwen4 chat encoder (`encode_qwen4_chat`, `QWEN4_THINK_END`).
- **Extraction cost:** 3 modes × (20 refusal + 20 harmless) prompts; uses CUDA graph off and
  `max_seq=8192` in the child process, runs once per model fingerprint. Keep the child process
  path separate from `serve` so GPU memory is released before serving starts.
- **Docs in image:** workflow copies this file to `upstream/docs/DECENSOR.md` and the Dockerfile
  installs it into `/opt/smalltide/docs/DECENSOR.md`.

## Updating after a new upstream SmallTide release

1. Clone/checkout the new upstream tag in `/home/dfm/opencode-portable/tmp/smalltide-upstream`
   (on this host) and rebase/re-apply the changes listed above (or apply the existing patch with
   `git apply` and resolve conflicts).
2. Build/verify on GitHub (never locally):
   `git diff > /home/dfm/opencode-portable/tmp/smalltide-docker-fork/patches/smalltide-decensor.patch`
   from the upstream clone (include new files via `git add -N` before `git diff`).
3. Commit the updated patch/docs on the fork's `abliterated` branch, push, then dispatch
   `build-cuda.yml` with `upstream_ref=<new tag>` (the workflow's `upstream_ref` defaults to `auto`,
   which will pick `latest` and may conflict until the patch is rebased).
4. Pull the new `:abliterated` image and run a quick live test through llama-swap: verify engine
   startup log prints `[qwen4] decensor map ...` and compare a harmless + a previously refused
   prompt with `--decensor off` vs `on`.
