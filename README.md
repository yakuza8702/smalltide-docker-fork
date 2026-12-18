# smalltide-docker

CUDA container for [SmallTide](https://github.com/raspy135/SmallTide) built by GitHub Actions and
pushed to `ghcr.io/yakuza8702/smalltide-docker`.

## `abliterated` branch: Qwen4 runtime decensor

The `abliterated` branch adds runtime decensor support for the Qwen4 engine (llamAmpere/PolyStrata
controlvector GGUF maps, plus built-in map extraction) via
`patches/smalltide-decensor.patch`. Workflow runs dispatched from this branch apply the patch
against upstream `v0.4.1`, stage `docs/DECENSOR.md` into the image, and publish
`ghcr.io/yakuza8702/smalltide-docker:abliterated` (plus `:cuda-abliterated` and
`:<version>-abliterated`). Main-branch builds still publish `:latest`.

See [`docs/DECENSOR.md`](docs/DECENSOR.md) for the workflow, architecture, env/CLI flags, map
compatibility and how to rebase/update the patch on future upstream releases.

Upstream ships **no Linux x86_64 prebuilt at all**: its CUDA tarball is `linux-aarch64` (DGX
Spark / GB10) and its x64 builds are Windows zips. So this repo **compiles SmallTide from upstream
source for linux/amd64**, following upstream's own `docker/Dockerfile.cuda` recipe: an
`nvidia/cuda` builder embeds `sm_120,sm_89,sm_86,sm_80` cubins (RTX 50/40/30 & RTX PRO) in
`smalltide-cli`, and the runtime image needs only the NVIDIA driver's `libcuda.so.1`, injected by
the NVIDIA container runtime. The image is therefore **linux/amd64** — it does not run on ARM64
hosts (use upstream's tarball/image there).

## How the image is built

`Dockerfile.cuda` is two stages:

| stage | base | what happens |
|---|---|---|
| build | `nvidia/cuda:12.8.1-devel-ubuntu24.04` (**linux/amd64**) | Rust + nvcc compile of the checked-out upstream tree (`cargo build -p smalltide-cli`); verifies every requested `.cubin` is non-empty and the binary is ELF x86-64; stages binary + scripts/profiles/bench/VERSION into `/out` |
| final | `ubuntu:24.04` (**linux/amd64**) | install `tini` + `python3` + `curl`, copy the compiled tree to `/opt/smalltide` |

The workflow checks out the newest upstream release first and builds with that tree as the Docker
context, so each run follows upstream's latest sources and packaging.

## Running the workflow

**Actions → "Build SmallTide CUDA image" → Run workflow**

| input | default | meaning |
|---|---|---|
| `upstream_ref` | `auto` | upstream tag/branch to build; `auto` resolves the newest `raspy135/SmallTide` release |
| `cuda_archs` | `sm_120,sm_89,sm_86,sm_80` | NVIDIA architectures to embed in the binary |
| `base_image` | `ubuntu:24.04` | amd64 runtime base the compiled tree is laid into |
| `push` | true | push to ghcr.io (off = build only) |

Tags pushed follow the upstream release version: `ghcr.io/yakuza8702/smalltide-docker:latest`,
`:<upstream version>` (e.g. `0.3.8`), `:cuda-<upstream version>` and `:cuda-latest` — all the same
digest, so versions stay distinguishable. The run ends with a smoke test that checks
`/opt/smalltide/VERSION` matches the upstream release version, that `smalltide-cli` is an x86-64
ELF, and that `tini`, `python3` and `scripts/download_qwen4.sh` are present.

If you pull without credentials, set the package visibility to **Public** under
GitHub → Settings → Packages.

## Running the container

Auto-install is disabled: `SMALLTIDE_AUTO_SETUP=0` is baked into the image and set again in
`compose.yaml`, and the entrypoint calls `smalltide-cli serve /data/.env` directly instead of the
base image's cloud-bench entrypoint. Nothing downloads or packs by itself.

```bash
# 1. weights + drafter into models/ (resumable, ~21 GB)
./download.sh

# 2. pack the NVFP4 experts once (skipped automatically when experts_*.stide already exists)
docker compose run --rm smalltide /opt/smalltide/smalltide-cli pack-qwen4 \
  /data/models/Qwen4-35B-A3B-Unbound-NVFP4

# 3. serve
docker compose up -d
curl -s http://127.0.0.1:8154/health
curl -s http://127.0.0.1:8154/v1/models
```

`compose.yaml` publishes `0.0.0.0:8154->8000` (override with `SMALLTIDE_BIND_PORT`), reserves all
NVIDIA GPUs, sets `shm_size: 16g` and `memlock: -1`, and bind-mounts this folder at `/data`.
Port 8154 is shared with `polystrata` — stop that container first or this one crash-loops on the bind.

`.env` holds the hand-written 12 GB class profile (RTX 3060 LHR, `sm_86`): `SMALLTIDE_MAX_SEQ=262144`,
`KV_POOL_TOKENS=262144` (new in 0.3.6), elastic KV from 16K, 1 lane, prefill chunk 512, FP8 dense +
lm_head, `EXPERT_VRAM_MB=7728` / `EXPERT_RAM_MB=30700` / `PLE_RAM_MB=256`, TideLM rescue thresholds
0.10 / 0.25 / 160.

## Replacing the run stuck on 0.3.4

`../smalltide/compose.yaml` pins `ghcr.io/raspy135/smalltide:cuda-0.3.4`. To move that deployment
onto this image without touching its data volume:

```bash
SMALLTIDE_IMAGE=ghcr.io/yakuza8702/smalltide-docker:latest \
  docker compose -f ../smalltide/compose.yaml up -d
```

or point that compose file's `image:` at `ghcr.io/yakuza8702/smalltide-docker:latest`. The `.env`
here is a copy of the working one plus `SMALLTIDE_AUTO_SETUP=0` and `SMALLTIDE_KV_POOL_TOKENS`.

## Files

| path | purpose |
|---|---|
| `Dockerfile.cuda` | two-stage build: compile upstream source in a CUDA devel builder (amd64), lay the tree into an amd64 base |
| `.github/workflows/build-cuda.yml` | dispatch workflow: fetch upstream ref, apply `patches/*.patch`, stage `docs/`, buildx linux/amd64 compile + push, smoke test |
| `patches/smalltide-decensor.patch` | Qwen4 runtime decensor patch applied to upstream `v0.4.1` on the `abliterated` branch |
| `docs/DECENSOR.md` | full workflow/architecture/config docs for the `abliterated` branch and runtime decensor |
| `compose.yaml` | runs the image, auto-install off, GPU reservation, port 8154 |
| `.env` | 12 GB class engine profile for the Qwen4 checkpoint |
| `download.sh` | resumable weights + drafter download |