# smalltide-docker

CUDA container for [SmallTide](https://github.com/raspy135/SmallTide) built by GitHub Actions and
pushed to `ghcr.io/yakuza8702/smalltide-docker`.

Upstream ships **no CUDA image for 0.3.7**: GHCR `raspy135/smalltide` only carries
`cuda-0.2.3`, `cuda-0.3.4` and `cuda-latest` (same digest as `cuda-0.3.4`), and the v0.3.7 release
assets are `linux-aarch64-cuda.tar.gz` plus two Windows zips — no linux-x86_64 binary. So instead of
compiling, this repo downloads that precompiled aarch64 tree (sha256-verified) and lays it into an
arm64 Ubuntu base. The image is therefore **linux/arm64** and the build is a single download + apt
install — no Rust/CUDA compile, which keeps it well inside the GitHub Actions free tier.

## How the image is built

`Dockerfile.cuda` is two stages and does **not** compile anything:

| stage | base | what happens |
|---|---|---|
| fetch | `ubuntu:24.04` (build platform) | `curl` the upstream `smalltide-v0.3.7-linux-aarch64-cuda.tar.gz`, verify its sha256, unpack to `/out` |
| final | `ubuntu:24.04` (**linux/arm64**) | install `tini` + `python3` + `curl`, wipe `/opt/smalltide`, copy the precompiled tree in |

The precompiled `smalltide-cli` is aarch64, so the workflow builds with `--platform linux/arm64` and
runs the smoke test under QEMU. The binary needs only the NVIDIA driver's `libcuda.so.1` at run time
(no CUDA Toolkit), injected by the NVIDIA container runtime.

## Running the workflow

**Actions → "Build SmallTide CUDA image" → Run workflow**

| input | default | meaning |
|---|---|---|
| `upstream_ref` | `v0.3.7` | upstream tag/branch to build; `auto` resolves the newest `raspy135/SmallTide` release |
| `base_image` | `ubuntu:24.04` | arm64 runtime base the precompiled tree is laid into |
| `push` | true | push to ghcr.io (off = build only) |

Tags pushed: `ghcr.io/yakuza8702/smalltide-docker:latest` and `:<upstream version>` (e.g. `0.3.7`),
so versions stay distinguishable. The run ends with a smoke test that checks `/opt/smalltide/VERSION`
matches the resolved version and that `smalltide-cli`, `tini`, `python3` and
`scripts/download_qwen4.sh` are present.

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
SMALLTIDE_IMAGE=ghcr.io/yakuza8702/smalltide-docker:0.3.7 \
  docker compose -f ../smalltide/compose.yaml up -d
```

or point that compose file's `image:` at `ghcr.io/yakuza8702/smalltide-docker:latest`. The `.env`
here is a copy of the working one plus `SMALLTIDE_AUTO_SETUP=0` and `SMALLTIDE_KV_POOL_TOKENS`.

## Files

| path | purpose |
|---|---|
| `Dockerfile.cuda` | two-stage build: fetch the precompiled aarch64 tree, lay it into an arm64 base (no compile) |
| `.github/workflows/build-cuda.yml` | dispatch workflow: resolve version, QEMU + buildx arm64 build, push, smoke test |
| `compose.yaml` | runs the image, auto-install off, GPU reservation, port 8154 |
| `.env` | 12 GB class engine profile for the Qwen4 checkpoint |
| `download.sh` | resumable weights + drafter download |