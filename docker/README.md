# Container image

`docker/Dockerfile.runtime` plus `.github/workflows/build.yml` build and publish the
serving image. The workflow compiles the engine on the runner, stages the release tree and
assembles it on a small runtime base; no compiler or CUDA development package enters the
final image.

The image is `ghcr.io/<owner>/<repo>` (lowercased), tagged:

| Event | Tags |
| --- | --- |
| release created | `<tag>-cuda13.0`, and `latest` unless the release is a prerelease |
| `workflow_dispatch` | `sha-<7>-cuda13.0`, plus the optional `image_tag` and `latest`; `tag` selects the source ref and `overlay_ref` the `docker/` directory |

A tag or `image_tag` that already contains `cuda` is used as written. Ordinary commits do
not build an image; run the workflow by hand for a commit that needs one. A draft release
builds when it is created, because that is the event a release workflow can receive before
`release.yml` publishes the draft with `GITHUB_TOKEN` (a publish by that token starts no
workflow). The GHCR package is created on the first push; a package published with
`GITHUB_TOKEN` is private by default, so set it public in the package settings if the image
is pulled without logging in.

### Following upstream releases in a fork

GitHub does not deliver another repository's `release` event to a fork, so
`.github/workflows/sync-release.yml` polls `jesdga95/basalt` once an hour. When the latest
release's image is not published it dispatches `build.yml` on `main` with `tag=<release>`,
`overlay_ref=main`, `image_tag=<release>` and `latest=true`. `build.yml` checks the release
tag out, overlays `docker/` from `main`, and compiles that tag; no branch in the fork has to
carry the upstream tree. That avoids the push a `release-image` branch would need, which
`GITHUB_TOKEN` refuses when the upstream tree changes a file under `.github/workflows/`.

`main` is synced only when the optional `SYNC_TOKEN` secret is present; it must have the
`workflow` scope (classic) or Workflows write (fine-grained), because the rebase carries
upstream's workflow files. Without it the image still follows every release; update `main`
with a local rebase. The image of a tag that is already published is not rebuilt.

## How it is built, and why it is small

The workflow has two halves:

1. **Compile on the runner.** The engine is built with the same CUDA 13.0 packages and the
   same ccache key as `ci.yml` and `release.yml`, using the release configure flags, so a warm
   cache from a previous CI run is reused. Only `basalt` and `basalt-vision` are built:
   `basalt-bench` and `basalt-device` are not shipped. Nothing is compiled inside Docker.
2. **Assemble the image.** The staged tree is copied onto a plain Ubuntu 24.04 base with the
   Python runtime and the CUDA runtime libraries the engine actually loads. The venv is created
   in a separate stage at `/opt/basalt/.venv`, from `pyproject.toml` and `uv.lock`, the path it
   has in the final image.

The size comes from the final base, not from stripping the application:

| Layer | This image | `nvidia/cuda:*-runtime` |
| --- | --- | --- |
| Ubuntu 24.04 | ~30 MB compressed | included |
| CUDA runtime libraries | `cudart` < 1 MB + cuBLAS 416 MB compressed | ~1.5 GB compressed |
| Compiler, headers, samples | none | none |
| Application (2 binaries, server, venv, profiles, flags, draft vocabularies) | `/opt/basalt` is 332 MB on disk | ~150 MB compressed |

`nvidia/cuda:13.0.3-runtime-ubuntu24.04` is 1.54 GiB compressed; nearly all of it is cuFFT,
cuSPARSE, cuSOLVER, NPP, NCCL, NVRTC and friends, none of which Basalt opens. The engine
links the CUDA runtime statically and loads only `libcublas.so.13` (which brings
`libcublasLt.so.13`); the release image `v0.9.0-cuda13.0` is 1,012 MiB on disk (569 MiB
compressed), and `v0.7.2-cuda13.0` was 998 MiB (559 MiB). The workflow prints the exact size
on every build.

The image keeps the upstream entrypoint and layout: `/opt/basalt` is the install root,
`/data` holds `basalt_config.json` (and, since `HOME` points there, the per-model cache), and
`/models` holds the `.basalt` packs. The server still finds `.venv/bin/python` and
`data/profiles`, `data/flags.toml` and the draft vocabularies (`data/draft-vocab`) relative
to `bin/basalt`.

## Running it

A Blackwell GPU (sm_120) and an NVIDIA driver from the R580 branch or newer are required, the
same as for the release archives. The host needs the NVIDIA container runtime.

```sh
docker run -d --name basalt --gpus all \
    -v /srv/basalt/appdata:/data \
    -v /srv/basalt/models:/models \
    -p 8080:8080 \
    ghcr.io/<owner>/basalt:latest
```

`/data/basalt_config.json` names the packs by their mount path, for example
`/models/Qwen3.8-FN-NVFP4-DQ6_K.basalt`, and `server.port` must match the published port.
The entrypoint is `basalt serve --config /data/basalt_config.json --host 0.0.0.0`; arguments
after the image name are appended (`--api-key KEY`, `--gpu 0,1`, ...).

## Unraid

`docker/unraid/basalt.xml` is an Unraid Docker template for this image. It publishes 8080,
mounts `/mnt/user/appdata/basalt` on `/data` and `/mnt/user/models/basalt` on `/models`, adds
`--runtime=nvidia`, and exposes `NVIDIA_VISIBLE_DEVICES` (`all`, or one GPU UUID from
`nvidia-smi -L`) and `NVIDIA_DRIVER_CAPABILITIES`.

To install it, copy the XML to `/boot/config/plugins/dockerMan/templates-user/` on the Unraid
server, then use Docker -> Add Container and pick the `basalt` template. The host needs the
Unraid NVIDIA driver plugin and an R580 or newer driver. The template pulls the image this
workflow publishes; the GHCR package must be public (or the server logged in to GHCR) for
the pull to work. Put `basalt_config.json` in the appdata folder before starting the
container; without it the server exits at startup.

## Building by hand

The Dockerfile expects a staged tree, not the repository. This is what the workflow does;
run it from the repository root after a normal build (`bin/` is at the top of the tree):

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF \
    -DBASALT_MODELS=all -DBASALT_PYTHON_ENV=OFF -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build build -j"$(nproc)" --target basalt basalt-vision

ctx="$(mktemp -d)"
mkdir -p "$ctx/bin" "$ctx/tools/migrations" "$ctx/data"
install -m 0755 bin/basalt bin/basalt-vision "$ctx/bin/"
cp -a serve "$ctx/serve"
rm -rf "$ctx/serve/tests"
find "$ctx/serve" -type d -name __pycache__ -prune -exec rm -rf {} +
install -m 0644 tools/tokenizer.py tools/model_file.py "$ctx/tools/"
install -m 0644 tools/migrations/config_v1_to_v2.py "$ctx/tools/migrations/"
mkdir -p "$ctx/data/profiles" "$ctx/data/draft-vocab"
cp -a data/profiles/. "$ctx/data/profiles/"
cp -a data/draft-vocab/. "$ctx/data/draft-vocab/"
install -m 0644 data/flags.toml "$ctx/data/flags.toml"
install -m 0644 pyproject.toml uv.lock LICENSE THIRD_PARTY_LICENSES "$ctx/"
cp docker/Dockerfile.runtime "$ctx/Dockerfile"
docker build -t basalt "$ctx"
```

Building needs no GPU. The base image, the CUDA packages and uv 0.12.19 are fetched during
the build; the venv stage runs `uv sync --locked` for `pyproject.toml` and `uv.lock`.

## What is not in the image

- **FFmpeg.** Video input loads the FFmpeg shared libraries at run time; the image does not
  install them, so video is off. Add `libavformat60 libavcodec60 libavutil58 libswscale7` to
  the final stage (and `video` to `NVIDIA_DRIVER_CAPABILITIES` for NVDEC) if it is needed.
- **`basalt-bench` and `basalt-device`.** Benchmarking and device probing run from a release
  archive or a source build, not from this image.
- **`data/bench` and `docs/`.** The server does not read them.

The image's CUDA libraries are fixed to the `13-0` apt series (`CUDA_SERIES` build arg) and
the binaries are compiled with CUDA 13.0.2 (`CUDA_VERSION` in the workflow). Moving both to a
newer minor version is a two-line change; the image tag suffix is derived from `CUDA_SERIES`.
