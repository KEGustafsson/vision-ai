# Prebuilt images and releases

The vision service is published as ready-made container images, so a boat no
longer has to build one from source (an hour or more on a Jetson). Each
release also carries compose files that pull those images. This page covers
installing from a release, updating, calibrating, and cutting a release.

The Signal K plugin's webapp shows the same steps, filled in for the user's
hardware and camera addresses, whenever it cannot reach the container.

## Images

All images are on GitHub Container Registry as
`ghcr.io/kegustafsson/vision-ai:<tag>`:

| Variant | Tag | Platforms | Hardware | Compose file |
|---------|-----|-----------|----------|--------------|
| DeepStream, JetPack 6 | `X.Y.Z-deepstream` | arm64 | Jetson Orin (L4T R36), DeepStream 7.1 | `docker-compose.deepstream.yml` |
| DeepStream, JetPack 5 | `X.Y.Z-deepstream-xavier` | arm64 | Jetson Xavier (L4T R35), DeepStream 6.3 | `docker-compose.deepstream-xavier.yml` |
| TensorRT | `X.Y.Z-jetson` | arm64 | Jetson Orin, Ultralytics on TensorRT | `docker-compose.jetson.yml` |
| CPU | `X.Y.Z-cpu` | amd64, arm64 | any computer, no GPU (about 5 fps) | `docker-compose.cpu.yml` |
| Mock | `X.Y.Z-mock` | amd64, arm64 | none: synthetic cameras, for bench tests | `docker-compose.mock.yml` |

Tags:

- `X.Y.Z-<variant>`: a release. Use these; the release's compose files do.
- `<variant>` (e.g. `deepstream`): the latest stable release (1.0.0 or later).

Only release images are published. Builds of `main` and pull requests are not
pushed, and after each release every image in the package that is not a
published release's is deleted (see [Registry cleanup](#registry-cleanup)).
The compose files in `deploy/` of a git checkout therefore have no default
version: set `VISION_AI_VERSION` in `.env` to a release, e.g. `0.2.0`.

The CPU and TensorRT images carry PyTorch weights: COCO's YOLO11n
(`models/yolo11n.pt`) and the archipelago model (`models/archipelago.pt`,
v12). Each DeepStream image carries ONNX files instead (the COCO YOLO11n export
and `archipelago.onnx`, v12 at 768) and the nvinfer parser for its DeepStream
version. The TensorRT engine is never in
an image, because an engine only runs on the board and TensorRT version that
built it.

The DeepStream and CPU images run the archipelago model by default; the
TensorRT image stays on COCO, since its engine is built on the board. The
archipelago model needs Signal K plugin 0.2.0 or newer (see [Update](#update)). For the stock COCO
model, set `VISION_DETECTOR_MODEL=coco` in `.env` (on CPU also
`VISION_MODEL_PT=yolo11n.pt`; on TensorRT also
`VISION_MODEL_ENGINE=yolo11n.engine`, which also overrides an engine a mounted
`jetson.yaml` selects). To run your own model, or v12's 640 export on a
Xavier, see [training-archipelago.md](training-archipelago.md#use-it).

Run the image whose version matches the Signal K plugin. Both sides use the
`DetectionEvent` contract (`docs/event-schema.md`), and a matching release is
the only combination that has been tested together. The plugin's setup guide
always points at its own version.

## Install from a release

The steps are the same for every variant: download its compose file, save
the camera addresses, and start it. Run them on the computer that has the
GPU and can reach the cameras. Replace `0.2.0` with the plugin's version
(shown in the Signal K App Store):

```bash
mkdir -p ~/vision-ai && cd ~/vision-ai
curl -fsSLO https://github.com/KEGustafsson/vision-ai/releases/download/v0.2.0/docker-compose.deepstream.yml
```

```bash
(umask 077
touch .env && chmod 600 .env && cat > .env <<'EOF'
VISION_CAMERA_FORWARD_URL='rtsp://user:password@192.168.1.10:554/stream'
VISION_CAMERA_AFT_URL='rtsp://user:password@192.168.1.11:554/stream'
EOF
)
```

The addresses usually hold camera passwords, so `.env` is made readable by
you only before they are written, and nothing is written if that fails. Keep the single quotes: Compose reads an
unquoted value with a `$` in it as a variable, which would change a password
such as `pa$word`. A password containing `'` needs double quotes instead,
with `$` written as `$$`, `"` as `\"` and `\` as `\\`. The plugin's setup
guide writes the file this way for you.

```bash
docker compose -f docker-compose.deepstream.yml pull &&
  docker compose -f docker-compose.deepstream.yml up -d
```

```bash
curl -s http://127.0.0.1:7000/health
```

Notes per variant:

- **Jetson (all three):** needs the NVIDIA Container Runtime
  (`docker info | grep -i runtime` lists `nvidia`). Set full power mode
  first, as in [Jetson setup](jetson-setup.md#1-prerequisites-on-the-jetson).
- **DeepStream:** the first start builds the TensorRT engine from the ONNX,
  which takes several minutes and a lot of RAM (on a Xavier, stop other heavy
  containers until `/health` answers). The engine is kept in a Docker volume,
  so later starts take seconds.
- **TensorRT (`jetson`):** build the engine once before the first start, into
  the `models` volume:

  ```bash
  docker compose -f docker-compose.jetson.yml run --rm vision-service \
    python3 scripts/export_engine.py --weights models/yolo11n.pt --imgsz 640
  ```

- **CPU and the Jetson variants** refuse to start without both camera
  addresses. In `cpu` mode a camera with no address falls back to the
  synthetic test picture, whose made-up person in the water would raise a real
  man-overboard alarm.
- **Mock** needs no `.env`. It makes up its targets, including that person in
  the water on the aft camera, so use it on a test server only.

Every stack listens on `127.0.0.1:7000` only, because the service has no
authentication. The Signal K plugin reaches it there and passes the video
through behind Signal K's own login. If Signal K runs in a container, give
that container host networking, or set the plugin's **Vision container base
URL** to an address it can reach.

### Signal K on another computer

Running both on the same computer is simplest. If Signal K runs elsewhere,
don't publish port 7000 on the boat's network: anyone on it could then watch
the cameras and change detection settings. Reach it through an SSH tunnel
from the Signal K computer instead:

```bash
ssh -N -L 7000:127.0.0.1:7000 user@vision-computer
```

and leave **Vision container base URL** at `http://localhost:7000`. Keep the
tunnel up across reboots with `autossh` or a systemd service, and log in with
an SSH key rather than a password. An authenticated reverse proxy (HTTPS
with a login) on the vision computer also works; then set the base URL to
that proxy's address.

## Update

**Update the Signal K plugin first**, to the same version as the container.
From release 0.2.0 on, the DeepStream and CPU images run the archipelago
model by default, so an update from an older release switches them from COCO
to a model that reports vessels as `boat`, `sailboat` and `ship`.
A plugin older than 0.2.0 drops all of them before collision and dark-target
alerting, even though the boxes still show on the video overlay. If the plugin
cannot be updated yet, set `VISION_DETECTOR_MODEL=coco` in `.env` (on CPU also
`VISION_MODEL_PT=yolo11n.pt`) before updating the container. If `.env` on
CPU sets `VISION_MODEL_PT` to weights of your own without a
`VISION_DETECTOR_MODEL` line, add one naming the model those weights were
trained as (`coco` for a COCO-class checkpoint) before updating: older
releases selected `coco` by default, and the service refuses weights whose
classes do not match the selected model, so it would start with no detector.
A calibration config folder copied out of an older image (see
[Calibrate](#calibrate)) still selects `coco`; see
[training-archipelago.md](training-archipelago.md#use-it) to switch it.

Next, if `.env` has a `VISION_AI_VERSION` line (the `deploy/` files of a git
checkout need one), change it to the new version, or delete it when you have
switched to a release's compose file. It overrides the version a release's
compose file is pinned to, so `up` would otherwise start the old image again.

Then download the compose file of the new release:

```bash
cd ~/vision-ai
curl -fsSLO https://github.com/KEGustafsson/vision-ai/releases/download/v0.2.0/docker-compose.deepstream.yml
```

It replaces your edited one, with its mounts commented out again. If you had
uncommented the `./config` calibration mount (or, on CPU, the `volumes:` line
and the `./archipelago.pt` mount), uncomment them again **now, before you
start it**: otherwise the image's default calibration runs, and bearings and
ranges are wrong without any error.

Then pull the new image and start it. Docker replaces the container:

```bash
docker compose -f docker-compose.deepstream.yml pull &&
  docker compose -f docker-compose.deepstream.yml up -d
```

`pull` fetches the release's images even when an image with the same tag is
already on the machine (`up -d` alone would run that one), for example from a
withdrawn build that was later published again under the same version. If it
fails, `up -d` does not run, so the old image is not started in its place.

On the TensorRT variant (`docker-compose.jetson.yml`), build the engine
between `pull` and `up -d`: its `models` volume is named per release
(`vision-ai-models-0.2.0`, …), so a new release starts without one rather
than with one built for an older TensorRT, and the service loads its detector
only when it starts. `export_engine.py --for-config` builds the engine the
service will open, as your `.env` and mounted config select it: the model's
weights, the engine path it loads, its `imgsz`, and a batch 1-2 engine when
`batch_cameras` is on. It prints what it builds. It builds only from the
weights the image ships for that model, and refuses, before `up -d` replaces
the running container, when there are none (a model no image ships) or when
the copy in the models volume is not the image's: a volume an earlier build
of the same release created, or weights of your own. Build from the volume's
copy as it is by adding `--weights <path>` (the refusal names the path), or
copy the image's in as below. If your engine was built from weights of your
own, copy them into the new volume and add `--weights models/<their file>`:
without it the engine is built from the image's weights for the model, not
yours. `--dry-run` prints the plan without building.
A finished build replaces the engine in one step; a failed one leaves it as
it was.

```bash
C="docker compose -f docker-compose.jetson.yml"
$C pull &&
  $C run --rm vision-service python3 scripts/export_engine.py --for-config &&
  $C up -d
```

To build from the image's weights after a refusal, take the file the refusal
names out of the image under another name, copy it into the volume, and
build again. `.env` is not changed, so the model and engine path it selects
stay as they are (use your release's version). A different file the volume
held, weights of your own for example, is kept beside it as
`models/<name>.before-<UTC time>`, and the copy stops if it cannot be kept;
it stays in this release's `models` volume, so to keep it past this release,
copy it out with
`$C run --rm --no-deps -T vision-service cat models/<that name> > <that name>`.

```bash
W=archipelago.pt                                # the file the refusal names
I=ghcr.io/kegustafsson/vision-ai:0.2.0-jetson
C="docker compose -f docker-compose.jetson.yml"
docker pull "$I" &&
  docker run --rm --entrypoint cat "$I" "/opt/vision-service/models/$W" > "$W.image.part" &&
  mv "$W.image.part" "$W.image" &&
  $C run --rm --no-deps -T -e W="$W" vision-service sh -c 'set -e
      cat > "models/$W.part"
      if [ -e "models/$W" ] && ! cmp -s "models/$W.part" "models/$W"; then
        b="models/$W.before-$(date -u +%Y%m%dT%H%M%SZ)"
        [ ! -e "$b" ]
        cp -p "models/$W" "$b"
        echo "kept the earlier $W as $b"
      fi
      mv -f "models/$W.part" "models/$W"' < "$W.image" &&
  $C run --rm vision-service python3 scripts/export_engine.py --for-config &&
  $C up -d
```

If it was started without the engine, `/health` lists
`detector unavailable (init failed)` for every camera: build the engine as
above, then `$C restart vision-service`. List and remove old volumes with
`docker volume ls` and `docker volume rm`.

A DeepStream volume holds both models' ONNX files, about 50 MB, and their
engines once built. Docker fills a new volume from the image, so a disk with
less room than that fails at `up -d`; free space and run it again.

On DeepStream the container notices that the image changed and, on its first
start, copies the new image's ONNX, pgie configs and labels into its volume
and deletes every engine in it, then builds a new one (several minutes again).
Files you added, such as another model's ONNX, are kept, and so is an
`archipelago.onnx` you copied over the image's: the refresh replaces that file
only while it is missing or one an image shipped. Their engines are deleted
too, so the first start with that model rebuilds its engine as well.
Archipelago is the default from 0.2.0 on, so a kept `archipelago.onnx` of your
own runs after the update even if it lay unused under COCO before (the log
shows `keeping archipelago.onnx (not one an image shipped)`). If it is the
Xavier's 640 export, set `detector.imgsz: 640` in a mounted config as in
[v12's README](../training/archipelago_models/v12/README.md#on-the-boat-xavier-nx-at-640):
inference runs at the file's own size either way, but `imgsz` sets the
tracker's working size, and 768 costs a Xavier more than the 640 file needs.
Or keep COCO with `VISION_DETECTOR_MODEL=coco` in `.env`.
An edit made inside the volume to one of the image's own files (say a pgie
setting) is replaced: keep such tuning in a source build, or re-apply it. If a
refresh is interrupted, the next start runs it again. The image's
`archipelago.onnx` is copied in only while as much again stays free, so the
copy never takes the room the selected model's engine and records (or a
rollback's refresh) still need. Without that room, the rest is still
refreshed, but the archipelago model refuses to start
(`not installing archipelago.onnx`, then `cannot refresh archipelago.onnx`)
until a start finds the room and copies it in. Archipelago is the default, so
that means **no detection** until then: free space on the disk and restart,
or set `VISION_DETECTOR_MODEL=coco` in `.env` and run `up -d` meanwhile.

## Calibrate

The images use the calibration shipped in `vision-service/config/`. To set
the horizon, camera height, field of view and bearing offsets for the boat
(see [Geometry & calibration](geometry.md)), copy the files out, edit them,
and mount them back:

```bash
docker compose -f docker-compose.deepstream.yml cp vision-service:/opt/vision-service/config ./config
# edit config/deepstream.yaml (or cpu.yaml / jetson.yaml)
```

Then uncomment the `./config:/opt/vision-service/config:ro` line in the
compose file (on CPU also the `volumes:` line above it, which is commented
out there too) and run `docker compose ... up -d` again. An update replaces
the compose file, so uncomment it again after each one (see [Update](#update)).

That folder selects the model of the release it was copied from.

### Go back to a release older than 0.2.0

On DeepStream, check the disk first, while `.env` and the compose file are
still 0.2.0's. The older release reuses the same deepstream volume, and its first
start refreshes it and builds a COCO engine there, so it needs room
(`df -h /var/lib/docker`: a few hundred MB free). If there is not, free space
on the host. Or stop the service and remove the archipelago model 0.2.0
installed, which the older release does not use. The command below removes it
(and its engines) only if its sha256 is one an image shipped, the same record
the refresh goes by; an `archipelago.onnx` of your own is kept, and then free
space on the host instead. The older compose file has the same name, so run
this before you download it: with the older file in place, this command would
first pull that release's image, and a full disk can stop the pull.

```bash
C="docker compose -f docker-compose.deepstream.yml"   # on a Xavier: docker-compose.deepstream-xavier.yml
$C stop vision-service &&
  $C run --rm --no-deps --entrypoint sh vision-service -c '
    cd /opt/vision-service/deepstream || exit 1
    [ -f archipelago.onnx ] || exit 0
    h=$(sha256sum archipelago.onnx | cut -d" " -f1)
    if [ -n "$h" ] && cat .archipelago.onnx.shipped \
         /opt/vision-service/deepstream-image/.archipelago.onnx.shipped 2>/dev/null |
         grep -qx "$h"; then
      rm -f archipelago.onnx archipelago.onnx_b*.engine && echo "removed the image model"
    else
      echo "archipelago.onnx is not one an image shipped: kept"
    fi'
```

Then use that release's own compose file, not 0.2.0's: download it from the
release (for example
`https://github.com/KEGustafsson/vision-ai/releases/download/v0.1.0/docker-compose.deepstream.yml`),
and set `VISION_AI_VERSION` in `.env` to that release or delete the line. An
older image run from a 0.2.0 compose file gets the model variables as empty
values, which older releases reject, and the service does not start.

With a calibration folder mounted, first set `model: coco` in it (on CPU also
`model_pt: yolo11n.pt`, on TensorRT also `model_engine: yolo11n.engine`). On a
Xavier that ran v12's 640 file, also set `imgsz` back to 768 in
`config/deepstream.yaml`: the older release's COCO model is built at 768, and
`imgsz` sets the tracker's size too.
Releases older than 0.2.0 do not know `archipelago`, and the whole service
refuses to start with it selected. Uncomment the folder's mount in the older
compose file too.

On TensorRT, each release keeps its engines in its own `models` volume, so
build `yolo11n.engine` for the release you go back to before starting it: run
the `export_engine.py` command shown in that release's compose file header,
with that compose file.

Then pull the older release's image and start it, with the older compose file
(on TensorRT after building its engine):

```bash
C="docker compose -f docker-compose.deepstream.yml"   # the older release's file for your variant
$C pull &&
  $C up -d
```

## Build from source instead

The compose files at the repository root still build the images on the
board from a git checkout. Use them to change the code, pin a different base
image, or run offline. See [Jetson setup](jetson-setup.md) and
[DeepStream GPU pipeline](jetson-deepstream.md).

## How images are built

`.github/workflows/docker-images.yml` builds every variant on a native runner
for its architecture (GitHub's arm64 runners for the Jetson images, so nothing
is built under emulation), bakes in the YOLO11n weights from a pinned
Ultralytics release and the committed archipelago v12 files from the
checkout, and joins the per-architecture images into one tag. It
runs:

- on every pull request and push to `main` that touches `vision-service/` or
  `deploy/`: all variants, built but not pushed;
- from `release.yml` on a version tag: all variants, pushed as
  `X.Y.Z-<variant>`, the only images ever pushed.

Layer cache lives in the GitHub Actions cache, not in the registry.

The Jetson and DeepStream images are built on runners with no GPU. Building
them needs no GPU, but it means CI only proves they build: the pipeline itself
is verified on the boat (see [Onboard verification](onboard-verification.md)).
On JetPack 5 the DeepStream Python binding also needs L4T libraries that only a
Jetson's NVIDIA container runtime provides, so the Xavier image's build in CI
cannot import it. It checks instead that everything else the binding needs is
in the image; a build on the Xavier itself still imports it.

## Registry cleanup

`.github/workflows/ghcr-cleanup.yml` keeps only release images in
`ghcr.io/kegustafsson/vision-ai`. It runs as the last job of `release.yml`,
once the GitHub Release exists, and deletes every package version that does
not belong to a release version: images of a withdrawn release, a bare variant
tag left pointing at one, untagged leftovers and any other tag. A release
version is that of a published GitHub Release or of a `v*` git tag, and its
images are the tags `X.Y.Z-<variant>` and `X.Y.Z-<variant>-<arch>` (so
`1.0.0` does not keep `1.0.0-rc.1-cpu`) and the bare `<variant>` tags that
share them. A release's multi-arch tags, its per-architecture images and their
build attestations are kept.

A cleanup never overlaps a release's pushes: `release.yml` and manual cleanup
runs share one concurrency group, so they run one at a time. GitHub keeps only
one *waiting* run per group, and a newer one cancels it: a release waiting
behind another is cancelled by a manual cleanup started meanwhile (re-run it
from the Actions tab). Images of a release still publishing are also kept
because its git tag exists before its first image is pushed, and an untagged
version younger than an hour is kept, as it may be part of a push whose tag
has not landed yet. It deletes nothing if it finds no release image at all or
cannot read a manifest it has to keep.

To withdraw a release, delete its GitHub Release **and** its git tag (the tag
alone keeps its images), then run the cleanup by hand from the Actions tab
(**GHCR cleanup**, *Run workflow*, on the default branch; other branches are
refused, as the run uses the code it checks out). A manual run is a dry run by
default: it lists what it would delete; untick *dry-run* to delete.

The cleanup will not withdraw the only release: with no release version left
it deletes nothing. Delete those images by hand on the package's page:
**View and manage all versions**, then delete each version, or delete the whole
package under **Package settings**.

Deleting needs admin access to the package. `GITHUB_TOKEN` has it when the
package's settings (**Manage Actions access**) give this repository the Admin
role; otherwise store a token with `read:packages` and `delete:packages` as the
repository secret `GHCR_CLEANUP_TOKEN`.

## Cut a release

1. Set the version in `signalk-plugin/package.json` (`npm version X.Y.Z
   --no-git-tag-version` in `signalk-plugin/`), and add a `## [X.Y.Z]`
   section to `signalk-plugin/CHANGELOG.md`.
2. Merge to `main`.
3. Tag and push:

   ```bash
   git tag vX.Y.Z
   git push origin vX.Y.Z
   ```

`release.yml` then checks that the tag matches `package.json` and that the
changelog has the section, runs the full CI suite on the tagged commit,
builds and pushes every image, and creates a GitHub Release with:

- the changelog section as release notes;
- the `deploy/` compose files pinned to `X.Y.Z`;
- the plugin's npm tarball (`signalk-vision-ai-X.Y.Z.tgz`).

Versions below 1.0.0, and versions with a pre-release suffix such as
`-rc.1`, are marked pre-release, and they don't move the bare `<variant>`
tags.

Publishing the plugin to npm, which is what puts it in the Signal K App
Store, is a separate step: run `npm publish` in `signalk-plugin/`, or add
an npm token and a publish step to `release.yml`.

**The first time images are pushed**, GitHub creates the `vision-ai` package
as private. Make it public once (GitHub → your profile → Packages →
vision-ai → Package settings → Change visibility), or no boat can pull it
without logging in.
