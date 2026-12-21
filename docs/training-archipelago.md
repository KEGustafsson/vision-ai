# The archipelago model: COCO + ABOships-PLUS

`detector.model: archipelago` is a YOLO detector that keeps everything the
stock COCO model does for this system (people, for man-overboard; boats) and
learns the Finnish archipelago from ABOships-PLUS: power boats, sailboats, ships
and seamarks, seen from a boat at water level. It has five classes instead of 80.

The training defaults fine-tune YOLO11n, which costs the same GPU as `coco`.
The model committed in this repository (v12) is a YOLO11s instead, about three
times the GPU work per frame. Check that the board keeps up before relying on
it; see [The committed model](#the-committed-model-v12).

It is **the default model** of the DeepStream backend and the `cpu` mode, and
the published images ship it (the committed v12 files). The `jetson` backend
stays on `coco` until you build an archipelago engine on the board. See
[Use it](#use-it), and upgrade the Signal K plugin before the container. To
replace it with your own, train one with `training/train_archipelago.py`
(about half a day to a day on a 6 GB GPU; see [What you need](#what-you-need)).

| Class | Canonical label | What it means to the rest of the system |
|---|---|---|
| 0 | `person` | man-overboard rule, as with `coco` |
| 1 | `boat` | vessel: AIS fusion, dark-target alerts |
| 2 | `sailboat` | vessel |
| 3 | `ship` | vessel (ferries, passenger, cargo, naval) |
| 4 | `buoy` | ABOships' "stationary": seamarks and other floaters |

## The data

- **COCO 2017**: every image with a boat (2,609 train, 111 val) and 4,000 + 500
  images with people, half of them with a person under 1% of the frame, since
  a person in the water seen from a boat is small. Only these ~7,200 images are
  downloaded (~1 GB), not all of COCO.
- **ABOships-PLUS** ([Zenodo 10469672](https://zenodo.org/records/10469672),
  CC BY 4.0, 8.1 GB): 8,377 annotated 1280×720 frames from a waterbus camera in
  the Turku archipelago, in published train/val/test splits (5,866 / 1,267 /
  1,244), 33,227 boxes in four classes: powerboat, sailboat, ship, stationary.

Which images are used is fixed by the **data recipe** in
`training/archipelago_recipe/` (text, a few hundred KB, committed): the COCO
selection, the ABOships-PLUS split lists (published and by day), and both
archives' checksums. Every run builds the same dataset from it.

`fetch-coco --reselect` (or `--water-scenes`) makes a new COCO selection
instead. It writes what was fetched to `WORK/coco/selection.json`, and
`prepare` uses that file, not the recipe, whenever it exists. So after a
reselection, a later `prepare` with the same `--work` keeps the new selection
until `fetch-coco` runs again without `--reselect` (which writes the recipe's
selection back; `all` always runs it first) or the file is deleted. The new
selection is also written in the recipe's shape to
`WORK/coco/coco_selection.json`; copy that over the recipe's file to adopt it
for everyone.

## Why it is not a plain merge

A detector learns from what is *not* labelled too: an unlabelled object is a
negative example. Putting the two datasets together naively teaches the model
three wrong things:

1. **ABOships-PLUS labels no people.** Its frames show passengers on deck
   (and could show a person in the water), all unlabelled, so the model would
   learn "a person here is background": the man-overboard class.
2. **ABOships-PLUS removed every object under 16×16 px.** Distant boats stay
   in the frames unlabelled and teach "a small boat is background", exactly
   where early warning matters.
3. **COCO's boats have no type**, while ABOships splits vessels into power,
   sail and ship.

`harmonize` fixes this with two teacher models and three confidence bands:

- a confident teacher detection (≥ 0.60) **becomes a label**;
- an uncertain one (0.25–0.60) is **painted out**: inpainted from the
  surrounding water and sky, so it is neither a positive nor a negative example
  (this is how "ignore this region" is expressed to a YOLO trainer, which has no
  ignore label);
- anything weaker is left alone.

The **COCO teacher** (YOLO11x, run offline at 1280 px to see small objects)
finds the people ABOships omits, and the small boats, which are painted out
because their type is unknown. The **ABOships teacher** (a YOLO11s trained on
ABOships alone) gives COCO boats a type and finds buoys in COCO images. Human
labels are never removed, and painting is skipped wherever it would hide more
than 10% of a labelled object (an unsure person standing on a labelled boat is
left alone).

Three further rules:

- **Splits.** ABOships-PLUS frames are 15 s apart, cut from whole-day
  recordings, so frames of one day look alike. By default (`--abo-split day`)
  each recording day is in exactly one split
  (`archipelago_recipe/aboships_plus_day_splits.json`: 9 days train, 2 val,
  2 test, 70/15/15 of the frames), so no test frame has a near-copy in
  training. `abo-day-split` rewrites that file. `--abo-split published` keeps
  the dataset's own split instead, which is **not video-disjoint**:
  neighbouring frames of one day can be in both train and test, so its
  ABOships scores are optimistic. The committed models (v1 to v12) were trained
  and scored on the published split; pass `--abo-split published` to reproduce
  them. Scores on the two splits are not comparable. Other sources without a
  published split are grouped by video or scene.
- **Rare classes are repeated** (repeat-factor sampling): a class in fewer than
  30% of training images is seen more often, about twice for buoys.
- **Image sizes come from the files.** ABOships-PLUS's annotation files state
  box-sized image sizes (e.g. 10×26) for its 1280×720 frames; YOLO labels are
  normalised by the size, so `prepare` reads each image's real size.

All of this is plain Python in `training/archipelago_data.py`, tested in CI by
`vision-service/tests/test_archipelago_data.py`.

## What you need

- An NVIDIA GPU with 6 GB or more for the training steps. With less than
  8 GB, add `--batch -1` (the largest batch that fits) to `all`, `teacher` and
  `train`. Every model in this repository was trained that way on a 6 GB
  laptop RTX 2060: about 11 hours for the defaults (teacher ~2 h, `harmonize`
  ~3 h, training ~6 h) and about a day for the YOLO11s recipes. A faster
  desktop card takes less. The Jetson can do it, slowly; a CPU cannot in
  useful time. A free cloud GPU (Colab, Kaggle) works too.
- ~30 GB of disk: the 8.1 GB ABOships-PLUS zip, ~7.5 GB of its images
  extracted, 1–4 GB of COCO (more with more people pictures), ~6 GB per
  prepared dataset, plus runs.
- Python 3.10+ with `pip install ultralytics onnx onnxruntime onnxslim pyyaml`
  (or run inside `ultralytics/ultralytics:latest`).

## Train it

Download `ABOships-PLUS.zip` from Zenodo (check it: `md5sum` should print
`41eddef0a390a853ae8f18f519b6f959`), then from the repository root:

```bash
python3 training/train_archipelago.py all --abo ~/Downloads/ABOships-PLUS.zip --device 0
```

That runs every step below and ends with the comparison table. Everything
lands under `training/_archipelago/` (git-ignored), the exported model too
(`export/archipelago.onnx` and `export/archipelago.pt`): nothing is written into
`vision-service/` unless you pass `--out` and `--pt-out`, as in the `export`
step below. The steps one by one, for re-running a part or changing settings:

```bash
python3 training/train_archipelago.py fetch-coco
python3 training/train_archipelago.py prepare --abo ~/Downloads/ABOships-PLUS.zip
python3 training/train_archipelago.py teacher --device 0 --epochs 60
python3 training/train_archipelago.py harmonize --device 0 \
    --abo-teacher training/_archipelago/runs/teacher/weights/best.pt
python3 training/train_archipelago.py train --device 0
python3 training/train_archipelago.py export \
    --out vision-service/deepstream/archipelago.onnx --pt-out vision-service/models/archipelago.pt
python3 training/train_archipelago.py evaluate --device 0 \
    --model coco=yolo11n.pt \
    --model archipelago=training/_archipelago/runs/archipelago/weights/best.pt
```

`teacher --epochs 60` is what `all` uses (`--teacher-epochs`), and also
`teacher`'s own default. The `export` line writes into
`vision-service/` and so replaces the committed v12 files in your checkout
(git shows them as changed); stop a service running from that checkout first
(see [Use it](#use-it)), or leave `--out`/`--pt-out` off to keep the export in
`WORK/export/`.

`prepare` reads the zip directly and extracts only the images it uses, into a
cache folder of that zip's own under `WORK/aboships-plus/` (a different zip
never reuses its files). A dataset keeps pointing at the cache it was prepared
from: its manifest names those files, and `harmonize`, `teacher` and `evaluate`
read them, with or without `--copy`. So keep an old cache (from another zip, or
from an older version of this script, which used `WORK/aboships-plus/` itself)
until every dataset prepared from it has been prepared again or deleted.
`harmonize` and `train` can be re-run with other settings without preparing
again: `harmonize` starts from the labels `prepare` wrote, and `train` uses the
labels on disk (harmonised once `harmonize` has run). `prepare`, `teacher`,
`harmonize`, `train` and `evaluate` lock the dataset while they use it (an
operating-system lock on `.<folder>.lock` beside it, e.g. `.dataset.lock`;
`all` holds it from the COCO
selection to the evaluation report, so the model is trained and scored on one
dataset): a second run refuses to start while one holds it, and the lock goes
when a run ends, however it ends. `prepare` writes the new dataset into a
hidden folder beside the old one and swaps it in, so a stopped `prepare` leaves
the old dataset as it was (one stopped mid-swap is put back by the next
`prepare`). If `teacher` or `harmonize` stops while rewriting labels or images,
it leaves `.harmonize_incomplete` in the dataset, and `train` refuses the mixed
dataset until `harmonize` has been run again to the end.

`prepare` replaces only a dataset it wrote for that `--data` path (it carries
`.prepared_for` naming it). It refuses an input, `--work` or the SeaDronesSee
crop folder (`WORK/seadronessee_crops/`) inside `--data`, and a `--data` inside
`WORK/runs/`. A
dataset prepared by an older version of this script has no mark: delete it, or
add the mark as the error message shows. `teacher`, `train` and `export` also
lock their run folder (`WORK/runs/<name>`), so runs with other datasets but the
same `--work` cannot train into or export one checkpoint, and `export` locks
each file it writes, so two exports to the same place take turns. `export`
exports, converts and copies one private copy of the checkpoint and prints its
sha256; `evaluate` scores private copies too and records each model's sha256
in the report (`weights_sha256`), so a report can be matched to an exported
`.pt` by hash rather than by file name.
`teacher` undoes harmonisation (it trains on ABOships' own labels), so run
`harmonize` after it; `train` says so if the dataset is not harmonised.

To try the whole pipeline on a laptop first (any CPU, ~10 minutes, a useless
model): add `--limit 200 --epochs 2 --teacher-epochs 2 --imgsz 320
--coco-teacher yolo11n.pt --device cpu` to `all`. Without `--out`/`--pt-out`
the useless model stays in the work folder; add `--work DIR` to keep it apart
from a real run as well.

### The committed model (v12)

The defaults above give v1, which finds fewer people than the `coco` model. The
model in this repository (v12) changes three things:

- It uses 16,000 COCO pictures with people instead of 4,000.
- It fine-tunes more gently: SGD at learning rate 0.002, where Ultralytics'
  automatic choice is 0.01.
- It starts from YOLO11s instead of YOLO11n.

```bash
python3 training/train_archipelago.py all --abo ~/Downloads/ABOships-PLUS.zip --device 0 \
    --abo-split published --batch -1 \
    --reselect --person-images 16000 --optimizer SGD --lr0 0.002 --model yolo11s.pt
```

`--abo-split published` reproduces its scores; leave it out to train on the
day split. `--batch -1` lets Ultralytics pick the largest batch that fits (10
on a 6 GB RTX 2060, for the teacher and the model, as v12 was trained); the
default is 16. `--reselect` picks the COCO pictures with the seed
instead of taking the recipe's. With the default `--seed` and
`--val-person-images`, the val/test pictures come out the same as the
recipe's, so the test scores stay comparable. The new selection stays in use
for later runs (see the data recipe above). The optimizer and `--model`
settings apply to the model only; the ABOships teacher keeps the defaults.
Training is not bit-for-bit repeatable on a GPU, so a rerun gives a model
within about 0.01 of v12's scores, not the same file. The exact steps v12 ran,
its scores and the checks before installing it are in
[training/archipelago_models/v12/](../training/archipelago_models/v12/README.md).

v11 and v12 are the only trials that match or beat both `coco` and v1 in
every measured area. v12 replaced v11 as the committed model: it finds more
people and boats, small and distant ones included, with fewer false people.
v11 is a little better on buoys and on LaRS swimmers. v11 is the same recipe
with `--person-images 8000`, and stays available in
[training/archipelago_models/v11/](../training/archipelago_models/v11/README.md)
(its `archipelago.pt` and a 640 ONNX). The model before it, v10, has v11's
recipe on YOLO11n: it costs the same GPU as `coco` but finds fewer small,
distant boats than v1.

YOLO11s is about three times the GPU work of YOLO11n per frame. The committed
`vision-service/deepstream/archipelago.onnx` takes 768 px input. On a slower
board such as the Xavier NX, run it at 640: use v12's `archipelago_640.onnx`
and set `detector.imgsz: 640`. The steps to install, check and roll back are
in [v12's README](../training/archipelago_models/v12/README.md#on-the-boat-xavier-nx-at-640).

`train` also takes two more options:

- `--freeze N` keeps the first N layers fixed.
- `--distill WEIGHTS` distils features from a larger COCO model. It needs an
  Ultralytics release with distillation; that is checked before any step runs.

In the trials, both kept people but lost small, distant boats. Every trial and
its evaluation is listed in the v11 README.

## Optional extra sources: people in the water

COCO's people are mostly on land and near; neither base source shows a person
in the water. `fetch-coco --water-scenes` (or `all --water-scenes`) draws the
4,000 COCO training people images from pictures at the water instead: those two
or more of whose five captions say sea, beach, surf, swim, paddle, lake, river,
pier and the like (about 4,600 such pictures without a boat; still half with a
small person, as far as there are: about 1,960). The val/test images stay the
recipe's, so models still compare on the same COCO test pictures. Two optional
sources add people in the water to `prepare` (or `all`):

- **SeaDronesSee** (`--seadronessee DIR`; CC0, so the model stays publishable):
  drone video of swimmers, boats, jet skis and buoys over Lake Constance and the
  North Sea ([official site](https://seadronessee.cs.uni-tuebingen.de/); the
  [Hugging Face copy](https://huggingface.co/datasets/dronefreak/SeaDronesSee),
  7.4 GB, is the layout read: `hf download dronefreak/SeaDronesSee --repo-type
  dataset --local-dir DIR`). Only frames flown below 50 m with the camera less
  than 50° down are kept, the nearest a drone comes to a camera on a boat
  (`--sds-max-altitude`, `--sds-max-pitch`), and one video frame every 2 s
  (`--sds-frame-step 60`), since neighbours are near-copies: about 1,200 of
  10,477 frames. A swimmer is a few dozen pixels in a 4K frame, a few pixels if
  the frame were shrunk to the training size, so each frame is cut into up to
  three full-resolution 1280 px crops around its objects (`--sds-crop`,
  `--sds-max-crops`), written once to `WORK/seadronessee_crops/`. A label cut
  by a crop's edge to under 60% is painted out. Its train and val splits share
  videos, so the split is made afresh by video (70/10/20). In `harmonize` its
  swimmers are kept and people aboard are found as for ABOships; its many
  unlabelled boats on the horizon are completed as for ABOships too.
- **LaRS** (`--lars DIR`, its extracted v1.0.0 folder): water-level scenes
  from many waters with swimmers, paddle boards and buoys. Its val split and 20%
  of its train scenes are held out as test. **Non-commercial, no sharing: a
  model trained with it must not be published or put in an image.**
  `training/evaluate_lars.py` scores models on LaRS; its `--splits` default,
  `train,val`, is only for models that never saw LaRS: score a model trained
  with `--lars` with `--splits val`.

## Before using it on the boat

`evaluate` prints, for each model, per data source and target group:

| Column | Meaning |
|---|---|
| `ap50` | average precision at IoU 0.5 over all confidences |
| `recall`, `precision` | at the deployed confidence (`--conf`, 0.35) |
| `small_recall` | recall on objects under 32×32 px: distant targets |
| `type_acc` | for vessels found, how often boat/sailboat/ship was right; only on ABOships-PLUS, whose vessels have a type (null elsewhere) |

Each source is scored only on what it labels (ABOships: vessel, buoy; COCO:
person, vessel), and vessels are matched regardless of type, so `coco` and
`archipelago` compare fairly.

**Use it only if `coco/person` recall is at least the `coco` model's.** That
row is man-overboard detection; better vessel scores do not make up for
missing people. Then confirm on the water with the
[onboard verification](onboard-verification.md) runbook, as for any model.

## Use it

The published images ship the committed v12 model: the DeepStream images
contain `deepstream/archipelago.onnx` (input 768), the cpu and jetson images
`models/archipelago.pt`. `config/deepstream.yaml` and `config/cpu.yaml` select
it, so no copy is needed to run it. `config/jetson.yaml` stays on `coco`: that
backend runs a TensorRT engine built on the board, which no image can ship
(see **TensorRT** below). The rest of this section replaces the default with
your own export (or, on a Xavier NX, v12's 640 file), and switches back to
`coco`.

A local image build bakes in whatever is at
`vision-service/deepstream/archipelago.onnx` and
`vision-service/models/archipelago.pt` in the working tree. Never push an image
built over a privately trained, non-redistributable model (one trained on
LaRS, for example).

What the default costs: v12 is a YOLO11s, about three times the GPU of `coco`'s
YOLO11n. On COCO people it finds more (recall 0.766 against 0.653 at confidence
0.35), with a little lower precision (0.845 against 0.897). On an Orin Nano
Super (8 GB) with two cameras at 768 it runs at about 6 frames/s per camera,
and memory is tight: the first start can retry a few times on GPU memory
allocation before it settles. On a Xavier NX, 768 is heavy: use v12's
`archipelago_640.onnx` at `detector.imgsz: 640`, as in
[v12's README](../training/archipelago_models/v12/README.md#on-the-boat-xavier-nx-at-640).

**Upgrade the Signal K plugin first.** Archipelago reports vessels as `boat`,
`sailboat` and `ship`, not `vessel`. A plugin older than 0.2.0, with its
default object-type selection (person, vessel, buoy), drops all three before
collision and dark-target alerting, even though the boxes still show on the
container's video overlay. Install plugin 0.2.0 or newer, from the same
release as the container or a newer one, **before you update the container**:
the update switches a DeepStream or cpu install to `archipelago`. A healthy
container and a working overlay do not prove the switch worked, and neither does
`vision.<camera>.targetCount` (it counts every target, a buoy too). With a
boat in view, find that boat in the plugin's target list (the Vision-AI
webapp, or `GET /plugins/signalk-vision-ai/targets`) before relying on vessel
alerts. If the plugin cannot be upgraded yet, select `coco` before updating
the container (see [Switch back](#switch-back-to-coco) below).

**DeepStream** (Orin or Xavier), release images (`deploy/`
`docker-compose.deepstream.yml` or `docker-compose.deepstream-xavier.yml`).
To run your own ONNX in place of the image's, copy it into the `deepstream`
volume as `archipelago.onnx`. `archipelago` is already selected; if the `.env`
next to the compose file sets `VISION_DETECTOR_MODEL` to another model, set it
to `archipelago` or remove the line.

```bash
# create (without starting) the container if there is none yet, e.g. after `down -v`
docker compose -f docker-compose.deepstream.yml create vision-service
docker compose -f docker-compose.deepstream.yml stop vision-service  # see below
docker compose -f docker-compose.deepstream.yml cp \
  archipelago.onnx vision-service:/opt/vision-service/deepstream/archipelago.onnx
docker compose -f docker-compose.deepstream.yml up -d   # starts it again
```

An image update refreshes the volume from the image, but keeps an
`archipelago.onnx` you copied in. `.archipelago.onnx.shipped` beside it lists
the sha256 of every `archipelago.onnx` an image has installed there (each
image brings a record of its own, so a volume Docker fills starts with one), and a
refresh replaces the volume's copy only if it is missing, identical to the
image's, or listed there or in the image's record, which lists every model a
release has shipped (`vision-service/deepstream/archipelago.onnx.released`:
committing a new model means adding its hash there). Any other file there (your own training, the
640 export on a Xavier, or a model copied in before the images shipped one)
stays; its engine is removed and rebuilt from it on the next start. The
container logs `kept your archipelago.onnx` when it does this. The image's own
copy is at `/opt/vision-service/deepstream-image/archipelago.onnx` inside the
container.

To go back to the image's model after copying your own in, remove your
`archipelago.onnx`, its engine and the volume's `.image-id` while the service
is stopped, then start it: the start refreshes the volume from the image (and
rebuilds every engine, minutes). Use your installation's compose file: on a
Xavier, `docker-compose.deepstream-xavier.yml` (it has its own volume). On a
Xavier where you set `detector.imgsz` to 640 for the 640 export, first set it
back to 768 in the mounted `config/deepstream.yaml`, so the start below picks
it up:

```bash
C="docker compose -f docker-compose.deepstream.yml"   # or docker-compose.deepstream-xavier.yml
$C stop vision-service
$C run --rm --no-deps --entrypoint sh vision-service -c \
  'cd /opt/vision-service/deepstream && rm -f archipelago.onnx archipelago.onnx_b*.engine .image-id'
$C up -d
```

Source build (repository-root `docker-compose.deepstream.yml` or
`docker-compose.deepstream.xavier.yml`): those bind-mount
`vision-service/deepstream/`, which holds the committed v12 `archipelago.onnx`
in a clone, so the default runs as it is. To run your own, put it over that
file (export with `--out vision-service/deepstream/archipelago.onnx`). Stop the
service before the file is written there:

```bash
docker compose -f docker-compose.deepstream.yml stop vision-service  # see below
# export or copy your archipelago.onnx into vision-service/deepstream/ now
docker compose -f docker-compose.deepstream.yml up -d   # starts it again
```

`git checkout vision-service/deepstream/archipelago.onnx` (with the service
stopped, as for any replacement) brings back the committed file. Until then, an
image built from that checkout bakes in your model (see above).

Replacing an archipelago model that already ran (the default one included)
works the same way: stop the service, put the new ONNX over the old one, and
start it with `up -d` (on a release install, `docker compose ... cp` it in as
above).
**Stop it first; never change an ONNX while the service runs.** At start-up
the service records which ONNX each engine belongs to, and nvinfer then builds
the engine from whatever file is there. A file that changes in between (a copy
still running, or a restart policy bringing the service up meanwhile) would
get an engine recorded under the old file's hash; that old file, copied back
later, would then run the new model's engine. `stop` keeps the container
stopped until `up -d`, whatever its restart policy. On start, the service
compares each ONNX with the one its cached TensorRT engine was built from
(`.archipelago.onnx.sha256` beside it) and removes the engine if they differ,
so the new model is what runs; never keep an old engine by hand.

That comparison needs the record. Where there is none yet (the first start
with this version, or the record was deleted), the service can only compare
file times: it removes an engine older than its ONNX and keeps one that is
newer. A replacement ONNX copied with its original, older time would keep the
old engine, and its hash would be recorded as if the engine were built from
it. So when you replace an ONNX that has no `.<model>.onnx.sha256` beside it,
also remove its engine while the service is stopped, before `up -d` (the
commands below work on a stopped service too).

If the check fails for a model, the service logs why and still starts any
other model, but refuses to start that one until the cause is fixed:

- **`cannot hash <model>.onnx`**: the ONNX is unreadable. Make it readable
  for the container, or copy in a good ONNX again. Removing the engine does
  not help: the engine is checked against the ONNX.
- **`cannot refresh <model>.onnx from the image`**: after an image update,
  the image's model could not be copied into the volume (it is full, or not
  writable for the container; it is copied only while as much again stays
  free, and `not installing` above it gives the numbers). The volume's older
  copy does not run in its
  place. Make room in the volume (for example, remove an ONNX and engines you
  no longer use) or fix its permissions, then restart: every start tries the
  copy again.
- **`cannot remove <engine>`**: an outdated engine could not be deleted.
- **`cannot record <record>, which still names another <model>.onnx`**: an
  older record could not be replaced. An engine built now would stay tied to
  that older ONNX, so that file, copied back later, would run this one's
  engine. (With no record at all, a record that cannot be written only gives
  a warning, `the engine check for <model>.onnx stays on file times`: there is
  nothing to misuse, and an install whose folder the container cannot write
  keeps running. Replacing an ONNX there needs the engine removed by hand, as
  above.)

For the last two, remove the model's engine and make the folder writable for
the container (UID 10001). Where the files are depends on the install:

- **Source build** (bind-mounted `vision-service/deepstream/`): run
  `vision-service/scripts/fix_host_permissions.sh` as the folder's owner. It
  gives UID 10001 read and write access to the folder and its files (an
  unreadable ONNX included) through ACLs, but it skips, with only a warning,
  anything its user does not own, so it cannot repair a folder or file
  owned by root or another user. Check with `ls -la vision-service/deepstream/`
  and fix those with root, e.g.
  `sudo chown -R "$USER" vision-service/deepstream` before running the script
  again. Then remove `vision-service/deepstream/<model>.onnx_b*.engine` (with
  `sudo` if it belongs to another user) and restart the service
  (`docker compose -f <compose-file> restart vision-service`, or `up -d` if
  you stopped it).
- **Release images** (a named volume): the host has no such folder and
  `fix_host_permissions.sh` does not reach the volume. Use a one-off root
  container on the same volume, then restart. Use the compose file of your
  install for both commands: `docker-compose.deepstream.yml` (Orin, volume
  `vision-ai-deepstream`) or `docker-compose.deepstream-xavier.yml` (Xavier,
  volume `vision-ai-deepstream-xavier`). Here for `archipelago` on Orin:

  ```bash
  docker compose -f docker-compose.deepstream.yml run --rm --no-deps --user root \
    --entrypoint sh vision-service -c \
    'cd /opt/vision-service/deepstream &&
     rm -f archipelago.onnx_b*.engine .archipelago.onnx.sha256.tmp &&
     chown -R 10001 . && chmod -R u+rwX .'
  docker compose -f docker-compose.deepstream.yml restart vision-service
  ```

  If you stopped the service (to replace the ONNX), start it with `up -d`
  instead of `restart`. `chown` and `chmod` together make every file there
  readable and writable for the container, an ONNX with no permissions at all
  included. To replace the ONNX itself, copy it in with `docker compose ... cp`
  as above.

The first start builds the TensorRT engine (minutes). Export at the
`detector.imgsz` the container uses (768 in `config/deepstream.yaml`; for 640,
as on a Xavier NX, `export --imgsz 640` and set `detector.imgsz: 640` too).
`config/deepstream.yaml` selects `archipelago`; an unset
`VISION_DETECTOR_MODEL` leaves the YAML's choice. A config folder copied out of
an older image for calibration still says `detector.model: coco`: set
`detector.model: archipelago` there, or set it in `.env`.

**TensorRT** (`jetson`): this backend stays on `coco` by default. To run
archipelago, build its engine with `export_engine.py --for-config`, then
select it and its engine in `.env`. `--for-config` builds the engine the
config selects (its path, `detector.imgsz`, and a batch 1-2 engine when
`batch_cameras` is on) from the selected model's weights, and prints what it
builds. The image ships v12's `archipelago.pt`, so the release
`deploy/docker-compose.jetson.yml`'s `models` volume starts with it, and the
source build bind-mounts `vision-service/models/`, which holds it in a clone.

Docker fills that volume from the image only when the volume is created. A
volume an earlier build of the same release created (the withdrawn first
0.2.0 images did not carry `archipelago.pt`) keeps what it had, and
`--for-config` refuses a copy that is not the image's. To put the image's own
in, take it out under another name (so a weights file of yours in this folder
is left alone; use your release's version):
`docker pull ghcr.io/kegustafsson/vision-ai:0.2.0-jetson && docker run --rm --entrypoint cat ghcr.io/kegustafsson/vision-ai:0.2.0-jetson /opt/vision-service/models/archipelago.pt > archipelago-image.pt.part && mv archipelago-image.pt.part archipelago-image.pt`
(the `pull` makes sure it is the release's image, not an older copy of that
tag on the machine; the file only appears once the copy succeeded), and copy
it in with the second step below. For weights of your own, copy their file in
the same way in place of `archipelago-image.pt` (again after each update: the
volume is per release), and add `--weights models/archipelago.pt` to the
export, which refuses weights that are not the image's otherwise. Leave out the
copy step when the volume already holds the file you want; the source build
needs none.

Each step runs only if the one before it succeeded. A different
`archipelago.pt` the volume held is kept beside it as
`models/archipelago.pt.before-<UTC time>` (the copy stops if it cannot be
kept), in this release's volume; copy it out with
`$C run --rm --no-deps -T vision-service cat models/<that name> > <that name>`
to keep it past this release. The export runs with the
selection passed to it, and `.env` changes only once the engine is built, so a
refusal or a failed build leaves the running service and `.env` as they were:

```bash
C="docker compose -f docker-compose.jetson.yml"
$C pull &&                     # the release's image, not a cached one
$C run --rm --no-deps -T -e W=archipelago.pt vision-service sh -c 'set -e
    cat > "models/$W.part"
    if [ -e "models/$W" ] && ! cmp -s "models/$W.part" "models/$W"; then
      b="models/$W.before-$(date -u +%Y%m%dT%H%M%SZ)"
      [ ! -e "$b" ]
      cp -p "models/$W" "$b"
      echo "kept the earlier $W as $b"
    fi
    mv -f "models/$W.part" "models/$W"' \
    < archipelago-image.pt &&
$C run --rm -e VISION_DETECTOR_MODEL=archipelago -e VISION_MODEL_ENGINE=archipelago.engine \
    vision-service python3 scripts/export_engine.py --for-config &&
cp -p .env .env.part &&          # a copy that keeps .env's permissions
{ grep -v -e '^VISION_DETECTOR_MODEL=' -e '^VISION_MODEL_ENGINE=' .env
  echo 'VISION_DETECTOR_MODEL=archipelago'
  echo 'VISION_MODEL_ENGINE=archipelago.engine'; } > .env.part &&
mv .env.part .env &&
unset VISION_DETECTOR_MODEL VISION_MODEL_ENGINE &&   # .env decides from here on
$C up -d
```

The model and its engine go into `.env` together: the new `.env` is written
beside it and moved over it in one step, so an interruption leaves either the
old pair or the new one, never archipelago with COCO's engine. The `unset`
drops a model or engine exported in your shell, which Compose would
otherwise prefer to `.env`, for this start and the commands after it (remove
such an export from your shell profile too).

(The jetson config's `detector.imgsz` is 640; a model trained at 768 runs fine
at 640.) To replace the model later, copy the new `.pt` in as above, build
with `.env` as it now is, which already selects the model and its engine, and
restart: `up -d` does not restart a container whose settings did not change.
The build replaces the engine only once it is complete, so the running
service keeps working if it fails:
`$C run --rm vision-service python3 scripts/export_engine.py --for-config --weights models/archipelago.pt && $C restart vision-service`.

**CPU** (release `deploy/docker-compose.cpu.yml`): the image ships
`models/archipelago.pt` and `config/cpu.yaml` selects it, so the default needs
nothing. To run your own weights, put `archipelago.pt` next to the compose
file. In the compose file, uncomment two lines: `volumes:` and the
`./archipelago.pt` entry under it. Leave the `./config` entry commented unless
you have copied the config folder out first, as the file's header describes.
In `.env`, set `VISION_DETECTOR_MODEL=archipelago` and
`VISION_MODEL_PT=archipelago.pt`: a `coco` / `yolo11n.pt` pair left there from
switching back to coco would otherwise keep loading `yolo11n.pt` and ignore
your weights. Removing both lines instead works only when the config in use
selects archipelago with `archipelago.pt` (the image's does; a `config/cpu.yaml`
you mounted from an older release selects `coco` and `yolo11n.pt`). Run `up -d`. After replacing `archipelago.pt` later (the mount lines stay as
they are), run `up -d --force-recreate vision-service`: the mount is of that
one file, so the container must be recreated to see a file that was replaced
rather than edited in place.

### Switch back to coco

To run the stock COCO model instead, change the selector and its weights
together, wherever you set them. In a mounted config file, and for the
TensorRT engine, the selector alone is not enough, since COCO decoding needs
COCO weights: on a mismatched pair the torch/TensorRT service starts with no
detector (`/health` lists `detector unavailable (init failed)` for every
camera). In `.env` on cpu, `VISION_DETECTOR_MODEL=coco` alone also switches
the weights, but only while the config in use holds a shipped pair (the
image's `archipelago` / `archipelago.pt`) and `.env` sets no
`VISION_MODEL_PT`; with weights of your own, set both as below. Setting both
is always safe:

- **`.env`**: set `VISION_DETECTOR_MODEL=coco`. On cpu also set
  `VISION_MODEL_PT=yolo11n.pt`; on jetson remove the `VISION_MODEL_ENGINE`
  line you added.
- **A mounted config file**: set `detector.model: coco` and the matching
  settings: `detector.imgsz: 768` in `config/deepstream.yaml` if you changed
  it, `detector.model_pt: yolo11n.pt` in `config/cpu.yaml`,
  `detector.model_engine: yolo11n.engine` in `config/jetson.yaml`. Removing the
  mount instead goes back to the image's config: `archipelago` on DeepStream and
  cpu, `coco` on jetson.

Then apply it. After changing `.env` or the compose file's mounts, run
`docker compose -f <compose-file> up -d`, which recreates the container with
them. After changing only the contents of a mounted config file,
`docker compose -f <compose-file> restart vision-service` is enough (`restart`
keeps the container's environment and mounts as they were).

To go back to an image older than this support, go back to that release's
compose file with it. Its configuration does not know `archipelago`, and it
reads an empty `VISION_DETECTOR_MODEL` (which the newer compose files pass when
the line is gone) as a setting; either way the service refuses to start rather
than falling back to COCO.

## Licences

- **ABOships-PLUS**: CC BY 4.0. Credit it where you show the model:
  "ABOships-PLUS, Winsten, Iancu, Soloviev, Lilius, Åbo Akademi University,
  doi:10.5281/zenodo.10469672".
- **COCO**: annotations CC BY 4.0; the images are Flickr photos under their own
  terms.
- **SeaDronesSee**: CC0 1.0. Credit is not required but is good practice:
  "SeaDronesSee, Varga, Kiefer, Messmer, Zell, University of Tübingen, WACV 2022".
- **LaRS**: CC BY-NC 4.0 plus its terms of use (research, non-commercial, no
  sharing of images, annotations or metadata). A model trained with it stays
  private; it cannot be combined with publishing under the AGPL.
- **Ultralytics** (the training code and YOLO11 weights) is AGPL-3.0, so the
  model you train is too. The published images carry only the committed v12,
  published under the AGPL; keep a model of your own on your boat, or publish
  it under the AGPL.
