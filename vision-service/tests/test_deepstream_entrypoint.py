"""The DeepStream images' entrypoint (scripts/deepstream_entrypoint.sh), run for
real against a scratch tree.

The release compose files keep deepstream/ in a named volume, which Docker
fills from the image only while it is empty. After an image update the volume
would still hold the previous image's ONNX, pgie configs and labels, and
nvinfer would quietly rebuild an engine from the old ONNX instead of failing.
With VISION_DS_SYNC_FROM_IMAGE=1 the entrypoint refreshes the volume from the
image whenever the image's build identity changes.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "deepstream_entrypoint.sh"

pytestmark = pytest.mark.skipif(shutil.which("sh") is None, reason="needs a POSIX sh")


def _tree(tmp_path: Path, image_id: str = "image-2") -> dict:
    image = tmp_path / "deepstream-image"
    image.mkdir()
    (image / "pgie_yolo11n.txt").write_text("new pgie\n")
    (image / "labels_coco.txt").write_text("new labels\n")
    (image / "yolo11n_ds.onnx").write_text("new onnx\n")
    (image / ".image-id").write_text(image_id + "\n")
    seed = tmp_path / "deepstream-default"
    seed.mkdir()
    (seed / "yolo11n_ds.onnx").write_text("seed onnx\n")
    vol = tmp_path / "deepstream"
    vol.mkdir()
    return {"image": image, "seed": seed / "yolo11n_ds.onnx", "vol": vol}


def _run(t: dict, sync: bool) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env.update(
        VISION_DS_DIR=str(t["vol"]),
        VISION_DS_IMAGE_DIR=str(t["image"]),
        VISION_DS_SEED=str(t["seed"]),
    )
    if sync:
        env["VISION_DS_SYNC_FROM_IMAGE"] = "1"
    else:
        env.pop("VISION_DS_SYNC_FROM_IMAGE", None)
    return subprocess.run(
        ["sh", str(SCRIPT), "sh", "-c", "echo started"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def _old_volume(vol: Path, image_id: str = "image-1") -> None:
    (vol / "pgie_yolo11n.txt").write_text("old pgie\n")
    (vol / "labels_coco.txt").write_text("old labels\n")
    (vol / "yolo11n_ds.onnx").write_text("old onnx\n")
    (vol / "yolo11n_ds.onnx_b2_gpu0_fp16.engine").write_text("old engine\n")
    (vol / "forward-watch.onnx").write_text("user's own model\n")
    (vol / ".image-id").write_text(image_id + "\n")


def test_refreshes_a_volume_left_by_another_image(tmp_path):
    t = _tree(tmp_path)
    _old_volume(t["vol"])
    r = _run(t, sync=True)
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip().endswith("started")
    vol = t["vol"]
    assert (vol / "pgie_yolo11n.txt").read_text() == "new pgie\n"
    assert (vol / "labels_coco.txt").read_text() == "new labels\n"
    assert (vol / "yolo11n_ds.onnx").read_text() == "new onnx\n"
    assert not list(vol.glob("*.engine")), "an engine built from the old ONNX must not survive"
    assert (vol / "forward-watch.onnx").read_text() == "user's own model\n"
    assert (vol / ".image-id").read_text().strip() == "image-2"


def test_refreshes_a_volume_with_no_identity(tmp_path):
    # A volume filled before images carried an identity counts as another image's.
    t = _tree(tmp_path)
    _old_volume(t["vol"])
    (t["vol"] / ".image-id").unlink()
    assert _run(t, sync=True).returncode == 0
    assert (t["vol"] / "pgie_yolo11n.txt").read_text() == "new pgie\n"
    assert not list(t["vol"].glob("*.engine"))


def test_keeps_the_engine_when_the_image_is_unchanged(tmp_path):
    t = _tree(tmp_path, image_id="image-1")
    _old_volume(t["vol"], image_id="image-1")
    r = _run(t, sync=True)
    assert r.returncode == 0, r.stderr
    assert "refreshed" not in r.stdout
    assert (t["vol"] / "yolo11n_ds.onnx_b2_gpu0_fp16.engine").exists()
    assert (t["vol"] / "pgie_yolo11n.txt").read_text() == "old pgie\n"


def test_never_touches_a_source_checkout_without_the_opt_in(tmp_path):
    # Source builds bind-mount the git checkout's deepstream/: its files are
    # the checkout's, so nothing is refreshed or removed.
    t = _tree(tmp_path)
    _old_volume(t["vol"])
    assert _run(t, sync=False).returncode == 0
    assert (t["vol"] / "pgie_yolo11n.txt").read_text() == "old pgie\n"
    assert (t["vol"] / "yolo11n_ds.onnx_b2_gpu0_fp16.engine").exists()


def test_still_seeds_a_missing_onnx(tmp_path):
    t = _tree(tmp_path)
    r = _run(t, sync=False)
    assert r.returncode == 0, r.stderr
    assert (t["vol"] / "yolo11n_ds.onnx").read_text() == "seed onnx\n"


def test_an_interrupted_refresh_is_retried(tmp_path):
    # The identity is committed only after every file is copied: if the copy
    # fails, the volume must not claim to be up to date, or the next start
    # would skip the refresh and run half-copied files.
    t = _tree(tmp_path)
    _old_volume(t["vol"])
    # A directory in the image whose name is a plain file in the volume: cp
    # cannot overwrite a non-directory with a directory, even as root.
    (t["image"] / "trackers").mkdir()
    (t["image"] / "trackers" / "nvdcf.yml").write_text("cfg\n")
    (t["vol"] / "trackers").write_text("in the way\n")
    r = _run(t, sync=True)
    assert r.returncode != 0, "the copy was expected to fail"
    assert not (t["vol"] / ".image-id").exists()
    (t["vol"] / "trackers").unlink()
    r = _run(t, sync=True)
    assert r.returncode == 0, r.stderr
    assert (t["vol"] / ".image-id").read_text().strip() == "image-2"
    assert (t["vol"] / "pgie_yolo11n.txt").read_text() == "new pgie\n"


def test_writes_the_identity_last(tmp_path):
    # Only the payload is copied in the loop; the identity file is written by a
    # rename after it, never by the bulk copy.
    script = SCRIPT.read_text()
    loop = script.index('for f in "$image_dir"/*')
    commit = script.index('mv -f "$ds_dir/.image-id.tmp" "$ds_dir/.image-id"')
    assert loop < commit
    assert '[ "$name" = ".image-id" ] && continue' in script


# ── the shipped archipelago model vs one the operator copied in ───────────────
SHIPPED = ".archipelago.onnx.shipped"


def _ship(t: dict, onnx: str) -> None:
    (t["image"] / "archipelago.onnx").write_text(onnx)


def test_a_fresh_volume_gets_the_shipped_model_and_its_record(tmp_path):
    t = _tree(tmp_path)
    _ship(t, "v12\n")
    r = _run(t, sync=True)
    assert r.returncode == 0, r.stderr
    assert (t["vol"] / "archipelago.onnx").read_text() == "v12\n"
    assert (t["vol"] / SHIPPED).exists()


def test_an_image_update_replaces_the_model_an_image_shipped(tmp_path):
    t = _tree(tmp_path, image_id="image-1")
    _ship(t, "v12\n")
    assert _run(t, sync=True).returncode == 0
    (t["image"] / ".image-id").write_text("image-2\n")
    _ship(t, "v13\n")
    r = _run(t, sync=True)
    assert r.returncode == 0, r.stderr
    assert (t["vol"] / "archipelago.onnx").read_text() == "v13\n"
    assert "kept your" not in r.stdout


def test_a_model_the_operator_copied_over_the_shipped_one_is_kept(tmp_path):
    t = _tree(tmp_path, image_id="image-1")
    _ship(t, "v12\n")
    assert _run(t, sync=True).returncode == 0
    (t["vol"] / "archipelago.onnx").write_text("their 640 export\n")
    (t["vol"] / "archipelago.onnx_b2_gpu0_fp16.engine").write_text("engine\n")
    (t["image"] / ".image-id").write_text("image-2\n")
    _ship(t, "v13\n")
    r = _run(t, sync=True)
    assert r.returncode == 0, r.stderr
    assert (t["vol"] / "archipelago.onnx").read_text() == "their 640 export\n"
    assert "kept your archipelago.onnx" in r.stdout
    # Its engine goes with every other one and is rebuilt from their file.
    assert not list(t["vol"].glob("*.engine"))
    # The rest of the volume is still refreshed.
    assert (t["vol"] / "pgie_yolo11n.txt").read_text() == "new pgie\n"


def test_a_model_copied_in_before_images_shipped_one_is_kept(tmp_path):
    # Before images carried the model, any archipelago.onnx in a volume was
    # copied in by hand: with no record it is the operator's.
    t = _tree(tmp_path)
    _old_volume(t["vol"])
    (t["vol"] / "archipelago.onnx").write_text("their v11\n")
    _ship(t, "v12\n")
    r = _run(t, sync=True)
    assert r.returncode == 0, r.stderr
    assert (t["vol"] / "archipelago.onnx").read_text() == "their v11\n"
    assert not (t["vol"] / SHIPPED).exists()


def test_a_copy_docker_filled_from_the_image_counts_as_shipped(tmp_path):
    # Docker fills a new named volume from the image's deepstream/ before the
    # first start, so the model is there with no record yet; being identical to
    # the image's, it is recorded as shipped and later updates replace it.
    t = _tree(tmp_path, image_id="image-1")
    _ship(t, "v12\n")
    (t["vol"] / "archipelago.onnx").write_text("v12\n")
    assert _run(t, sync=True).returncode == 0
    assert (t["vol"] / SHIPPED).exists()
    (t["image"] / ".image-id").write_text("image-2\n")
    _ship(t, "v13\n")
    assert _run(t, sync=True).returncode == 0
    assert (t["vol"] / "archipelago.onnx").read_text() == "v13\n"


def _docker_fill(t: dict, onnx: str) -> None:
    """A new named volume as Docker fills it from an image's deepstream/: the
    shipped model and the record the Dockerfile writes beside it."""
    (t["vol"] / "archipelago.onnx").write_text(onnx)
    digest = hashlib.sha256(onnx.encode()).hexdigest()
    (t["vol"] / SHIPPED).write_text(digest + "\n")


@pytest.mark.parametrize("first_refresh", ["none", "interrupted"])
def test_a_docker_filled_model_stays_the_images_whichever_image_starts_first(
    tmp_path, first_refresh
):
    # Docker filled the volume from image 1, but image 1's own first refresh
    # never ran, or stopped before it finished. Image 2 must still replace
    # image 1's model rather than keep it as the operator's.
    t = _tree(tmp_path, image_id="image-1")
    _ship(t, "v12\n")
    _docker_fill(t, "v12\n")
    if first_refresh == "interrupted":
        mv = shutil.which("mv")
        r = _sync_with(
            t,
            tmp_path,
            mv=(
                "for a; do last=$a; done\n"
                'case "$last" in */.image-id) exit 1;; esac\n'
                f'exec {mv} "$@"'
            ),
        )
        assert r.returncode != 0, "the shimmed mv was expected to stop the refresh"
    (t["image"] / ".image-id").write_text("image-2\n")
    _ship(t, "v13\n")
    r = _run(t, sync=True)
    assert r.returncode == 0, r.stderr
    assert (t["vol"] / "archipelago.onnx").read_text() == "v13\n"
    assert "kept your" not in r.stdout


def test_the_images_own_record_never_replaces_the_volumes_history(tmp_path):
    # Every image carries a record of just its own model; copying it over the
    # volume's would forget the models earlier images installed.
    t = _tree(tmp_path, image_id="image-1")
    _ship(t, "v12\n")
    assert _run(t, sync=True).returncode == 0
    (t["image"] / ".image-id").write_text("image-2\n")
    _ship(t, "v13\n")
    (t["image"] / SHIPPED).write_text(hashlib.sha256(b"v13\n").hexdigest() + "\n")
    assert _run(t, sync=True).returncode == 0
    listed = (t["vol"] / SHIPPED).read_text().split()
    assert hashlib.sha256(b"v12\n").hexdigest() in listed
    assert hashlib.sha256(b"v13\n").hexdigest() in listed


@pytest.mark.parametrize("dockerfile", ["Dockerfile.deepstream", "Dockerfile.deepstream.xavier"])
def test_the_image_ships_a_record_of_its_model(dockerfile):
    # The record has to be in deepstream/ before Docker can fill a volume
    # from it, i.e. written before deepstream-image/ is copied from it.
    text = (SCRIPT.parent.parent / dockerfile).read_text()
    record = text.index('> "deepstream/.$(basename "$f").shipped"')
    assert "sha256sum" in text[text.rindex("RUN ", 0, record) : record]
    assert record < text.index("cp -R deepstream deepstream-image")


def test_the_release_history_lists_the_committed_model():
    # A model committed without its hash in the history would, once a later
    # release replaces it, be kept on volumes that failed to record it.
    root = SCRIPT.parent.parent / "deepstream"
    listed = [
        ln
        for ln in (root / "archipelago.onnx.released").read_text().splitlines()
        if ln and not ln.startswith("#")
    ]
    digest = hashlib.sha256((root / "archipelago.onnx").read_bytes()).hexdigest()
    assert digest in listed, f"add {digest} to deepstream/archipelago.onnx.released"
    assert all(len(h) == 64 and set(h) <= set("0123456789abcdef") for h in listed)


@pytest.mark.parametrize("dockerfile", ["Dockerfile.deepstream", "Dockerfile.deepstream.xavier"])
def test_the_images_record_carries_the_release_history(dockerfile):
    text = (SCRIPT.parent.parent / dockerfile).read_text()
    run = text[
        text.rindex("RUN ", 0, text.index('.shipped"')) : text.index("deepstream-image/.image-id")
    ]
    assert '"$f.released"' in run  # merged into the record
    assert "rm -f deepstream/*.released" in run  # but not itself in the image
    assert run.index("rm -f deepstream/*.released") < run.index("cp -R deepstream deepstream-image")


def test_the_mock_image_carries_no_model_weights():
    # Dockerfile.cpu builds both the mock image (WITH_DETECTION=0) and the cpu
    # one: models/ comes in through a bind mount copied only with detection,
    # never a COPY layer the mock image would inherit.
    text = (SCRIPT.parent.parent / "Dockerfile.cpu").read_text()
    assert "COPY models" not in text
    run = text[text.index("RUN --mount=type=bind,source=models") :]
    run = run[: run.index("\n\n")]
    assert 'if [ "$WITH_DETECTION" = "1" ]; then cp -R /tmp/models/. models/; fi' in run


def test_a_model_whose_listing_failed_is_still_recognised_by_the_next_image(tmp_path):
    # A volume's copy identical to image 1's, which could not be listed in the
    # volume. Image 2's record lists every released model, so image 2 still
    # replaces it rather than keeping it as the operator's.
    t = _tree(tmp_path, image_id="image-1")
    _ship(t, "v12\n")
    (t["vol"] / "archipelago.onnx").write_text("v12\n")  # no record beside it
    mv = shutil.which("mv")
    r = _sync_with(
        t,
        tmp_path,
        mv=(
            "for a; do last=$a; done\n"
            f'case "$last" in */{SHIPPED}) exit 1;; esac\n'
            f'exec {mv} "$@"'
        ),
    )
    assert r.returncode == 0, r.stderr
    assert "cannot list archipelago.onnx" in r.stderr
    assert "started stale=[]" in r.stdout  # it is the image's model: it runs
    assert not (t["vol"] / SHIPPED).exists()
    (t["image"] / ".image-id").write_text("image-2\n")
    _ship(t, "v13\n")
    history = [hashlib.sha256(m).hexdigest() for m in (b"v12\n", b"v13\n")]
    (t["image"] / SHIPPED).write_text("\n".join(sorted(history)) + "\n")
    r = _run(t, sync=True)
    assert r.returncode == 0, r.stderr
    assert (t["vol"] / "archipelago.onnx").read_text() == "v13\n"
    assert "kept your" not in r.stdout


def test_a_model_no_release_shipped_is_kept_whatever_the_images_record(tmp_path):
    t = _tree(tmp_path, image_id="image-1")
    _ship(t, "v12\n")
    (t["vol"] / "archipelago.onnx").write_text("their 640 export\n")
    (t["image"] / SHIPPED).write_text(hashlib.sha256(b"v12\n").hexdigest() + "\n")
    r = _run(t, sync=True)
    assert r.returncode == 0, r.stderr
    assert (t["vol"] / "archipelago.onnx").read_text() == "their 640 export\n"
    assert "kept your archipelago.onnx" in r.stdout


def _sync_with(t: dict, tmp_path: Path, **tools: str) -> subprocess.CompletedProcess:
    """A refresh (VISION_DS_SYNC_FROM_IMAGE=1) with stand-in commands on PATH."""
    shims = tmp_path / "sync-shims"
    shims.mkdir(exist_ok=True)
    for name, body in tools.items():
        (shims / name).write_text("#!/bin/sh\n" + body + "\n")
        (shims / name).chmod(0o755)
    env = dict(os.environ)
    env.update(
        VISION_DS_DIR=str(t["vol"]),
        VISION_DS_IMAGE_DIR=str(t["image"]),
        VISION_DS_SEED=str(t["seed"]),
        VISION_DS_SYNC_FROM_IMAGE="1",
        PATH=f"{shims}{os.pathsep}{env.get('PATH', '')}",
    )
    return subprocess.run(
        ["sh", str(SCRIPT), "sh", "-c", 'echo "started stale=[$VISION_DS_STALE_ENGINES]"'],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.parametrize("stop_at", ["archipelago.onnx", ".archipelago.onnx.shipped"])
def test_a_refresh_interrupted_at_the_model_still_leaves_it_the_images(tmp_path, stop_at):
    # Wherever a refresh stops (putting the model in place, or listing it), it
    # must not leave a model the next refresh, with any image, would mistake
    # for the operator's.
    t = _tree(tmp_path, image_id="image-1")
    _ship(t, "v12\n")
    assert _run(t, sync=True).returncode == 0
    (t["image"] / ".image-id").write_text("image-2\n")
    _ship(t, "v13\n")
    mv = shutil.which("mv")
    r = _sync_with(
        t,
        tmp_path,
        mv=(
            "for a; do last=$a; done\n"
            f'case "$last" in */{stop_at}) exit 1;; esac\n'
            f'exec {mv} "$@"'
        ),
    )
    # The start goes on, with the model named so that it cannot run; the
    # volume's copy is the previous image's, still listed as one.
    assert r.returncode == 0, r.stderr
    assert "stale=[archipelago.onnx]" in r.stdout
    assert (t["vol"] / "archipelago.onnx").read_text() == "v12\n"
    # Started next with yet another image: the model is still the image's.
    (t["image"] / ".image-id").write_text("image-3\n")
    _ship(t, "v14\n")
    r = _run(t, sync=True)
    assert r.returncode == 0, r.stderr
    assert (t["vol"] / "archipelago.onnx").read_text() == "v14\n"
    assert "kept your" not in r.stdout


@pytest.mark.parametrize("before", ["an older model", "none"])
def test_a_model_that_cannot_be_installed_stops_only_that_model(tmp_path, before):
    # A volume with no room for the image's model must still start COCO; the
    # archipelago model is named in the stale list until a start installs it.
    t = _tree(tmp_path, image_id="image-1")
    if before == "an older model":
        _ship(t, "v12\n")
        assert _run(t, sync=True).returncode == 0
    (t["image"] / ".image-id").write_text("image-2\n")
    _ship(t, "v13\n")
    cp = shutil.which("cp")
    r = _sync_with(
        t,
        tmp_path,
        cp=(
            "for a; do last=$a; done\n"
            'case "$last" in */archipelago.onnx.tmp) echo "cp: No space left" >&2; exit 1;; esac\n'
            f'exec {cp} "$@"'
        ),
    )
    assert r.returncode == 0, r.stderr
    assert "started stale=[archipelago.onnx]" in r.stdout
    assert "cannot refresh archipelago.onnx" in r.stderr
    assert not (t["vol"] / "archipelago.onnx.tmp").exists()
    if before == "none":
        assert not (t["vol"] / "archipelago.onnx").exists()
    else:
        assert (t["vol"] / "archipelago.onnx").read_text() == "v12\n"
    # The rest of the refresh went through, so COCO starts from the new files.
    assert (t["vol"] / "pgie_yolo11n.txt").read_text() == "new pgie\n"
    assert (t["vol"] / ".image-id").read_text() == "image-2\n"
    # The next start, with the same image, tries again.
    (tmp_path / "again").mkdir()
    r = _sync_with(t, tmp_path / "again")  # no stand-ins this time
    assert r.returncode == 0, r.stderr
    assert "started stale=[]" in r.stdout
    assert (t["vol"] / "archipelago.onnx").read_text() == "v13\n"


def _hash_fails_on_call(t: dict, tmp_path: Path, n: int) -> str:
    """A sha256sum that fails the ``n``-th hash of the volume's model only."""
    sha = shutil.which("sha256sum")
    count = tmp_path / "hash-count"
    return (
        f'case "$1" in {t["vol"]}/archipelago.onnx)\n'
        f"  c=$(( $(cat {count} 2>/dev/null || echo 0) + 1 )); echo $c > {count}\n"
        f'  [ $c -eq {n} ] && {{ echo "read error" >&2; exit 1; }};;\n'
        "esac\n"
        f'exec {sha} "$@"'
    )


def test_a_model_that_cannot_be_hashed_once_is_refused_not_trusted(tmp_path):
    # The volume's copy is hashed by the engine check, then by the refresh, then
    # (once installed) by the engine check again. If the refresh cannot hash it,
    # it may be an older image's model, so it must be refused this start, and
    # neither replaced nor kept as the operator's.
    t = _tree(tmp_path, image_id="image-1")
    _ship(t, "v12\n")
    assert _run(t, sync=True).returncode == 0
    (t["image"] / ".image-id").write_text("image-2\n")
    _ship(t, "v13\n")
    r = _sync_with(t, tmp_path, sha256sum=_hash_fails_on_call(t, tmp_path, 2))
    assert r.returncode == 0, r.stderr
    assert "started stale=[archipelago.onnx]" in r.stdout
    assert (t["vol"] / "archipelago.onnx").read_text() == "v12\n"
    (tmp_path / "again").mkdir()
    r = _sync_with(t, tmp_path / "again")
    assert "started stale=[]" in r.stdout
    assert (t["vol"] / "archipelago.onnx").read_text() == "v13\n"


def test_a_model_the_refresh_replaced_is_judged_by_its_own_check(tmp_path):
    # The first engine check cannot hash the old copy, but the refresh then
    # installs the image's model and checks that: the old copy's failure does
    # not keep the new one from starting.
    t = _tree(tmp_path, image_id="image-1")
    _ship(t, "v12\n")
    assert _run(t, sync=True).returncode == 0
    (t["image"] / ".image-id").write_text("image-2\n")
    _ship(t, "v13\n")
    r = _sync_with(t, tmp_path, sha256sum=_hash_fails_on_call(t, tmp_path, 1))
    assert r.returncode == 0, r.stderr
    assert "started stale=[]" in r.stdout
    assert (t["vol"] / "archipelago.onnx").read_text() == "v13\n"
    record = t["vol"] / ".archipelago.onnx.sha256"
    assert record.read_text().strip() == hashlib.sha256(b"v13\n").hexdigest()


def test_other_models_records_are_written_before_the_image_model_is_installed(tmp_path):
    # COCO's record update must not compete with the archipelago install for
    # the volume's last free space: it is written first.
    t = _tree(tmp_path, image_id="image-1")
    _ship(t, "v12\n")
    assert _run(t, sync=True).returncode == 0
    (t["image"] / ".image-id").write_text("image-2\n")
    (t["image"] / "yolo11n_ds.onnx").write_text("newer onnx\n")  # a new COCO ONNX too
    _ship(t, "v13\n")
    cp = shutil.which("cp")
    record = t["vol"] / ".yolo11n_ds.onnx.sha256"
    seen = tmp_path / "coco-record-at-install"
    r = _sync_with(
        t,
        tmp_path,
        cp=(
            "for a; do last=$a; done\n"
            f'case "$last" in */archipelago.onnx.tmp) cat {record} > {seen};; esac\n'
            f'exec {cp} "$@"'
        ),
    )
    assert r.returncode == 0, r.stderr
    assert seen.read_text().strip() == hashlib.sha256(b"newer onnx\n").hexdigest()


def test_a_killed_starts_staging_files_are_cleared(tmp_path):
    t = _tree(tmp_path)
    _ship(t, "v12\n")
    assert _run(t, sync=True).returncode == 0
    for leftover in ("archipelago.onnx.tmp", f"{SHIPPED}.tmp", ".image-id.tmp"):
        (t["vol"] / leftover).write_text("half a copy\n")
    assert _run(t, sync=True).returncode == 0
    assert not list(t["vol"].glob("*.tmp")) and not list(t["vol"].glob(".*.tmp"))
    assert (t["vol"] / "archipelago.onnx").read_text() == "v12\n"


def _df_free(kib: int) -> str:
    """A df that reports ``kib`` KiB available, in df -P's layout."""
    return (
        'echo "Filesystem 1024-blocks Used Available Capacity Mounted on"\n'
        f'echo "/dev/x 999999 0 {kib} 1% /"'
    )


@pytest.mark.parametrize("free_kib,installed", [(1, False), (10**9, True)])
def test_a_model_installs_only_with_its_size_again_left_free(tmp_path, free_kib, installed):
    # On a nearly full volume the unused default model must not take the room
    # the selected model's record, identity and engine still need: it is
    # refused instead, and the rest of the refresh (COCO) goes through.
    t = _tree(tmp_path, image_id="image-1")
    _ship(t, "v12\n")
    assert _run(t, sync=True).returncode == 0
    (t["image"] / ".image-id").write_text("image-2\n")
    _ship(t, "v13 " + "x" * 4096 + "\n")
    r = _sync_with(t, tmp_path, df=_df_free(free_kib))
    assert r.returncode == 0, r.stderr
    assert (t["vol"] / ".image-id").read_text() == "image-2\n"
    if installed:
        assert "started stale=[]" in r.stdout
        assert (t["vol"] / "archipelago.onnx").read_text().startswith("v13 ")
    else:
        assert "started stale=[archipelago.onnx]" in r.stdout
        assert "not installing archipelago.onnx" in r.stderr
        assert (t["vol"] / "archipelago.onnx").read_text() == "v12\n"


def test_an_unreadable_free_count_does_not_block_the_install(tmp_path):
    t = _tree(tmp_path)
    _ship(t, "v12\n")
    r = _sync_with(t, tmp_path, df="exit 1")
    assert r.returncode == 0, r.stderr
    assert (t["vol"] / "archipelago.onnx").read_text() == "v12\n"


def test_a_dangling_staging_link_is_removed_not_written_through(tmp_path):
    t = _tree(tmp_path)
    _ship(t, "v12\n")
    assert _run(t, sync=True).returncode == 0
    _ship(t, "v13\n")  # a new image's model
    (t["image"] / ".image-id").write_text("image-2\n")
    outside = tmp_path / "outside"
    outside.mkdir()
    for leftover in ("archipelago.onnx.tmp", f"{SHIPPED}.tmp"):
        (t["vol"] / leftover).symlink_to(outside / leftover)
    assert _run(t, sync=True).returncode == 0
    assert not list(outside.iterdir())
    assert (t["vol"] / "archipelago.onnx").read_text() == "v13\n"
    assert not any(p.is_symlink() for p in t["vol"].iterdir())


def test_a_staging_file_that_will_not_go_never_stops_coco(tmp_path):
    t = _tree(tmp_path)
    _ship(t, "v12\n")
    assert _run(t, sync=True).returncode == 0
    for leftover in ("archipelago.onnx.tmp", f"{SHIPPED}.tmp"):
        (t["vol"] / leftover).write_text("half a copy\n")
    # rm refuses the staging files only (as on a volume that went read-only).
    r = _sync_with(
        t,
        tmp_path,
        rm='for a; do case "$a" in *.onnx.tmp|*.shipped.tmp) exit 1;; esac; done; '
        'exec /bin/rm "$@"',
    )
    assert r.returncode == 0, r.stderr
    assert "cannot remove archipelago.onnx.tmp" in r.stderr
    assert "started stale=[]" in r.stdout


def test_an_installed_model_is_not_copied_again_on_every_start(tmp_path):
    t = _tree(tmp_path)
    _ship(t, "v12\n")
    assert _run(t, sync=True).returncode == 0
    r = _sync_with(t, tmp_path, cp='echo copied "$@" >&2; exit 1')
    assert r.returncode == 0, r.stderr
    assert "copied" not in r.stderr and "started stale=[]" in r.stdout


def test_any_model_an_image_shipped_stays_replaceable(tmp_path):
    # A rollback to an older image, then forward again: every model an image
    # installed is recognised, not just the last one.
    t = _tree(tmp_path, image_id="image-1")
    for i, model in enumerate(["v12\n", "v13\n", "v12\n", "v14\n"], start=1):
        (t["image"] / ".image-id").write_text(f"image-{i}\n")
        _ship(t, model)
        r = _run(t, sync=True)
        assert r.returncode == 0, r.stderr
        assert (t["vol"] / "archipelago.onnx").read_text() == model
        assert "kept your" not in r.stdout


def test_a_source_checkout_never_gets_a_shipped_record(tmp_path):
    t = _tree(tmp_path)
    _ship(t, "v12\n")
    (t["vol"] / "archipelago.onnx").write_text("checkout's model\n")
    assert _run(t, sync=False).returncode == 0
    assert (t["vol"] / "archipelago.onnx").read_text() == "checkout's model\n"
    assert not (t["vol"] / SHIPPED).exists()


# ── an engine is tied to the ONNX it was built from ───────────────────────────
def _model(vol: Path, onnx: str, engine_first: bool = False) -> None:
    """archipelago.onnx and its engine; by default the engine is the newer one."""
    files = [vol / "archipelago.onnx", vol / "archipelago.onnx_b2_gpu0_fp16.engine"]
    if engine_first:
        files.reverse()
    for i, f in enumerate(files):
        f.write_text(onnx if f.suffix == ".onnx" else "engine\n")
        os.utime(f, (1_000_000 + i, 1_000_000 + i))


def test_an_engine_from_the_onnx_there_is_kept_and_recorded(tmp_path):
    t = _tree(tmp_path)
    _model(t["vol"], "v12\n")
    r = _run(t, sync=False)
    assert r.returncode == 0, r.stderr
    assert (t["vol"] / "archipelago.onnx_b2_gpu0_fp16.engine").exists()
    assert len((t["vol"] / ".archipelago.onnx.sha256").read_text().strip()) == 64
    assert _run(t, sync=False).returncode == 0  # and again: same file, same engine
    assert (t["vol"] / "archipelago.onnx_b2_gpu0_fp16.engine").exists()


def test_a_replaced_onnx_drops_its_engine(tmp_path):
    t = _tree(tmp_path)
    _model(t["vol"], "v11\n")
    assert _run(t, sync=False).returncode == 0  # records v11's hash
    engine = t["vol"] / "archipelago.onnx_b2_gpu0_fp16.engine"
    (t["vol"] / "archipelago.onnx").write_text("v12\n")  # copied in, same name
    os.utime(t["vol"] / "archipelago.onnx", (900_000, 900_000))  # even with an old time
    r = _run(t, sync=False)
    assert r.returncode == 0, r.stderr
    assert not engine.exists() and "removed archipelago.onnx_b2_gpu0_fp16.engine" in r.stdout
    assert (t["vol"] / "yolo11n_ds.onnx").exists()  # other models are not touched


def test_without_a_record_an_engine_older_than_its_onnx_goes(tmp_path):
    t = _tree(tmp_path)
    _model(t["vol"], "v12\n", engine_first=True)  # the ONNX replaced after the build
    assert _run(t, sync=False).returncode == 0
    assert not (t["vol"] / "archipelago.onnx_b2_gpu0_fp16.engine").exists()


def _run_with(t: dict, tmp_path: Path, **tools: str) -> subprocess.CompletedProcess:
    """Run with stand-ins for some commands (name -> sh body) first on PATH,
    and report what the started process sees in VISION_DS_STALE_ENGINES."""
    shims = tmp_path / "shims"
    shims.mkdir(exist_ok=True)
    for name, body in tools.items():
        (shims / name).write_text("#!/bin/sh\n" + body + "\n")
        (shims / name).chmod(0o755)
    env = dict(os.environ)
    env.pop("VISION_DS_SYNC_FROM_IMAGE", None)
    env.update(
        VISION_DS_DIR=str(t["vol"]),
        VISION_DS_IMAGE_DIR=str(t["image"]),
        VISION_DS_SEED=str(t["seed"]),
        PATH=f"{shims}{os.pathsep}{env.get('PATH', '')}",
    )
    return subprocess.run(
        ["sh", str(SCRIPT), "sh", "-c", 'echo "stale=[$VISION_DS_STALE_ENGINES]"'],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def test_an_engine_that_cannot_be_removed_names_its_model_and_starts(tmp_path):
    t = _tree(tmp_path)
    _model(t["vol"], "v11\n")
    assert _run(t, sync=False).returncode == 0  # records v11's hash
    record = (t["vol"] / ".archipelago.onnx.sha256").read_text()
    (t["vol"] / "archipelago.onnx").write_text("v12\n")
    # an rm that cannot delete engines (a folder the container may not write)
    real_rm = shutil.which("rm")
    r = _run_with(t, tmp_path, rm=f'case "$*" in *.engine*) exit 1;; esac; exec {real_rm} "$@"')
    assert r.returncode == 0, r.stderr  # an unused model must not stop the start
    assert "stale=[archipelago.onnx]" in r.stdout
    assert "cannot remove archipelago.onnx_b2_gpu0_fp16.engine" in r.stderr
    assert (t["vol"] / "archipelago.onnx_b2_gpu0_fp16.engine").exists()
    # the record still names v11, so the next start tries again
    assert (t["vol"] / ".archipelago.onnx.sha256").read_text() == record
    r = _run(t, sync=False)
    assert r.returncode == 0 and "removed archipelago.onnx_b2_gpu0_fp16.engine" in r.stdout


def test_an_onnx_that_cannot_be_hashed_names_its_model_and_keeps_everything(tmp_path):
    t = _tree(tmp_path)
    _model(t["vol"], "v12\n", engine_first=True)  # would go, were it checked
    r = _run_with(t, tmp_path, sha256sum="echo 'sha256sum: read error' >&2; exit 1")
    assert r.returncode == 0, r.stderr
    assert "stale=[archipelago.onnx yolo11n_ds.onnx]" in r.stdout  # both, here
    assert "cannot hash archipelago.onnx" in r.stderr
    assert (t["vol"] / "archipelago.onnx_b2_gpu0_fp16.engine").exists()
    assert not (t["vol"] / ".archipelago.onnx.sha256").exists()


def test_a_clean_start_names_no_model(tmp_path):
    t = _tree(tmp_path)
    _model(t["vol"], "v12\n")
    r = _run_with(t, tmp_path)
    assert r.returncode == 0, r.stderr
    assert "stale=[]" in r.stdout


def test_a_record_that_cannot_be_written_stops_that_model(tmp_path):
    t = _tree(tmp_path)
    _model(t["vol"], "A\n")
    assert _run(t, sync=False).returncode == 0  # records A's hash
    record = t["vol"] / ".archipelago.onnx.sha256"
    old = record.read_text()
    (t["vol"] / "archipelago.onnx").write_text("B\n")  # A replaced by B
    real_mv = shutil.which("mv")
    r = _run_with(t, tmp_path, mv=f'case "$*" in *.sha256*) exit 1;; esac; exec {real_mv} "$@"')
    assert r.returncode == 0, r.stderr
    # A's engine is gone, but the record still names A: were B allowed to build
    # an engine now, A copied back later would match and run B's engine
    assert not (t["vol"] / "archipelago.onnx_b2_gpu0_fp16.engine").exists()
    assert record.read_text() == old
    assert "archipelago.onnx" in r.stdout.split("stale=[", 1)[1].split("]")[0].split()
    assert "cannot record" in r.stderr
    r = _run_with(t, tmp_path, mv=f'exec {real_mv} "$@"')  # writable again
    assert "stale=[]" in r.stdout and record.read_text() != old


def test_no_record_and_a_folder_it_cannot_write_keeps_a_working_engine(tmp_path):
    # An existing install whose folder the container cannot write: there is no
    # older record to misuse, so its engine keeps running on the file-time check
    t = _tree(tmp_path)
    _model(t["vol"], "A\n")  # the engine is newer than its ONNX: kept
    real_mv = shutil.which("mv")
    r = _run_with(t, tmp_path, mv=f'case "$*" in *.sha256*) exit 1;; esac; exec {real_mv} "$@"')
    assert r.returncode == 0, r.stderr
    assert "stale=[]" in r.stdout
    assert "stays on file times" in r.stderr
    assert (t["vol"] / "archipelago.onnx_b2_gpu0_fp16.engine").exists()
    assert not (t["vol"] / ".archipelago.onnx.sha256").exists()


@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root reads any file")
def test_an_unreadable_record_counts_as_an_older_one(tmp_path):
    t = _tree(tmp_path)
    _model(t["vol"], "B\n")  # the engine is newer than its ONNX: kept were there no record
    record = t["vol"] / ".archipelago.onnx.sha256"
    record.write_text("hash of another archipelago.onnx\n")
    record.chmod(0)
    r = _run(t, sync=False)
    assert r.returncode == 0, r.stderr
    assert not (t["vol"] / "archipelago.onnx_b2_gpu0_fp16.engine").exists()
    assert len(record.read_text().strip()) == 64  # replaced by this ONNX's hash
