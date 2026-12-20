"""Tests for ghcr_cleanup.plan: which package versions stay.

Run: python -m pytest .github/scripts
"""

from __future__ import annotations

import json
import pathlib
import re
from datetime import datetime, timedelta, timezone

import pytest
import yaml
from ghcr_cleanup import ARCHES, UNTAGGED_GRACE, VARIANTS, Refuse, is_release_tag, plan

NOW = datetime(2026, 12, 19, 12, 0, tzinfo=timezone.utc)
OLD = (NOW - timedelta(days=3)).strftime("%Y-%m-%dT%H:%M:%SZ")


def _v(digest: str, *tags: str, created: str = OLD) -> dict:
    return {
        "id": hash(digest) & 0xFFFF,
        "name": digest,
        "created_at": created,
        "metadata": {"container": {"tags": list(tags)}},
    }


# A release as the release workflow pushes it: one tag per arch (an index of
# the image and its attestation), joined into one multi-arch tag (an index of
# both arches' images and attestations), plus the bare variant tag on a full
# release. Only the indexes carry tags.
TREE = {
    "sha256:rel-ds": ["sha256:img-arm", "sha256:att-arm"],
    "sha256:rel-ds-arm": ["sha256:img-arm", "sha256:att-arm"],
    "sha256:old-ds": ["sha256:old-img", "sha256:old-att"],
    "sha256:edge-ds": ["sha256:edge-img", "sha256:edge-att"],
}


def children(digest: str):
    return TREE.get(digest, [])


def _package():
    return [
        _v("sha256:rel-ds", "0.2.0-deepstream", "deepstream"),
        _v("sha256:rel-ds-arm", "0.2.0-deepstream-arm64"),
        _v("sha256:img-arm"),
        _v("sha256:att-arm"),
        # a withdrawn release, edge, build cache and an untagged leftover
        _v("sha256:old-ds", "0.1.9-deepstream"),
        _v("sha256:old-img"),
        _v("sha256:old-att"),
        _v("sha256:edge-ds", "edge-deepstream"),
        _v("sha256:edge-img"),
        _v("sha256:edge-att"),
        _v("sha256:cache", "buildcache-deepstream-arm64"),
        _v("sha256:loose"),
    ]


def _names(versions):
    return sorted(v["name"] for v in versions)


def test_keeps_a_release_and_everything_it_references():
    keep, drop = plan(_package(), {"0.2.0"}, children, NOW)
    assert _names(keep) == [
        "sha256:att-arm",
        "sha256:img-arm",
        "sha256:rel-ds",
        "sha256:rel-ds-arm",
    ]
    assert "sha256:edge-ds" in _names(drop) and "sha256:cache" in _names(drop)


def test_deletes_a_withdrawn_release_and_its_untagged_parts():
    _, drop = plan(_package(), {"0.2.0"}, children, NOW)
    assert {"sha256:old-ds", "sha256:old-img", "sha256:old-att"} <= set(_names(drop))


def test_keeps_every_published_release():
    keep, _ = plan(_package(), {"0.2.0", "0.1.9"}, children, NOW)
    assert {"sha256:old-ds", "sha256:old-img", "sha256:old-att"} <= set(_names(keep))


def test_a_bare_variant_tag_on_a_withdrawn_release_goes():
    pkg = [_v("sha256:rel", "0.2.0-cpu"), _v("sha256:stale", "cpu")]
    keep, drop = plan(pkg, {"0.2.0"}, children, NOW)
    assert _names(keep) == ["sha256:rel"] and _names(drop) == ["sha256:stale"]


@pytest.mark.parametrize(
    "tag,ok",
    [
        ("0.2.0-deepstream", True),
        ("0.2.0-deepstream-xavier-arm64", True),
        ("0.2.0", False),  # no release pushes a bare version
        ("0.2.01-cpu", False),  # another version that only starts alike
        ("10.2.0-cpu", False),
        ("edge-cpu", False),
        ("buildcache-cpu-amd64", False),
        ("0.2.0-rc.1-cpu", False),  # a pre-release of it, not one of its tags
        ("0.2.0-cpu-riscv64", False),
        ("0.2.0-nightly", False),
    ],
)
def test_release_tags(tag, ok):
    assert is_release_tag(tag, {"0.2.0"}) is ok


def test_a_pre_release_version_with_a_suffix():
    assert is_release_tag("1.0.0-rc.1-deepstream", {"1.0.0-rc.1"})
    assert not is_release_tag("1.0.0-deepstream", {"1.0.0-rc.1"})


def test_a_pre_release_named_like_an_image_tag_does_not_keep_it():
    # v1.0.0-cpu is a valid pre-release tag; its own cpu image is 1.0.0-cpu-cpu.
    assert not is_release_tag("1.0.0-cpu", {"1.0.0-cpu"})
    assert is_release_tag("1.0.0-cpu-cpu", {"1.0.0-cpu"})
    keep, drop = plan(
        [_v("sha256:stable", "1.0.0-cpu"), _v("sha256:pre", "1.0.0-cpu-cpu")],
        {"1.0.0-cpu"},  # 1.0.0 withdrawn
        children,
        NOW,
    )
    assert _names(keep) == ["sha256:pre"] and _names(drop) == ["sha256:stable"]


def test_no_tag_belongs_to_two_versions():
    # A tag is <version>-<suffix>; it would be ambiguous if one suffix ended in
    # "-" plus another, as <version>-x-<other> could then be either.
    suffixes = list(VARIANTS) + ["%s-%s" % (v, a) for v in VARIANTS for a in ARCHES]
    for s in suffixes:
        for other in suffixes:
            assert not s.endswith("-" + other), (s, other)


def test_a_withdrawn_pre_release_goes_while_its_stable_version_stays():
    pkg = [
        _v("sha256:stable", "1.0.0-cpu"),
        _v("sha256:rc", "1.0.0-rc.1-cpu"),
        _v("sha256:rc-arm", "1.0.0-rc.1-cpu-arm64"),
    ]
    keep, drop = plan(pkg, {"1.0.0"}, children, NOW)
    assert _names(keep) == ["sha256:stable"]
    assert _names(drop) == ["sha256:rc", "sha256:rc-arm"]


def test_an_untagged_version_of_an_unfinished_push_stays():
    # A push uploads the per-arch manifests before the index that tags them.
    young = (NOW - UNTAGGED_GRACE + timedelta(minutes=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
    pkg = _package() + [_v("sha256:in-flight", created=young), _v("sha256:no-time", created="")]
    keep, drop = plan(pkg, {"0.2.0"}, children, NOW)
    assert {"sha256:in-flight", "sha256:no-time"} <= set(_names(keep))
    assert "sha256:loose" in _names(drop)


def test_a_young_tagged_version_is_still_judged_by_its_tag():
    young = NOW.strftime("%Y-%m-%dT%H:%M:%SZ")
    pkg = [_v("sha256:rel", "0.2.0-cpu"), _v("sha256:other", "pr-12-cpu", created=young)]
    _, drop = plan(pkg, {"0.2.0"}, children, NOW)
    assert _names(drop) == ["sha256:other"]


def test_the_suffixes_match_the_build_matrix():
    # A variant missing here would have its images deleted after every release.
    wf = pathlib.Path(__file__).resolve().parents[1] / "workflows" / "docker-images.yml"
    rows = [json.loads(m) for m in re.findall(r'\{"variant":[^{}]*\}', wf.read_text())]
    assert rows, "no build matrix found in docker-images.yml"
    assert {r["variant"] for r in rows} == set(VARIANTS)
    assert {r["arch"] for r in rows} == set(ARCHES)


def test_refuses_with_no_release():
    with pytest.raises(Refuse):
        plan(_package(), set(), children, NOW)


def test_refuses_when_no_image_carries_a_release_tag():
    with pytest.raises(Refuse):
        plan(_package(), {"9.9.9"}, children, NOW)


def test_refuses_when_a_kept_manifest_cannot_be_read():
    def broken(digest):
        if digest == "sha256:rel-ds-arm":
            raise OSError("registry unreachable")
        return children(digest)

    with pytest.raises(Refuse):
        plan(_package(), {"0.2.0"}, broken, NOW)


# ── Serialization: a cleanup never overlaps a release's publication ──────────
# The cleanup deletes from a snapshot of the package. A release that pushed, or
# reused an older untagged manifest, after that snapshot could lose an image it
# needs. The tag and grace rules above narrow that window; what closes it is
# that no image is ever pushed while a cleanup runs. These pin that down.

WORKFLOWS = pathlib.Path(__file__).resolve().parents[1] / "workflows"
PUSHES = ("docker/build-push-action", "docker push", "--push", "imagetools")


def _workflows():
    return {p.name: yaml.safe_load(p.read_text()) for p in sorted(WORKFLOWS.glob("*.y*ml"))}


def _jobs_using(wfs, called):
    return sorted(
        name
        for name, wf in wfs.items()
        for job in (wf.get("jobs") or {}).values()
        if str(job.get("uses", "")).endswith("/" + called)
    )


def test_only_a_release_pushes_images_and_only_inside_the_publish_group():
    wfs = _workflows()
    for name in wfs:
        if name != "docker-images.yml":
            text = (WORKFLOWS / name).read_text()
            assert not [p for p in PUSHES if p in text], f"{name} pushes images itself"
    pushers = sorted(
        name
        for name, wf in wfs.items()
        for job in (wf.get("jobs") or {}).values()
        if str(job.get("uses", "")).endswith("/docker-images.yml")
        and (job.get("with") or {}).get("push") is not False
    )
    assert pushers == ["release.yml"]
    assert wfs["release.yml"]["concurrency"] == {
        "group": "ghcr-publish",
        "cancel-in-progress": False,
    }


def _cleanup_group(event: str) -> str:
    """The concurrency group ghcr-cleanup.yml takes for a run of ``event``.

    Evaluates the one expression form it uses, ``event_name == X && A || B``.
    In a called workflow github.event_name is the caller's event.
    """
    group = _workflows()["ghcr-cleanup.yml"]["concurrency"]["group"]
    m = re.fullmatch(r"\$\{\{ github\.event_name == '(\w+)' && '([\w-]+)' \|\| (.+) \}\}", group)
    assert m, f"unexpected concurrency expression: {group}"
    return m[2] if event == m[1] else m[3]


def test_a_manual_cleanup_waits_for_any_release_and_never_runs_beside_one():
    wf = _workflows()["ghcr-cleanup.yml"]
    triggers = wf.get("on", wf.get(True))  # PyYAML reads a bare `on` as True
    assert set(triggers) == {"workflow_call", "workflow_dispatch"}
    assert wf["concurrency"]["cancel-in-progress"] is False
    assert _cleanup_group("workflow_dispatch") == "ghcr-publish"


def test_a_release_runs_its_cleanup_inside_its_own_group_without_deadlock():
    wfs = _workflows()
    # Only release.yml calls the cleanup, so a called run is always inside the
    # group its caller holds; taking that group again would wait on itself.
    assert _jobs_using(wfs, "ghcr-cleanup.yml") == ["release.yml"]
    called = _cleanup_group("push")
    assert "ghcr-publish" not in called and "github.run_id" in called
    # And the script runs nowhere else.
    users = [n for n in wfs if "ghcr_cleanup.py" in (WORKFLOWS / n).read_text()]
    assert users == ["ghcr-cleanup.yml"]
