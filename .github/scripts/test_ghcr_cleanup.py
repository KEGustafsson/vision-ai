"""Tests for ghcr_cleanup.plan: which package versions stay.

Run: python -m pytest .github/scripts
"""

from __future__ import annotations

import pytest
from ghcr_cleanup import Refuse, is_release_tag, plan


def _v(digest: str, *tags: str) -> dict:
    return {
        "id": hash(digest) & 0xFFFF,
        "name": digest,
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
    keep, drop = plan(_package(), {"0.2.0"}, children)
    assert _names(keep) == [
        "sha256:att-arm",
        "sha256:img-arm",
        "sha256:rel-ds",
        "sha256:rel-ds-arm",
    ]
    assert "sha256:edge-ds" in _names(drop) and "sha256:cache" in _names(drop)


def test_deletes_a_withdrawn_release_and_its_untagged_parts():
    _, drop = plan(_package(), {"0.2.0"}, children)
    assert {"sha256:old-ds", "sha256:old-img", "sha256:old-att"} <= set(_names(drop))


def test_keeps_every_published_release():
    keep, _ = plan(_package(), {"0.2.0", "0.1.9"}, children)
    assert {"sha256:old-ds", "sha256:old-img", "sha256:old-att"} <= set(_names(keep))


def test_a_bare_variant_tag_on_a_withdrawn_release_goes():
    pkg = [_v("sha256:rel", "0.2.0-cpu"), _v("sha256:stale", "cpu")]
    keep, drop = plan(pkg, {"0.2.0"}, children)
    assert _names(keep) == ["sha256:rel"] and _names(drop) == ["sha256:stale"]


@pytest.mark.parametrize(
    "tag,ok",
    [
        ("0.2.0-deepstream", True),
        ("0.2.0-deepstream-xavier-arm64", True),
        ("0.2.0", True),
        ("0.2.01-cpu", False),  # another version that only starts alike
        ("10.2.0-cpu", False),
        ("edge-cpu", False),
        ("buildcache-cpu-amd64", False),
    ],
)
def test_release_tags(tag, ok):
    assert is_release_tag(tag, {"0.2.0"}) is ok


def test_a_pre_release_version_with_a_suffix():
    assert is_release_tag("1.0.0-rc.1-deepstream", {"1.0.0-rc.1"})
    assert not is_release_tag("1.0.0-deepstream", {"1.0.0-rc.1"})


def test_refuses_with_no_release():
    with pytest.raises(Refuse):
        plan(_package(), set(), children)


def test_refuses_when_no_image_carries_a_release_tag():
    with pytest.raises(Refuse):
        plan(_package(), {"9.9.9"}, children)


def test_refuses_when_a_kept_manifest_cannot_be_read():
    def broken(digest):
        if digest == "sha256:rel-ds-arm":
            raise OSError("registry unreachable")
        return children(digest)

    with pytest.raises(Refuse):
        plan(_package(), {"0.2.0"}, broken)
