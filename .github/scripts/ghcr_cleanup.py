#!/usr/bin/env python3
"""Keep only release images in the GHCR container package; delete the rest.

A package version is kept when one of its tags belongs to a release version:
"<version>-<variant>" or "<version>-<variant>-<arch>" (0.2.0-deepstream,
0.2.0-deepstream-arm64, ...), the only tags a release pushes besides the bare
"<variant>" tags that share their versions.
The release versions are those of every published GitHub Release and of every
"v*" git tag. A tag is pushed before release.yml pushes any of its images, so a
release still publishing (no GitHub Release yet) keeps its images too; the
package's versions are listed before the tags for the same reason.

Everything those images reference is kept too: a multi-arch tag is an index
whose per-arch images and build attestations are separate, often untagged,
package versions, and deleting one would break pulling the tag. An untagged
version younger than an hour is kept as well: it may be part of a push whose
tag has not landed yet.

Every other version is deleted: images of a withdrawn release (its GitHub
Release and its git tag deleted), a bare variant tag left pointing at one,
untagged leftovers and any other tag.

It refuses to delete anything when it finds no release image at all, or when
it cannot read a manifest it has to keep: when unsure, keep.

Usage (GH_TOKEN needs read and delete access to the package):
  ghcr_cleanup.py --repo owner/name --package vision-ai [--dry-run]
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from typing import Callable, Iterable, List, Optional, Set, Tuple

API = "https://api.github.com"
REGISTRY = "https://ghcr.io"
INDEX_TYPES = {
    "application/vnd.oci.image.index.v1+json",
    "application/vnd.docker.distribution.manifest.list.v2+json",
}
ACCEPT = ", ".join(
    sorted(INDEX_TYPES)
    + [
        "application/vnd.oci.image.manifest.v1+json",
        "application/vnd.docker.distribution.manifest.v2+json",
    ]
)


# The variants and architectures of docker-images.yml's build matrix (a test
# keeps these in step with it). A tag with any other suffix is not a release's.
VARIANTS = ("mock", "cpu", "jetson", "deepstream", "deepstream-xavier")
ARCHES = ("amd64", "arm64")
# How long an untagged version may be an unfinished push rather than a leftover.
UNTAGGED_GRACE = timedelta(hours=1)


class Refuse(RuntimeError):
    """A reason to delete nothing at all."""


# ── the decision (pure, tested in test_ghcr_cleanup.py) ──────────────────────


def is_release_tag(tag: str, versions: Iterable[str]) -> bool:
    """Whether ``tag`` is one of a release version's own tags.

    Exact, so that 1.0.0 does not claim 1.0.0-rc.1-cpu: the suffix after the
    version must be a known variant, optionally followed by a known arch. A
    bare version is never one (no release pushes it), which also keeps a
    pre-release named like an image tag (v1.0.0-cpu) from claiming 1.0.0's.
    """
    for v in versions:
        if not tag.startswith(v + "-"):
            continue
        rest = tag[len(v) + 1 :]
        for variant in VARIANTS:
            if rest == variant or rest in ("%s-%s" % (variant, a) for a in ARCHES):
                return True
    return False


def plan(
    package_versions: List[dict],
    release_versions: Set[str],
    children: Callable[[str], List[str]],
    now: Optional[datetime] = None,
) -> Tuple[List[dict], List[dict]]:
    """Split the package's versions into (keep, delete).

    ``package_versions`` are GitHub API objects (``id``, ``name`` = digest,
    ``created_at``, ``metadata.container.tags``). ``children(digest)`` returns
    the digests a manifest references (empty for an image manifest); it raises
    when the manifest cannot be read, which aborts the whole plan.
    """
    if not release_versions:
        raise Refuse("no release or release tag: refusing to delete every image")
    roots = [
        v["name"]
        for v in package_versions
        if any(is_release_tag(t, release_versions) for t in _tags(v))
    ]
    if not roots:
        raise Refuse(
            "no image is tagged with a release version (%s): refusing to delete "
            "every image" % ", ".join(sorted(release_versions))
        )
    keep: Set[str] = set()
    todo = list(roots)
    while todo:
        digest = todo.pop()
        if digest in keep:
            continue
        keep.add(digest)
        try:
            todo.extend(children(digest))
        except Exception as exc:  # noqa: BLE001 - any failure means "unsure"
            raise Refuse("cannot read manifest %s: %s" % (digest, exc)) from exc
    now = now or datetime.now(timezone.utc)
    for v in package_versions:
        if not _tags(v) and _young(v, now):
            keep.add(v["name"])
    kept = [v for v in package_versions if v["name"] in keep]
    dropped = [v for v in package_versions if v["name"] not in keep]
    return kept, dropped


def _tags(version: dict) -> List[str]:
    return list(((version.get("metadata") or {}).get("container") or {}).get("tags") or [])


def _young(version: dict, now: datetime) -> bool:
    """Created within UNTAGGED_GRACE; an unreadable time counts as young."""
    try:
        created = datetime.fromisoformat(version["created_at"].replace("Z", "+00:00"))
    except (AttributeError, KeyError, TypeError, ValueError):
        return True
    if created.tzinfo is None:
        created = created.replace(tzinfo=timezone.utc)
    return now - created < UNTAGGED_GRACE


# ── GitHub and registry access ───────────────────────────────────────────────


def _request(
    url: str,
    token: str,
    method: str = "GET",
    accept: Optional[str] = None,
    auth: Optional[str] = None,
):
    req = urllib.request.Request(url, method=method)
    req.add_header("Authorization", auth or "Bearer " + token)
    req.add_header("Accept", accept or "application/vnd.github+json")
    req.add_header("X-GitHub-Api-Version", "2022-11-28")
    with urllib.request.urlopen(req, timeout=60) as resp:
        body = resp.read()
        return resp.headers, (json.loads(body) if body else None)


def _paged(url: str, token: str) -> List[dict]:
    items: List[dict] = []
    page = 1
    while True:
        sep = "&" if "?" in url else "?"
        _, data = _request("%s%sper_page=100&page=%d" % (url, sep, page), token)
        if not data:
            return items
        items.extend(data)
        page += 1


def _version(tag_name: str) -> str:
    return tag_name[1:] if tag_name.startswith("v") else tag_name


def release_versions(repo: str, token: str) -> Set[str]:
    """Versions of every published GitHub Release and every v* git tag."""
    releases = _paged("%s/repos/%s/releases" % (API, repo), token)
    # /tags pages; git/matching-refs would be shorter but ignores page and
    # would never end _paged's loop.
    tags = _paged("%s/repos/%s/tags" % (API, repo), token)
    return {_version(r["tag_name"]) for r in releases if not r.get("draft")} | {
        _version(t["name"]) for t in tags if t["name"].startswith("v")
    }


def package_base(owner: str, package: str, token: str) -> str:
    _, user = _request("%s/users/%s" % (API, owner), token)
    kind = "orgs" if user.get("type") == "Organization" else "users"
    return "%s/%s/%s/packages/container/%s" % (
        API,
        kind,
        owner,
        urllib.parse.quote(package, safe=""),
    )


class Registry:
    def __init__(self, owner: str, package: str, token: str):
        self.repo = "%s/%s" % (owner.lower(), package)
        basic = base64.b64encode(("x:" + token).encode()).decode()
        _, data = _request(
            "%s/token?service=ghcr.io&scope=repository:%s:pull" % (REGISTRY, self.repo),
            token,
            accept="application/json",
            auth="Basic " + basic,
        )
        self.bearer = "Bearer " + data["token"]

    def children(self, digest: str) -> List[str]:
        _, manifest = _request(
            "%s/v2/%s/manifests/%s" % (REGISTRY, self.repo, digest),
            "",
            accept=ACCEPT,
            auth=self.bearer,
        )
        if manifest.get("mediaType") in INDEX_TYPES or "manifests" in manifest:
            return [m["digest"] for m in manifest.get("manifests", [])]
        return []


def _describe(v: dict) -> str:
    tags = _tags(v)
    return "%s %s" % (v["name"][:19], ",".join(tags) if tags else "(untagged)")


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--repo", required=True, help="owner/name of the repository")
    ap.add_argument("--package", required=True, help="container package name")
    ap.add_argument("--dry-run", action="store_true", help="only list what would go")
    args = ap.parse_args(argv)
    token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN")
    if not token:
        print("::error::GH_TOKEN is not set")
        return 2
    owner = args.repo.split("/")[0]

    try:
        base = package_base(owner, args.package, token)
        # The versions first, then the releases and tags: an image listed here
        # was pushed before this point, so its release's tag already exists.
        versions = _paged(base + "/versions", token)
        releases = release_versions(args.repo, token)
        print("release versions: %s" % (", ".join(sorted(releases)) or "none"))
        print("package versions: %d" % len(versions))
        kept, dropped = plan(versions, releases, Registry(owner, args.package, token).children)
    except Refuse as exc:
        print("::error::%s; nothing deleted" % exc)
        return 1
    except urllib.error.HTTPError as exc:
        print("::error::%s %s; nothing deleted" % (exc.code, exc.url))
        return 1

    for v in kept:
        print("keep    %s" % _describe(v))
    failed = 0
    for v in dropped:
        if args.dry_run:
            print("would delete %s" % _describe(v))
            continue
        try:
            _request("%s/versions/%d" % (base, v["id"]), token, method="DELETE")
            print("deleted %s" % _describe(v))
        except urllib.error.HTTPError as exc:
            failed += 1
            print("::warning::cannot delete %s: HTTP %d" % (_describe(v), exc.code))
    print(
        "kept %d, %s %d"
        % (len(kept), "would delete" if args.dry_run else "deleted", len(dropped) - failed)
    )
    if failed:
        print(
            "::error::%d version(s) could not be deleted (the token needs admin "
            "access to the package)" % failed
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
