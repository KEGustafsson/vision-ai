#!/usr/bin/env python3
"""Keep only release images in the GHCR container package; delete the rest.

A package version is kept when one of its tags belongs to a published GitHub
Release: the tag is the release's version (tag name without the leading "v")
or starts with "<version>-" (0.2.0-deepstream, 0.2.0-deepstream-arm64, ...).
Everything those images reference is kept too: a multi-arch tag is an index
whose per-arch images and build attestations are separate, often untagged,
package versions, and deleting one would break pulling the tag.

Every other version is deleted: images of a withdrawn release, a bare variant
tag left pointing at one, untagged leftovers and any other tag.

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


class Refuse(RuntimeError):
    """A reason to delete nothing at all."""


# ── the decision (pure, tested in test_ghcr_cleanup.py) ──────────────────────


def is_release_tag(tag: str, versions: Iterable[str]) -> bool:
    return any(tag == v or tag.startswith(v + "-") for v in versions)


def plan(
    package_versions: List[dict],
    release_versions: Set[str],
    children: Callable[[str], List[str]],
) -> Tuple[List[dict], List[dict]]:
    """Split the package's versions into (keep, delete).

    ``package_versions`` are GitHub API objects (``id``, ``name`` = digest,
    ``metadata.container.tags``). ``children(digest)`` returns the digests a
    manifest references (empty for an image manifest); it raises when the
    manifest cannot be read, which aborts the whole plan.
    """
    if not release_versions:
        raise Refuse("no published GitHub Release: refusing to delete every image")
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
    kept = [v for v in package_versions if v["name"] in keep]
    dropped = [v for v in package_versions if v["name"] not in keep]
    return kept, dropped


def _tags(version: dict) -> List[str]:
    return list(((version.get("metadata") or {}).get("container") or {}).get("tags") or [])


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


def release_versions(repo: str, token: str) -> Set[str]:
    releases = _paged("%s/repos/%s/releases" % (API, repo), token)
    return {
        r["tag_name"][1:] if r["tag_name"].startswith("v") else r["tag_name"]
        for r in releases
        if not r.get("draft")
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
        versions = _paged(base + "/versions", token)
        releases = release_versions(args.repo, token)
        print("releases: %s" % (", ".join(sorted(releases)) or "none"))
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
