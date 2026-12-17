"""Step 3 manifest loader and strict split/org disjointness validation."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Iterable

import yaml

BENCH_DIR = Path(__file__).resolve().parent.parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

from reranker_distill.common import (  # noqa: E402
    EXPOSED_REPO_NAMES,
    EXPOSED_REPO_SLUGS,
    HEX_SHA_RE,
    PERMISSIVE_LICENSES,
    SLUG_RE,
    SUPPORTED_LANGUAGES,
    RepoEntry,
    load_semble_exclusions,
)

PACKAGE_DIR = Path(__file__).resolve().parent
DEFAULT_MANIFEST_V3 = PACKAGE_DIR / "manifest_v3.yaml"
VALID_SPLITS_V3 = ("train", "dev", "holdout", "holdout_v2")


def load_manifest_v3(
    path: Path = DEFAULT_MANIFEST_V3,
    *,
    extra_semble_manifest: Path | None = None,
) -> list[RepoEntry]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not isinstance(raw.get("repositories"), list):
        raise ValueError(f"malformed manifest at {path}: expected mapping with 'repositories' list")

    entries: list[RepoEntry] = []
    for i, item in enumerate(raw["repositories"]):
        if not isinstance(item, dict):
            raise ValueError(f"manifest repository #{i} must be a mapping")
        missing = [k for k in ("slug", "language", "split", "commit", "license") if not item.get(k)]
        if missing:
            raise ValueError(f"manifest repository #{i} missing required keys: {missing}")
        entries.append(
            RepoEntry(
                slug=str(item["slug"]),
                language=str(item["language"]),
                split=str(item["split"]),
                commit=str(item["commit"]),
                license=str(item["license"]),
            )
        )

    validate_manifest_v3(entries, extra_semble_manifest=extra_semble_manifest)
    return entries


def validate_manifest_v3(
    entries: Iterable[RepoEntry],
    *,
    extra_semble_manifest: Path | None = None,
) -> None:
    entries = list(entries)
    if not entries:
        raise ValueError("manifest contains no repositories")

    extra_names, extra_slugs = load_semble_exclusions(extra_semble_manifest)
    exposed_names = EXPOSED_REPO_NAMES | extra_names
    exposed_slugs = EXPOSED_REPO_SLUGS | extra_slugs

    seen_slugs: dict[str, str] = {}
    seen_names: dict[str, str] = {}
    train_owners: set[str] = set()
    holdout_v2_owners: dict[str, str] = {}

    for entry in entries:
        if not SLUG_RE.match(entry.slug):
            raise ValueError(f"invalid GitHub slug: {entry.slug!r}")
        if entry.language not in SUPPORTED_LANGUAGES:
            raise ValueError(f"{entry.slug}: unsupported language {entry.language!r}")
        if entry.split not in VALID_SPLITS_V3:
            raise ValueError(f"{entry.slug}: invalid split {entry.split!r}")
        if not HEX_SHA_RE.match(entry.commit):
            raise ValueError(f"{entry.slug}: commit must be a 40-char lowercase SHA, got {entry.commit!r}")
        if entry.license not in PERMISSIVE_LICENSES:
            raise ValueError(f"{entry.slug}: non-allowlisted license {entry.license!r}")

        slug_lc = entry.slug.lower()
        name_lc = entry.name.lower()
        owner_lc = entry.owner.lower()
        if slug_lc in seen_slugs:
            raise ValueError(f"duplicate repository slug {entry.slug} (splits: {seen_slugs[slug_lc]}, {entry.split})")
        if name_lc in seen_names:
            raise ValueError(
                f"duplicate repository basename {entry.name} across {seen_names[name_lc]} and {entry.slug}"
            )
        if slug_lc in exposed_slugs or name_lc in exposed_names:
            raise ValueError(f"repository {entry.slug} overlaps an exposed Semble/CodeSage corpus")

        seen_slugs[slug_lc] = entry.split
        seen_names[name_lc] = entry.slug
        if entry.split == "train":
            train_owners.add(owner_lc)
        elif entry.split == "holdout_v2":
            holdout_v2_owners[owner_lc] = entry.slug

    shared_owners = train_owners & set(holdout_v2_owners)
    if shared_owners:
        offenders = [holdout_v2_owners[o] for o in sorted(shared_owners)]
        raise ValueError(f"holdout_v2 shares GitHub org with train: {offenders}")
