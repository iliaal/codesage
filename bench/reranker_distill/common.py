"""Shared manifest, disjointness validation, and formatting helpers."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import yaml

PACKAGE_DIR = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_DIR.parent.parent
DEFAULT_MANIFEST = PACKAGE_DIR / "manifest.yaml"
DEFAULT_WORK_DIR = Path.home() / "ai" / "codesage-model-opt"

SUPPORTED_LANGUAGES = (
    "c",
    "cpp",
    "go",
    "java",
    "javascript",
    "php",
    "python",
    "rust",
    "typescript",
)
VALID_SPLITS = ("train", "dev", "holdout")
PERMISSIVE_LICENSES = frozenset(
    {
        "MIT",
        "Apache-2.0",
        "BSD-2-Clause",
        "BSD-3-Clause",
        "ISC",
        "Zlib",
        "BSL-1.0",
        "PHP-3.01",
    }
)

# Frozen exclusion set covering all 63 Semble repos, standing CodeSage corpora,
# and known reference mirrors so repo-disjoint validation works without external
# checkouts present.
EXPOSED_REPO_NAMES = frozenset(
    {
        # Semble (all 63)
        "abseil-cpp",
        "aeson",
        "aiohttp",
        "alamofire",
        "axios",
        "axum",
        "bash-it",
        "bats-core",
        "cats",
        "chi",
        "circe",
        "click",
        "cobra",
        "commons-lang",
        "curl",
        "dapper",
        "ecto",
        "express",
        "exposed",
        "fastapi",
        "flask",
        "fmtlib",
        "gin",
        "gson",
        "guzzle",
        "http4s",
        "httpx",
        "jackson-databind",
        "kotlinx-coroutines",
        "ktor",
        "laravel-framework",
        "lazy.nvim",
        "libuv",
        "messagepack-csharp",
        "mini.nvim",
        "model2vec",
        "monolog",
        "newtonsoft-json",
        "nlohmann-json",
        "nvm",
        "pandoc",
        "phoenix",
        "plug",
        "pydantic",
        "rack",
        "rails",
        "redis",
        "redux",
        "requests",
        "serde",
        "sinatra",
        "snapkit",
        "starlette",
        "telescope.nvim",
        "tokio",
        "trpc",
        "vapor",
        "vitest",
        "xmonad",
        "zig",
        "zig-clap",
        "zls",
        "zod",
        # Standing public CodeSage corpora
        "codesage",
        "home-assistant-core",
        "nest",
        "php-src",
        "prometheus",
        "ripgrep",
        "webpack",
    }
)

EXPOSED_REPO_SLUGS = frozenset(
    {
        "abseil/abseil-cpp",
        "aio-libs/aiohttp",
        "axios/axios",
        "burntsushi/ripgrep",
        "colinhacks/zod",
        "curl/curl",
        "encode/httpx",
        "expressjs/express",
        "fastapi/fastapi",
        "fasterxml/jackson-databind",
        "fmtlib/fmt",
        "gin-gonic/gin",
        "go-chi/chi",
        "google/gson",
        "guzzle/guzzle",
        "home-assistant/core",
        "laravel/framework",
        "libuv/libuv",
        "minishlab/model2vec",
        "nestjs/nest",
        "nlohmann/json",
        "pallets/click",
        "pallets/flask",
        "php/php-src",
        "prometheus/prometheus",
        "pydantic/pydantic",
        "psf/requests",
        "redis/redis",
        "reduxjs/redux",
        "seldaek/monolog",
        "serde-rs/serde",
        "spf13/cobra",
        "tokio-rs/axum",
        "tokio-rs/tokio",
        "trpc/trpc",
        "vitest-dev/vitest",
        "webpack/webpack",
    }
)

LANG_EXTENSIONS: dict[str, tuple[str, ...]] = {
    "c": (".c", ".h"),
    "cpp": (".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp", ".hxx"),
    "go": (".go",),
    "java": (".java",),
    "javascript": (".js", ".jsx", ".mjs", ".cjs"),
    "php": (".php",),
    "python": (".py",),
    "rust": (".rs",),
    "typescript": (".ts", ".tsx", ".mts", ".cts"),
}

HEX_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
SLUG_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")


@dataclass(frozen=True)
class RepoEntry:
    slug: str
    language: str
    split: str
    commit: str
    license: str

    @property
    def owner(self) -> str:
        return self.slug.split("/", 1)[0]

    @property
    def name(self) -> str:
        return self.slug.split("/", 1)[1]

    @property
    def repo_id(self) -> str:
        return self.slug.replace("/", "__").lower()

    @property
    def clone_url(self) -> str:
        return f"https://github.com/{self.slug}.git"

    def local_dir(self, work_dir: Path) -> Path:
        return work_dir / "repos" / self.split / self.language / self.name


@dataclass(frozen=True)
class LocalEvalEntry:
    """Private/local daily repository evaluated strictly on-prem (never mined)."""

    name: str
    language: str
    path: Path

    @property
    def slug(self) -> str:
        return f"local/{self.name}"

    @property
    def repo_id(self) -> str:
        return f"local__{self.name}".lower()

    @property
    def split(self) -> str:
        return "local"

    @property
    def commit(self) -> str:
        return "local"

    def local_dir(self, _work_dir: Path) -> Path:
        return self.path


def load_local_eval_manifest(path: Path) -> list[LocalEvalEntry]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not isinstance(raw.get("repositories"), list):
        raise ValueError(f"malformed local eval manifest at {path}")
    entries: list[LocalEvalEntry] = []
    seen: set[str] = set()
    for i, item in enumerate(raw["repositories"]):
        if not isinstance(item, dict):
            raise ValueError(f"local manifest entry #{i} must be a mapping")
        name = str(item.get("name", "")).strip()
        lang = str(item.get("language", "")).strip()
        raw_path = str(item.get("path", "")).strip()
        if not name or not lang or not raw_path:
            raise ValueError(f"local manifest entry #{i} missing name/language/path")
        if lang not in SUPPORTED_LANGUAGES:
            raise ValueError(f"{name}: unsupported language {lang!r}")
        if name.lower() in seen:
            raise ValueError(f"duplicate local repo name: {name!r}")
        seen.add(name.lower())
        entries.append(
            LocalEvalEntry(
                name=name,
                language=lang,
                path=Path(raw_path).expanduser().resolve(),
            )
        )
    if not entries:
        raise ValueError(f"local eval manifest at {path} contains no repositories")
    return entries


def load_semble_exclusions(semble_manifest: Path | None = None) -> tuple[set[str], set[str]]:
    """Return additional (names, slugs) discovered from a local Semble mirror."""
    names: set[str] = set()
    slugs: set[str] = set()
    path = semble_manifest or (Path.home() / "ai" / "codesage_ref" / "semble" / "benchmarks" / "repos.json")
    if not path.is_file():
        return names, slugs
    data = json.loads(path.read_text(encoding="utf-8"))
    for entry in data:
        if not isinstance(entry, dict):
            continue
        name = entry.get("name")
        if isinstance(name, str) and name:
            names.add(name.lower())
        url = entry.get("url")
        if isinstance(url, str) and "github.com/" in url:
            tail = url.split("github.com/", 1)[1].removesuffix(".git").strip("/")
            if "/" in tail:
                slugs.add(tail.lower())
    return names, slugs


def load_manifest(
    path: Path = DEFAULT_MANIFEST,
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

    validate_manifest(entries, extra_semble_manifest=extra_semble_manifest)
    return entries


def validate_manifest(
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
    for entry in entries:
        if not SLUG_RE.match(entry.slug):
            raise ValueError(f"invalid GitHub slug: {entry.slug!r}")
        if entry.language not in SUPPORTED_LANGUAGES:
            raise ValueError(f"{entry.slug}: unsupported language {entry.language!r}")
        if entry.split not in VALID_SPLITS:
            raise ValueError(f"{entry.slug}: invalid split {entry.split!r}")
        if not HEX_SHA_RE.match(entry.commit):
            raise ValueError(f"{entry.slug}: commit must be a 40-char lowercase SHA, got {entry.commit!r}")
        if entry.license not in PERMISSIVE_LICENSES:
            raise ValueError(f"{entry.slug}: non-allowlisted license {entry.license!r}")

        slug_lc = entry.slug.lower()
        name_lc = entry.name.lower()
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


def format_rerank_header_text(
    file_path: str,
    symbols: list[tuple[str, str]],
    content: str,
) -> str:
    """Format `# <file_path>\\n# <name> (<kind>)\\n<content>` matching semantic.rs.

    Skips prepending when `content` already carries `# <file_path>` (non-C/Rust
    chunks stored by `crates/graph/src/semantic.rs`).
    """
    prefix_line = f"# {file_path}"
    if content == prefix_line or content.startswith(f"{prefix_line}\n"):
        return content

    lines = [prefix_line]
    for name, kind in symbols:
        if name and kind:
            lines.append(f"# {name} ({kind})")
    return "\n".join(lines) + "\n" + content


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
