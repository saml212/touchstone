"""Anti-scaffold pre-check for difficulty-deepening."""

from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path

import yaml

from ..harness import _files
from ..policy import MIN_DEEPEN_SOURCE_FILES, MIN_DEEPEN_SOURCE_LOC

_GENERIC_BASE_IMAGES = frozenset(
    {
        "almalinux",
        "alpine",
        "amazonlinux",
        "archlinux",
        "buildpack-deps",
        "busybox",
        "centos",
        "clang",
        "debian",
        "eclipse-temurin",
        "elixir",
        "fedora",
        "gcc",
        "golang",
        "node",
        "openjdk",
        "perl",
        "php",
        "python",
        "rockylinux",
        "ruby",
        "rust",
        "scratch",
        "ubuntu",
    }
)
_COMPOSE_RE = re.compile(r"^docker-compose.*\.ya?ml$")
_FROM_RE = re.compile(
    r"(?im)^\s*FROM\s+(?:--platform=\S+\s+)?(?P<image>\S+)(?:\s+AS\s+(?P<stage>\S+))?"
)
_ARG_RE = re.compile(r"(?im)^\s*ARG\s+(?P<name>[A-Za-z_][A-Za-z0-9_]*)(?:=(?P<val>.*))?$")
_ARG_REF_RE = re.compile(
    r"\$\{(?P<braced>[A-Za-z_][A-Za-z0-9_]*)(?::-(?P<default>[^}]*))?\}|\$(?P<bare>[A-Za-z_][A-Za-z0-9_]*)"
)
_UPSTREAM_FETCH_RE = re.compile(
    r"(?im)("
    r"\bgit\s+(?:clone|fetch|submodule\s+update)\b"
    r"|^\s*ADD\s+https?://"
    r"|\b(?:curl|wget)\b[^\n]*(?:\.tar\.(?:gz|xz|bz2|zst)|\.tgz|\.zip|/archive/|/releases/download/)"
    r")"
)
_SOURCE_EXTS = frozenset(
    {
        ".bash",
        ".c",
        ".cc",
        ".cjs",
        ".cpp",
        ".cs",
        ".cxx",
        ".erl",
        ".ex",
        ".exs",
        ".fs",
        ".go",
        ".graphql",
        ".h",
        ".hcl",
        ".hh",
        ".hpp",
        ".hs",
        ".java",
        ".jl",
        ".js",
        ".jsx",
        ".kt",
        ".lua",
        ".mjs",
        ".ml",
        ".mli",
        ".php",
        ".pl",
        ".proto",
        ".py",
        ".r",
        ".rb",
        ".rs",
        ".scala",
        ".sh",
        ".sql",
        ".swift",
        ".tf",
        ".thrift",
        ".ts",
        ".tsx",
        ".zig",
        ".zsh",
    }
)


class ScaffoldDeepenError(ValueError):
    """Raised when difficulty-deepening is requested on a tiny synthetic wrapper."""


def _env_root(path: Path) -> Path:
    sub = path / "environment"
    return sub if sub.is_dir() else path


def _scaffold_roots(prior_task: Path, env: Path | None) -> list[Path]:
    candidates = [p for p in (env, prior_task) if p is not None]
    roots: list[Path] = []
    seen: set[Path] = set()
    for cand in candidates:
        root = _env_root(cand)
        if not root.is_dir():
            continue
        resolved = root.resolve()
        if resolved not in seen:
            seen.add(resolved)
            roots.append(resolved)
    return roots


def _has_registry_host(segment: str) -> bool:
    return "." in segment or ":" in segment or segment.lower() == "localhost"


def _strip_library_prefix(parts: list[str]) -> list[str]:
    if len(parts) >= 3 and parts[0].lower() == "docker" and parts[1].lower() == "library":
        return parts[2:]
    if len(parts) == 2 and parts[0].lower() == "library":
        return parts[1:]
    return parts


def _normalize_image_repo(raw: str) -> str:
    cleaned = raw.strip().strip("'\"")
    if not cleaned or "$" in cleaned:
        return ""
    parts = cleaned.split("@", 1)[0].split("/")
    if len(parts) > 1 and _has_registry_host(parts[0]):
        parts = parts[1:]
    if parts:
        parts[-1] = parts[-1].split(":", 1)[0]
    return "/".join(_strip_library_prefix(parts)).lower()


def _expand_dockerfile_args(image: str, args: Mapping[str, str]) -> str:
    def _sub(match: re.Match[str]) -> str:
        name = match.group("braced") or match.group("bare") or ""
        if name in args and args[name]:
            return args[name]
        return match.group("default") or match.group(0)

    return _ARG_REF_RE.sub(_sub, image)


def _dockerfile_args(text: str) -> dict[str, str]:
    args: dict[str, str] = {}
    for match in _ARG_RE.finditer(text):
        val = (match.group("val") or "").strip().strip("'\"")
        if val:
            args[match.group("name")] = val
    return args


def _dockerfile_images_and_fetch(path: Path) -> tuple[set[str], bool]:
    text = path.read_text(encoding="utf-8", errors="replace")
    args = _dockerfile_args(text)
    images: set[str] = set()
    stages: set[str] = set()
    for match in _FROM_RE.finditer(text):
        raw_img = match.group("image")
        if raw_img.lower() not in stages:
            repo = _normalize_image_repo(_expand_dockerfile_args(raw_img, args))
            if repo:
                images.add(repo)
        if stage := match.group("stage"):
            stages.add(stage.lower())
    return images, bool(_UPSTREAM_FETCH_RE.search(text))


def _compose_images(path: Path) -> set[str]:
    try:
        doc = yaml.safe_load(path.read_text(encoding="utf-8", errors="replace")) or {}
    except (OSError, yaml.YAMLError):
        return set()
    services = doc.get("services") if isinstance(doc, Mapping) else None
    if not isinstance(services, Mapping):
        return set()
    repos = (
        _normalize_image_repo(svc["image"])
        for svc in services.values()
        if isinstance(svc, Mapping) and isinstance(svc.get("image"), str)
    )
    return {r for r in repos if r}


def _scan_one_env_file(path: Path) -> tuple[set[str], bool]:
    if path.name == "Dockerfile" or path.name.startswith("Dockerfile."):
        return _dockerfile_images_and_fetch(path)
    if _COMPOSE_RE.match(path.name):
        return _compose_images(path), False
    return set(), False


def _scan_env_images_and_fetch(roots: list[Path]) -> tuple[set[str], bool]:
    images: set[str] = set()
    has_fetch = False
    for root in roots:
        for path in _files(root):
            imgs, fetched = _scan_one_env_file(path)
            images.update(imgs)
            has_fetch = has_fetch or fetched
    return images, has_fetch


def _is_env_source_file(rel: str, path: Path) -> bool:
    if rel == "setup.sh" or path.name == "Dockerfile" or path.name.startswith("Dockerfile."):
        return False
    if _COMPOSE_RE.match(path.name):
        return False
    return path.suffix.lower() in _SOURCE_EXTS


def _count_env_source(roots: list[Path]) -> tuple[int, int]:
    seen: set[str] = set()
    file_count = 0
    loc = 0
    for root in roots:
        for path in _files(root):
            rel = path.relative_to(root).as_posix()
            if rel in seen or not _is_env_source_file(rel, path):
                continue
            seen.add(rel)
            file_count += 1
            loc += sum(
                1
                for line in path.read_text(encoding="utf-8", errors="replace").splitlines()
                if line.strip()
            )
    return file_count, loc


def anti_scaffold_reason(prior_task: Path, env: Path | None = None) -> str:
    """Return a refusal reason if the environment is a tiny synthetic wrapper, else ``""``."""
    roots = _scaffold_roots(prior_task, env)
    if not roots:
        return (
            "cannot deepen task without an environment/ directory "
            "(fairness 'fix' is still allowed)"
        )
    images, has_fetch = _scan_env_images_and_fetch(roots)
    if has_fetch or any(img not in _GENERIC_BASE_IMAGES for img in images):
        return ""
    file_count, loc = _count_env_source(roots)
    if file_count >= MIN_DEEPEN_SOURCE_FILES or loc >= MIN_DEEPEN_SOURCE_LOC:
        return ""
    images_note = ", ".join(sorted(images)) or "none"
    return (
        f"cannot deepen tiny synthetic wrapper: generic base image(s) only ({images_note}), "
        f"no upstream source fetch, and only {file_count} source file(s) / {loc} LOC under "
        f"environment/ (need >= {MIN_DEEPEN_SOURCE_FILES} files or >= {MIN_DEEPEN_SOURCE_LOC} "
        "LOC, an upstream image, or an upstream repo/archive fetch; fairness 'fix' repair is "
        "still allowed)"
    )


def is_scaffold_environment(prior_task: Path, env: Path | None = None) -> bool:
    """Return True when the environment looks like a tiny synthetic wrapper."""
    return bool(anti_scaffold_reason(prior_task, env))
