"""Safe, hashed output writer for harness-owned run directories.

The harness owns a run directory containing ``metrics.csv``, ``plots/``,
``sidecars/`` and a ``manifest.json`` mapping every generated relative path to
its SHA-256 hash. This module writes that directory safely:

- Before writing, the files recorded in the previous manifest are deleted, but
  each recorded entry is first validated LEXICALLY (must be relative, contain no
  ``..``, not be absolute) and resolved to stay under the run root; symlinks and
  symlink-escapes are never followed. User files not in the manifest are kept.
- New files are written into a temporary sibling directory and then moved into
  place, so a crash mid-write cannot leave a half-written run claiming a
  manifest. The manifest is written last.
- Every generated file is recorded with its content hash.

There is no capability/authority system here: the runner is the only caller and
correctness is checked by ``validate_run`` and end-to-end tests.

Hidden-state access: none; it only reads/writes files under the run directory.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import Callable, Mapping

_MANIFEST_NAME = "manifest.json"


class UnsafePathError(ValueError):
    """Raised when a path is absolute, escapes the run dir, or is non-regular."""


def safe_path_component(name: str, *, what: str) -> str:
    """Validate that ``name`` is a safe single path component.

    A safe component is a non-empty plain string that is not ``.`` or ``..``,
    contains no path separators, and no NUL. Domain ids and run ids must satisfy
    this so a domain cannot inject ``../`` traversal through its identifiers.
    """

    if type(name) is not str or not name:
        raise UnsafePathError(f"{what} must be a non-empty string.")
    if name in (".", ".."):
        raise UnsafePathError(f"{what} must not be '.' or '..': {name!r}.")
    if "/" in name or "\\" in name or "\x00" in name:
        raise UnsafePathError(f"{what} must be a single safe path component: {name!r}.")
    if os.path.isabs(name):
        raise UnsafePathError(f"{what} must not be absolute: {name!r}.")
    return name


def resolve_run_dir(output_root: str | Path, domain_id: str, run_id: str) -> Path:
    """Resolve ``output_root/domain_id/run_id`` with containment + safe ids."""

    safe_path_component(domain_id, what="domain_id")
    safe_path_component(run_id, what="run_id")
    root = Path(output_root).resolve()
    run_dir = (root / domain_id / run_id).resolve()
    if root not in run_dir.parents and run_dir != root:
        raise UnsafePathError(f"resolved run dir {run_dir} escapes output root {root}.")
    return run_dir


def hash_file(path: str | Path) -> str:
    """Return the SHA-256 hex digest of a file's bytes."""

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_manifest(run_dir: str | Path) -> Mapping[str, str]:
    """Read the hashed manifest mapping (empty if none exists)."""

    manifest_path = Path(run_dir) / _MANIFEST_NAME
    if not manifest_path.exists():
        return {}
    data = json.loads(manifest_path.read_text())
    files = data.get("files", {})
    if not isinstance(files, dict):
        raise ValueError("manifest 'files' must be a mapping of path -> hash.")
    return dict(files)


def write_run_directory(run_dir: str | Path, build: Callable[[Path], None]) -> Mapping[str, str]:
    """Build a run directory safely and return a hashed manifest mapping.

    ``build(staging_dir)`` writes all generated files (metrics.csv, plots/,
    sidecars/) into a fresh staging directory. This function then:

    1. cleans the files listed in any prior manifest of ``run_dir`` (lexically
       validated, symlink-safe), preserving unmanaged user files;
    2. moves the staged files into ``run_dir``;
    3. hashes every generated file and writes ``manifest.json`` last.

    Returns an ordered mapping ``relative_path -> sha256`` (excluding the
    manifest itself). Raises UnsafePathError if the build produced an unsafe or
    symlinked path.
    """

    directory = Path(run_dir)
    directory.mkdir(parents=True, exist_ok=True)

    staging = directory.parent / (directory.name + ".staging")
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    try:
        build(staging)
        generated = _collect_generated(staging)
        _clean_previous(directory)
        manifest: dict[str, str] = {}
        for rel in generated:
            source = staging / rel
            target = directory / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            os.replace(source, target)
            manifest[rel] = hash_file(target)
    finally:
        if staging.exists():
            shutil.rmtree(staging)

    ordered = {rel: manifest[rel] for rel in sorted(manifest)}
    (directory / _MANIFEST_NAME).write_text(json.dumps({"files": ordered}, indent=2, sort_keys=True))
    return ordered


def verify_manifest_on_disk(run_dir: str | Path, manifest: Mapping[str, str]) -> None:
    """Verify that on-disk artifacts exactly match a hashed manifest.

    Checks the on-disk manifest.json equals ``manifest``; every listed file
    exists, is a regular non-symlink file inside the run directory, and hashes to
    the recorded value; and no extra harness-shaped file (metrics.csv, or a file
    under plots/ or sidecars/) exists outside the manifest.
    """

    directory = Path(run_dir)
    on_disk_manifest = read_manifest(directory)
    if dict(on_disk_manifest) != dict(manifest):
        raise ValueError("on-disk manifest.json does not equal the expected manifest.")

    for rel, expected_hash in manifest.items():
        target = directory / rel
        if target.is_symlink():
            raise ValueError(f"manifested artifact is a symlink: {rel!r}.")
        if not target.is_file():
            raise ValueError(f"manifested artifact missing or not a regular file: {rel!r}.")
        resolved = target.resolve()
        if directory.resolve() not in resolved.parents:
            raise ValueError(f"manifested artifact escapes the run directory: {rel!r}.")
        if hash_file(target) != expected_hash:
            raise ValueError(f"manifested artifact hash mismatch (tampered): {rel!r}.")

    manifested = set(manifest)
    for rel in _all_files(directory):
        if rel in manifested:
            continue
        parts = Path(rel).parts
        top = parts[0]
        if top in ("plots", "sidecars") or (len(parts) == 1 and rel == "metrics.csv"):
            raise ValueError(f"unexpected harness artifact not in manifest (possible tamper): {rel!r}.")


def _collect_generated(staging: Path) -> tuple[str, ...]:
    """List staged generated files, rejecting unsafe/symlinked paths."""

    files: list[str] = []
    for path in sorted(staging.rglob("*")):
        if path.is_dir():
            if path.is_symlink():
                raise UnsafePathError(f"generated path traverses a symlink: {path}")
            continue
        rel = path.relative_to(staging)
        _validate_relative(rel)
        if path.is_symlink():
            raise UnsafePathError(f"generated artifact must not be a symlink: {rel}")
        if not path.is_file():
            raise UnsafePathError(f"generated artifact must be a regular file: {rel}")
        files.append(str(rel))
    return tuple(files)


def _validate_relative(rel: Path) -> None:
    """Reject absolute paths and '..' components in a generated relative path."""

    if rel.is_absolute():
        raise UnsafePathError(f"generated path must be relative: {rel}")
    if any(part == ".." for part in rel.parts):
        raise UnsafePathError(f"generated path must not contain '..': {rel}")


def _clean_previous(directory: Path) -> None:
    """Delete exactly the files recorded in the prior manifest (symlink-safe)."""

    manifest_path = directory / _MANIFEST_NAME
    if not manifest_path.exists():
        return
    try:
        recorded = json.loads(manifest_path.read_text()).get("files", {})
        paths = list(recorded) if isinstance(recorded, dict) else []
    except (json.JSONDecodeError, OSError):
        paths = []
    for relative in paths:
        # Lexical validation before touching disk: relative, no '..', not absolute.
        rel = Path(relative)
        if rel.is_absolute() or any(part == ".." for part in rel.parts):
            continue
        target = directory / rel
        try:
            target.relative_to(directory)
        except ValueError:
            continue
        # Never follow a symlink (nor any symlinked parent) out of the run root.
        if target.is_symlink() or _has_symlink_parent(target, directory):
            continue
        if target.is_file():
            target.unlink()
    manifest_path.unlink()
    _remove_empty_subdirs(directory)


def _has_symlink_parent(target: Path, root: Path) -> bool:
    """Return whether any intermediate directory up to root is a symlink."""

    probe = target.parent
    root = root.resolve()
    while probe != probe.parent and probe.resolve() != root:
        if probe.is_symlink():
            return True
        probe = probe.parent
    return False


def _remove_empty_subdirs(directory: Path) -> None:
    """Remove now-empty subdirectories left after manifest cleanup."""

    for path in sorted((p for p in directory.rglob("*") if p.is_dir()), reverse=True):
        if not path.is_symlink() and not any(path.iterdir()):
            path.rmdir()


def _all_files(directory: Path) -> tuple[str, ...]:
    """List all files under the run directory except the manifest itself."""

    files = [
        str(path.relative_to(directory))
        for path in sorted(directory.rglob("*"))
        if path.is_file() and path.name != _MANIFEST_NAME
    ]
    return tuple(files)
