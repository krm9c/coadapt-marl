"""Tests for the hashed, path-checked run-directory writer.

Covers stale-artifact removal, user-file preservation, hashed manifest recording,
temp-staging safety, disk verification (tamper + unexpected artifact), and that a
prior manifest cannot delete files outside the run root via ``..`` or a symlink.
"""

import json
import os
from pathlib import Path

import pytest

from regime_recovery.experiments.output_manifest import (
    UnsafePathError,
    hash_file,
    read_manifest,
    resolve_run_dir,
    safe_path_component,
    verify_manifest_on_disk,
    write_run_directory,
)


def _build_v1(staging: Path) -> None:
    (staging / "metrics.csv").write_text("a")
    (staging / "plots").mkdir(parents=True, exist_ok=True)
    (staging / "plots" / "old.png").write_text("old")
    (staging / "sidecars").mkdir(parents=True, exist_ok=True)
    (staging / "sidecars" / "extra.csv").write_text("x")


def _build_v2(staging: Path) -> None:
    (staging / "metrics.csv").write_text("a2")
    (staging / "plots").mkdir(parents=True, exist_ok=True)
    (staging / "plots" / "new.png").write_text("new")


def test_removes_previously_written_files_on_rewrite(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    write_run_directory(run_dir, _build_v1)
    assert (run_dir / "plots" / "old.png").exists()

    write_run_directory(run_dir, _build_v2)
    assert not (run_dir / "plots" / "old.png").exists()
    assert (run_dir / "plots" / "new.png").exists()
    assert (run_dir / "metrics.csv").read_text() == "a2"


def test_does_not_delete_unmanifested_user_files(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir(parents=True)
    (run_dir / "user_notes.txt").write_text("keep me")

    write_run_directory(run_dir, _build_v1)
    write_run_directory(run_dir, _build_v1)
    assert (run_dir / "user_notes.txt").read_text() == "keep me"


def test_manifest_records_hashed_files(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    manifest = write_run_directory(run_dir, _build_v1)

    assert "metrics.csv" in manifest
    assert str(Path("plots") / "old.png") in manifest
    assert str(Path("sidecars") / "extra.csv") in manifest
    assert manifest["metrics.csv"] == hash_file(run_dir / "metrics.csv")
    assert (run_dir / "manifest.json").exists()
    assert dict(read_manifest(run_dir)) == dict(manifest)


def test_verify_detects_tamper(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    manifest = write_run_directory(run_dir, _build_v1)
    verify_manifest_on_disk(run_dir, manifest)

    (run_dir / "metrics.csv").write_text("tampered")
    with pytest.raises(ValueError, match="hash mismatch"):
        verify_manifest_on_disk(run_dir, manifest)


def test_verify_detects_unexpected_artifact(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    manifest = write_run_directory(run_dir, _build_v1)
    (run_dir / "plots" / "sneaked.png").write_text("x")
    with pytest.raises(ValueError, match="unexpected harness artifact"):
        verify_manifest_on_disk(run_dir, manifest)


def test_generated_symlink_rejected(tmp_path: Path) -> None:
    outside = tmp_path / "outside.txt"
    outside.write_text("secret")

    def build(staging: Path) -> None:
        (staging / "sidecars").mkdir(parents=True, exist_ok=True)
        (staging / "sidecars" / "link.txt").symlink_to(outside)

    with pytest.raises(UnsafePathError, match="symlink"):
        write_run_directory(tmp_path / "run", build)


# --------------------------- path safety ------------------------------------


def test_safe_path_component_rejects_traversal() -> None:
    with pytest.raises(UnsafePathError):
        safe_path_component("../escape", what="domain_id")
    with pytest.raises(UnsafePathError):
        safe_path_component("a/b", what="domain_id")
    with pytest.raises(UnsafePathError):
        safe_path_component("..", what="run_id")


def test_resolve_run_dir_containment(tmp_path: Path) -> None:
    run_dir = resolve_run_dir(tmp_path, "dom", "run")
    assert str(run_dir).startswith(str(tmp_path.resolve()))
    with pytest.raises(UnsafePathError):
        resolve_run_dir(tmp_path, "../evil", "run")


def test_prior_manifest_dotdot_entry_cannot_delete_outside_run_root(tmp_path: Path) -> None:
    """A prior manifest entry containing '..' must not delete files outside root."""

    run_dir = tmp_path / "run"
    write_run_directory(run_dir, _build_v1)
    victim = tmp_path / "victim.txt"
    victim.write_text("secret")

    manifest = run_dir / "manifest.json"
    data = json.loads(manifest.read_text())
    data["files"]["../victim.txt"] = "deadbeef"
    manifest.write_text(json.dumps(data))

    write_run_directory(run_dir, _build_v1)
    assert victim.exists()  # untouched by the traversal attempt


def test_prior_manifest_symlink_escape_cannot_delete_target(tmp_path: Path) -> None:
    """A prior manifest entry through a symlinked dir must not delete the target."""

    run_dir = tmp_path / "run"
    write_run_directory(run_dir, _build_v1)
    real = tmp_path / "realdir"
    real.mkdir()
    keep = real / "keep.txt"
    keep.write_text("keep")
    os.symlink(real, run_dir / "linkdir")

    manifest = run_dir / "manifest.json"
    data = json.loads(manifest.read_text())
    data["files"]["linkdir/keep.txt"] = "deadbeef"
    manifest.write_text(json.dumps(data))

    write_run_directory(run_dir, _build_v1)
    assert keep.exists()  # symlink escape not followed
