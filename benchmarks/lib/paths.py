"""Path resolution and runtime directory helpers for Star Hunters benchmarks."""

from __future__ import annotations

import os
import shutil
import subprocess
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BENCH_DIR / "results"
RESULTS_HISTORY_DIR = RESULTS_DIR / "history"
DATA_DIR = BENCH_DIR / "data"
DEFAULT_BACKEND_DIR = BENCH_DIR.parent / "backend"


def ensure_runtime_dirs() -> None:
    """Create the git-ignored results/ and data/ directories if absent."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_HISTORY_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)


def utc_timestamp_slug() -> str:
    """Return a filesystem-safe UTC timestamp slug (``YYYYMMDD_HHMMSS``)."""
    return datetime.now(UTC).strftime("%Y%m%d_%H%M%S")


def utc_iso_now() -> str:
    """Return an ISO-8601 UTC timestamp string."""
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def get_git_commit_short(repo_dir: Path | None = None) -> str:
    """Return the short git HEAD hash for *repo_dir*, or ``'unknown'``."""
    target = repo_dir or BENCH_DIR.parent
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=target,
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
        return proc.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def archive_dated_results(
    files: Sequence[Path],
    stamp: str | None = None,
    history_dir: Path | None = None,
) -> Path:
    """Copy *files* into ``results/history/<YYYYMMDD_HHMMSS>/`` for historical tracking."""
    target_dir = (history_dir or RESULTS_HISTORY_DIR) / (stamp or utc_timestamp_slug())
    target_dir.mkdir(parents=True, exist_ok=True)
    for src in files:
        if src.is_file():
            shutil.copy2(src, target_dir / src.name)
    return target_dir


def resolve_backend_dir(backend_dir: Path | str | None = None) -> Path:
    """Resolve the Star Hunters backend directory under test.

    Resolution order:
    1. Explicit ``--backend-dir`` CLI argument.
    2. ``STAR_HUNTERS_BACKEND_DIR`` environment variable.
    3. Repository-local ``BENCH_DIR.parent / "backend"``.
    """
    raw = backend_dir or os.environ.get("STAR_HUNTERS_BACKEND_DIR")
    candidate = Path(raw).expanduser().resolve() if raw else DEFAULT_BACKEND_DIR
    if not (candidate / "app").is_dir():
        raise FileNotFoundError(
            f"Backend directory '{candidate}' does not contain an 'app/' package."
        )
    return candidate
