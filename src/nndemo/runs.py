"""Run records: every learning session leaves a readable JSON file (constitution Principle V).

Records go in the ``runs/`` folder at the repository root (git-ignored). Each record holds the
settings and seed, the git commit, loss and accuracy after every epoch, the per-round summaries
shown in the demo, and the final result.
"""

from __future__ import annotations

import json
import subprocess
from datetime import datetime
from pathlib import Path

from nndemo.core.training import LearningSession


def _git_commit() -> str:
    """The current git commit hash, or ``"unknown"`` if git is unavailable."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5, check=True
        )
        return result.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def write_run_record(session: LearningSession, runs_dir: Path) -> Path:
    """Write ``runs/<YYYYMMDD-HHMMSS>-learning-session.json`` and return its path.

    Args:
        session: A finished learning session.
        runs_dir: Folder to write into; created if missing.

    Returns:
        Path of the file written.
    """
    now = datetime.now()
    record = {
        "created_at": now.isoformat(timespec="seconds"),
        "git_commit": _git_commit(),
        "config": session.config.to_dict(),
        "rounds": [
            {"round": s.round, "updates": s.updates, "loss": s.loss, "accuracy": s.accuracy}
            for s in session.snapshots
        ],
        "epochs": session.epoch_history,
        "final": {"loss": session.final.loss, "accuracy": session.final.accuracy},
    }
    runs_dir = Path(runs_dir)
    runs_dir.mkdir(parents=True, exist_ok=True)
    path = runs_dir / f"{now:%Y%m%d-%H%M%S}-learning-session.json"
    path.write_text(json.dumps(record, indent=2))
    return path
