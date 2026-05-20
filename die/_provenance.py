"""Collect provenance metadata for experiment reproducibility.

Internal helper.  The only public surface that uses this is
:meth:`die.types.ExperimentResult.save`, which embeds the output as
``provenance.json``.  External code should not import from this module
directly — the dict shape is considered an internal contract and may
evolve in lockstep with the consuming serializer.
"""

import platform
import subprocess
import sys
from datetime import datetime, timezone


def collect_provenance() -> dict:
    """Return a dict describing the current run's reproducibility metadata.

    Keys always present:
        ``timestamp``       ISO 8601 UTC timestamp of collection.
        ``die_version``     Installed ``die`` package version, or ``"unknown"``.
        ``python_version``  Full ``sys.version`` string.
        ``platform``        ``platform.platform()`` output.
        ``git_commit``      Current commit SHA, or ``None`` if not in a repo.
        ``git_dirty``       ``True`` if working tree has uncommitted changes,
                            ``False`` if clean, ``None`` if undetermined.

    Git information is collected via subprocess and silently degrades to
    ``None`` when git is unavailable, the call times out, or the working
    directory is not a git repository.
    """
    prov: dict = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "die_version": _get_version(),
        "python_version": sys.version,
        "platform": platform.platform(),
        "git_commit": None,
        "git_dirty": None,
    }
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=5,
        )
        if result.returncode == 0:
            prov["git_commit"] = result.stdout.strip()
        result = subprocess.run(
            ["git", "status", "--porcelain"],
            capture_output=True, text=True, timeout=5,
        )
        if result.returncode == 0:
            prov["git_dirty"] = len(result.stdout.strip()) > 0
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        # git not installed, hung, or otherwise unreachable — leave None.
        pass
    return prov


def _get_version() -> str:
    """Return the installed ``die`` package version, or ``"unknown"``."""
    try:
        from die import __version__
        return __version__
    except ImportError:
        return "unknown"
