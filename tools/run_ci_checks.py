"""Run CI's checks locally, before pushing: lint, format, tests and the docs build.

This repository is private and pull requests come from forks, and GitHub does not run
workflows for a private repository's fork pull requests unless an admin allows it. So a
pull request here shows no CI checks, and a failure is first seen on ``main`` after the
merge. This script runs the same commands as ``.github/workflows/ci.yml``, in the same
order, from the repository root; ``tests/test_run_ci_checks.py`` fails if the two drift
apart. The install step is left out: run it once yourself.

    python tools/run_ci_checks.py

Each command runs through this interpreter (``python -m ruff`` and so on), so an activated
virtual environment is what gets checked, on Windows too. The exit status is 0 only when
every check passes.
"""

from __future__ import annotations

import shlex
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

CHECKS = (
    ("Lint", "ruff check ."),
    ("Format check", "ruff format --check ."),
    ("Tests", 'pytest -m "not inference and not webots"'),
    ("Docs", "sphinx-build -b html -W --keep-going docs docs/_build/html"),
)
"""CI's steps after the install, by name, as ``ci.yml`` writes their ``run`` lines."""

MODULES = {"ruff": "ruff", "pytest": "pytest", "sphinx-build": "sphinx"}
"""The module behind each command, so that it runs under this interpreter."""


def command_line(run: str) -> list[str]:
    """Return a CI ``run`` line as arguments for this interpreter's ``-m`` form."""
    program, *arguments = shlex.split(run)
    return [sys.executable, "-m", MODULES[program], *arguments]


def main() -> int:
    """Run every check, report each, and return 0 only when all of them passed."""
    results = []
    for name, run in CHECKS:
        print(f"== {name}: {run}", flush=True)
        started = time.monotonic()
        returncode = subprocess.call(command_line(run), cwd=REPO_ROOT)
        results.append((name, returncode, time.monotonic() - started))
    print()
    for name, returncode, seconds in results:
        print(f"{'PASS' if returncode == 0 else 'FAIL'}  {name} ({seconds:.0f} s)")
    passed = all(returncode == 0 for _, returncode, _ in results)
    print("\nall CI checks passed" if passed else "\nsome CI checks failed")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
