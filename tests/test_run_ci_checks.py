"""tools/run_ci_checks.py must run what CI runs, or it gives false confidence."""

from __future__ import annotations

import re
import sys
from pathlib import Path

from tools.run_ci_checks import CHECKS, command_line

WORKFLOW = Path(__file__).resolve().parent.parent / ".github" / "workflows" / "ci.yml"


def _ci_steps() -> list[tuple[str, str]]:
    """``(name, run)`` for every step of ci.yml that has both, in order."""
    text = WORKFLOW.read_text(encoding="utf-8")
    return re.findall(r"- name: (.+)\n\s+run: (.+)", text)


def test_the_script_runs_every_ci_step_after_the_install_in_order() -> None:
    steps = _ci_steps()
    assert steps[0][0] == "Install", "ci.yml no longer starts with the install step"

    assert list(CHECKS) == steps[1:]


def test_each_check_runs_under_this_interpreter() -> None:
    assert command_line('pytest -m "not inference and not webots"') == [
        sys.executable,
        "-m",
        "pytest",
        "-m",
        "not inference and not webots",
    ]
    assert command_line("sphinx-build -b html docs out")[:3] == [sys.executable, "-m", "sphinx"]
