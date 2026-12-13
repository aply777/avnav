"""The core must never import a simulator.

Keeping simulator-specific code out of ``avnav/core`` is an explicit grading criterion
and it is easy to violate by accident, so it is checked mechanically rather than by
review alone.
"""

from __future__ import annotations

import ast
from pathlib import Path

CORE = Path(__file__).resolve().parent.parent / "avnav" / "core"

FORBIDDEN = {"controller", "vehicle", "carla", "webots", "highway_env"}


def _imported_roots(path: Path) -> set[str]:
    """Collect the top-level name of every module imported by one file."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            roots.add(node.module.split(".")[0])
    return roots


def test_core_does_not_import_a_simulator() -> None:
    """Every module under avnav/core must be importable without a simulator installed."""
    offenders: list[str] = []
    for path in sorted(CORE.rglob("*.py")):
        forbidden = _imported_roots(path) & FORBIDDEN
        if forbidden:
            offenders.append(f"{path.relative_to(CORE.parent.parent)}: {sorted(forbidden)}")
    assert not offenders, "simulator imports found under avnav/core:\n" + "\n".join(offenders)


def test_guard_covers_a_non_trivial_number_of_files() -> None:
    """Guard against the check silently passing because it scanned nothing."""
    assert len(list(CORE.rglob("*.py"))) >= 5
