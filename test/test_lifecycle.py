# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""``neofoam.lifecycle`` runs the inits in order and the teardowns in reverse, at exit.

The teardowns run as the process exits: each case runs in a process of its own
(``_helpers.run``) and runs the exit handlers there before it returns what ran.
"""

import atexit
from pathlib import Path

from _helpers import run

from neofoam.lifecycle import register
from neofoam.tooling.casebuild import empty


def register_three() -> list[str]:
    """What runs when three entries are registered and the process exits."""
    ran: list[str] = []
    for name in ("first", "second", "third"):
        register(
            name,
            init=lambda name=name: ran.append(f"init {name}"),
            teardown=lambda name=name: ran.append(f"teardown {name}"),
        )
    atexit._run_exitfuncs()
    return ran


def test_register_runs_inits_in_order_and_teardowns_in_reverse_at_exit(tmp_path: Path) -> None:
    case = empty().build_at(tmp_path / "case")

    assert run(case, register_three) == [
        "init first",
        "init second",
        "init third",
        "teardown third",
        "teardown second",
        "teardown first",
    ]
