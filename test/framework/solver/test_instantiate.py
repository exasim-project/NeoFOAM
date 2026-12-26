# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""``SolverSpec.instantiate``: ``argv[0]`` is a program name; ``on_instantiate`` is called first."""

import importlib
from typing import Any, Optional

import pytest

from neofoam.framework.solver import Solver

SPEC_MODULE: Any = importlib.import_module("neofoam.framework.solver.spec")


def test_empty_argv_gets_a_program_name() -> None:
    # pyf.argList([]) segfaults; run() without arguments must not reach it with [].
    assert Solver("emptyArgv").instantiate().argv == ["neofoam"]
    assert Solver("emptyArgv").instantiate(argv=[]).argv == ["neofoam"]


def test_given_argv_is_kept() -> None:
    assert Solver("givenArgv").instantiate(argv=["prog", "-case", "x"]).argv == [
        "prog",
        "-case",
        "x",
    ]


@pytest.mark.parametrize(
    ("argv", "expected_argv"),
    [
        pytest.param(["prog", "-case", "x"], ["prog", "-case", "x"], id="given"),
        pytest.param(None, ["neofoam"], id="empty"),
    ],
)
def test_instantiate_calls_on_instantiate_with_the_argv_before_the_runtime_exists(
    monkeypatch: pytest.MonkeyPatch, argv: Optional[list[str]], expected_argv: list[str]
) -> None:
    spec = Solver("onInstantiate")
    events: list[Any] = []
    spec.on_instantiate = lambda argv: events.append(("on_instantiate", argv))
    runtime = SPEC_MODULE.SolverRuntime

    def recorded_runtime(**kwargs: Any) -> Any:
        events.append("runtime")
        return runtime(**kwargs)

    monkeypatch.setattr(SPEC_MODULE, "SolverRuntime", recorded_runtime)

    spec.instantiate(argv=argv)

    assert events == [("on_instantiate", expected_argv), "runtime"]
