# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Spec for actions: ``actions:`` entries in system/postProcess.yaml.

NeoFOAM ships no action type, so this module registers its own: ``recorder``
appends what it was called with to :data:`CALLS` (a module global, because the
runner executes a private copy of every entry). The model is driven as in
``test_model.py`` — LOAD a case, BUILD, call the operation with a real Context
and LoopState — so no OpenFOAM and no renderer are needed. The cases are built
with casebuild: the two-cadence ``cases/cadence`` with ``actions:`` patched in,
or an empty case with only an ``actions:`` declaration; ``cases/action_script``
stays on disk because it is the documented case script.

A default install registers no action type at all, a state the module's own
``recorder`` hides; the ``no_action_types`` fixture restores it for one test.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterator, Literal, cast

import pytest

from neofoam.algorithms.solution_loop.loop_state import LoopState
from neofoam.core.plugin_system import PluginSystem
from neofoam.framework.context import Context
from neofoam.postprocess.actions import Action, ActionRunner
from neofoam.postprocess.model import actions, build, postProcess
from neofoam.postprocess.table import tables_for_case
from neofoam.tooling.casebuild import Pipeline, empty, from_template, patch, write

CASES = Path(__file__).parent / "cases"

#: ``(entry, label, step index)`` per ``recorder`` call; ``(entry, "finalize", -1)`` at the end.
CALLS: list[tuple[str, str, int]] = []

EVERY_STEP = {"name": "every_step_view", "type": "recorder"}
EVERY_SECOND_STEP = {
    "name": "every_second_step_view",
    "type": "recorder",
    "write_control": {"write_control_type": "timeStep", "interval": 2},
    "label": "coarse",
}

#: Two tables on two cadences, no action.
CADENCE = from_template(CASES / "cadence")
#: The documented case script: it registers ``printTime`` and declares one such action.
ACTION_SCRIPT = from_template(CASES / "action_script")

#: ``CADENCE`` with two ``recorder`` actions on two cadences.
WITH_ACTIONS = CADENCE | patch("system/postProcess.yaml", actions=[EVERY_STEP, EVERY_SECOND_STEP])


def _only_actions(*entries: dict[str, Any]) -> Pipeline:
    """An empty case whose postProcess.yaml declares only *entries* as actions."""
    return empty() | write("system/postProcess.yaml", {"actions": list(entries)})


UNKNOWN_ACTION = _only_actions({"name": "view", "type": "noSuchRenderer"})
DUPLICATE_ACTION = _only_actions(
    {"name": "view", "type": "recorder"}, {"name": "view", "type": "recorder"}
)
FAILING_FINALIZE = _only_actions(
    {"name": "first", "type": "recorder", "fail_finalize": True},
    {"name": "second", "type": "recorder", "fail_finalize": True},
)


@Action.register
class Recorder(Action):
    """An action that appends each call to :data:`CALLS`; ``fail_finalize`` raises after it."""

    type: Literal["recorder"] = "recorder"
    label: str = ""
    fail_finalize: bool = False

    def execute(self, ctx: Context) -> None:
        CALLS.append((self.name, self.label, ctx.time.index))

    def finalize(self) -> None:
        CALLS.append((self.name, "finalize", -1))
        if self.fail_finalize:
            raise RuntimeError(f"{self.name} failed to finalize")


@pytest.fixture(autouse=True)
def _no_calls() -> None:
    """Every test starts with no recorded call."""
    CALLS.clear()


@pytest.fixture
def no_action_types() -> Iterator[None]:
    """The ``Action`` family as a default install has it, with no type; restored afterwards."""
    registry = PluginSystem.get_registered("Action")
    assert registry is not None
    installed = list(registry.plugin_registry)
    for plugin_cls in installed:
        PluginSystem.remove_plugin_model("Action", plugin_cls)
    yield
    for plugin_cls in list(registry.plugin_registry):
        PluginSystem.remove_plugin_model("Action", plugin_cls)
    for plugin_cls in installed:
        Action.register(plugin_cls)


def _case(tmp_path: Path, case: Pipeline) -> Path:
    """*case* built under ``tmp_path``."""
    return case.build_at(tmp_path / "case").path


def _runner(tmp_path: Path, case: Pipeline) -> ActionRunner:
    """The ActionRunner that BUILD makes for *case*."""
    steps = build(tables_for_case(_case(tmp_path, case)))
    return cast(ActionRunner, steps[1].initializer({}))


def _ctx(runner: ActionRunner, index: int) -> Context:
    """A Context at step ``index`` (time step 0.1) holding ``runner``."""
    return Context(
        fields={},
        models={"actions": runner},
        time=LoopState(value=0.1 * index, delta_t=0.1, end_time=1.0, index=index),
    )


@pytest.mark.parametrize(
    ("case", "expected"),
    [
        (CADENCE, ["post_process"]),
        (WITH_ACTIONS, ["post_process", "actions"]),
    ],
    ids=["no_entries", "declared_entries"],
)
def test_the_actions_operation_follows_post_process_only_when_declared(
    tmp_path: Path, case: Pipeline, expected: list[str]
) -> None:
    runtime = postProcess.instantiate(case_dir=_case(tmp_path, case))

    operations = runtime.operations

    assert [op.operation_name for op in operations] == expected


def test_a_case_without_actions_builds_no_action_runner(tmp_path: Path) -> None:
    steps = build(tables_for_case(_case(tmp_path, CADENCE)))

    assert [step.name for step in steps] == ["models.post_processor"]


def test_declared_actions_build_the_action_runner(tmp_path: Path) -> None:
    steps = build(tables_for_case(_case(tmp_path, WITH_ACTIONS)))

    assert [step.name for step in steps] == ["models.post_processor", "models.actions"]
    assert isinstance(steps[1].initializer({}), ActionRunner)


def test_each_action_runs_on_its_own_write_steps(tmp_path: Path) -> None:
    runner = _runner(tmp_path, WITH_ACTIONS)

    for index in range(3):
        actions(None, _ctx(runner, index))

    assert CALLS == [
        ("every_step_view", "", 0),
        ("every_second_step_view", "coarse", 0),
        ("every_step_view", "", 1),
        ("every_step_view", "", 2),
        ("every_second_step_view", "coarse", 2),
    ]


@pytest.mark.parametrize(
    ("case", "message"),
    [
        (UNKNOWN_ACTION, r"action 'view'.*registered action types: \[.*'recorder'"),
        (DUPLICATE_ACTION, "duplicate action entries"),
    ],
    ids=["unknown_type", "duplicate_name"],
)
def test_an_invalid_action_declaration_is_refused(
    tmp_path: Path, case: Pipeline, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        tables_for_case(_case(tmp_path, case))


def test_the_runner_finalizes_every_entry(tmp_path: Path) -> None:
    runner = _runner(tmp_path, WITH_ACTIONS)

    runner.finalize()

    assert CALLS == [
        ("every_step_view", "finalize", -1),
        ("every_second_step_view", "finalize", -1),
    ]


@pytest.mark.usefixtures("no_action_types")
def test_an_unknown_action_type_is_refused_when_no_type_is_registered(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=r"action 'view'.*registered action types: \[\]"):
        tables_for_case(_case(tmp_path, UNKNOWN_ACTION))


@pytest.mark.usefixtures("no_action_types")
def test_the_documented_case_script_registers_its_action_type(tmp_path: Path) -> None:
    tables = tables_for_case(_case(tmp_path, ACTION_SCRIPT))

    assert [type(entry.plugin).__name__ for entry in tables.actions] == ["PrintTime"]


@pytest.mark.usefixtures("no_action_types")
def test_a_case_script_defining_the_only_action_type_loads_again(tmp_path: Path) -> None:
    case_dir = _case(tmp_path, ACTION_SCRIPT)
    tables_for_case(case_dir)

    tables = tables_for_case(case_dir)

    assert [type(entry.plugin).__name__ for entry in tables.actions] == ["PrintTime"]


def test_the_runner_finalizes_every_entry_then_raises_the_first_error(tmp_path: Path) -> None:
    runner = _runner(tmp_path, FAILING_FINALIZE)

    with pytest.raises(RuntimeError, match="first failed"):
        runner.finalize()

    assert CALLS == [("first", "finalize", -1), ("second", "finalize", -1)]
