# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Unit tests for :mod:`neofoam.tooling.casebuild.workflow`: ``.over``, ``&``, ``>>``, contracts.

Workflows are plain data: no template or table is read, so the paths name nothing on
disk. The final functions are defined here at module level, as a study module
defines them; none is called.
"""

from pathlib import Path
from typing import Annotated

import pytest

from neofoam.tooling.casebuild import block_mesh, configs, from_template, param, patch, run, take
from neofoam.tooling.casebuild.workflow import Chain, Final, Out, Runs, contract
from neofoam.tools.block_mesh import BlockMeshDictConfig


def _final(runs: Annotated[Runs, "x"]) -> None:
    """A final function."""


def compare(
    runs: Annotated[Runs, "centreline.csv"], plot: Annotated[Path, Out("plots/compare.png")]
) -> None:
    """Read every run's centreline, write a plot."""


def unfed(plot: Annotated[Path, Out("p.png")]) -> None:
    """Read no runs."""


def untyped(runs: Annotated[Runs, "centreline.csv"], limit: int) -> None:
    """Take a parameter neither Runs nor Out."""


def positional(runs: Annotated[Runs, "centreline.csv"], /) -> None:
    """Take the runs by position only."""


def test_over_names_the_workflow_after_the_table_stem() -> None:
    assert from_template("case").over("tables/hex.csv").name == "hex"


def test_over_takes_a_name_for_a_shared_table() -> None:
    assert from_template("case").over("runs.csv", name="neon").name == "neon"


def test_over_records_each_step_as_kind_and_args() -> None:
    workflow = (from_template("case") | take("constant/polyMesh", by="mesh")).over("a.csv")
    assert workflow.steps == (
        ("from_template", "case"),
        ("take", {"path": "constant/polyMesh", "by": "mesh"}),
    )


def test_over_rejects_a_step_that_records_no_arguments() -> None:
    with pytest.raises(TypeError, match="records no arguments"):
        (from_template("case") | block_mesh()).over("a.csv")


def test_over_rejects_a_patch_after_a_run_step() -> None:
    pipeline = from_template("case") | run("blockMesh") | patch("system/controlDict", {})
    with pytest.raises(ValueError, match="run steps must come last"):
        pipeline.over("a.csv")


def test_over_rejects_a_table_stem_that_is_no_identifier() -> None:
    with pytest.raises(ValueError, match="workflow name 'my-runs' must be an identifier"):
        from_template("case").over("my-runs.csv")


@pytest.mark.parametrize("column", ["end-time", "class", "id", "workflow", "path"])
def test_over_rejects_a_column_the_snakefile_or_the_runs_cannot_hold(column: str) -> None:
    with pytest.raises(ValueError, match=f"columns \\['{column}'\\] must be identifiers"):
        (from_template("case") | run("echo", param(column))).over("a.csv")


def test_columns_lists_each_column_once_in_order_of_first_use() -> None:
    workflow = (
        from_template("case")
        | take("constant/polyMesh", by="mesh")
        | patch("system/controlDict", {"endTime": param("end")})
        | run("echo", param("end"), param("n"))
    ).over("a.csv")
    assert workflow.columns() == ["mesh", "end", "n"]


def test_logs_number_a_program_from_its_second_use() -> None:
    workflow = (
        from_template("case")
        | run("python", "a.py")
        | run("/usr/bin/python", "b.py")
        | run(param("solver"))
        | run("echo", log="log.mine")
    ).over("a.csv")
    assert workflow.logs() == ["log.python", "log.python.2", "log.solver", "log.mine"]


def test_columns_ignore_a_dict_entry_named_param() -> None:
    workflow = (from_template("case") | patch("system/settings", {"sub": {"param": "x"}})).over(
        "a.csv"
    )
    assert workflow.columns() == []


@pytest.mark.parametrize(
    "step",
    [
        patch("/etc/settings", {"a": 1}),
        patch("../settings", {"a": 1}),
        take("/mesh", by="mesh"),
    ],
    ids=["absolute patch", "parent patch", "absolute take"],
)
def test_over_rejects_a_path_outside_the_run(step: object) -> None:
    with pytest.raises(ValueError, match="must stay inside the run"):
        (from_template("case") | step).over("a.csv")  # type: ignore[operator]


@pytest.mark.parametrize(
    "step",
    [
        patch("constant/polyMesh/boundary", {"a": 1}),
        configs({BlockMeshDictConfig: {}}),
    ],
    ids=["patch under the taken folder", "configs of the taken file"],
)
def test_over_rejects_setting_up_a_taken_path(step: object) -> None:
    taken = (
        from_template("case")
        | take("constant/polyMesh/", by="mesh")
        | take("system/blockMeshDict", by="mesh")
        | step  # type: ignore[operator]
    )
    with pytest.raises(ValueError, match="is taken: patch it upstream"):
        taken.over("a.csv")


def test_chain_puts_bracketed_workflows_into_one_stage() -> None:
    a, b, c = (from_template("case").over(f"{n}.csv") for n in "abc")
    assert (a & b) >> c >> _final == Chain(stages=((a, b), (c,)), final=contract(_final))


def test_chain_without_brackets_raises_as_shift_binds_tighter_than_and() -> None:
    a, b, c = (from_template("case").over(f"{n}.csv") for n in "abc")
    with pytest.raises(TypeError, match="bracket"):
        a & b >> c


def test_chain_rejects_a_stage_after_the_final_function() -> None:
    a, b = (from_template("case").over(f"{n}.csv") for n in "ab")
    with pytest.raises(
        TypeError, match="nothing can follow the final function test_workflow:_final"
    ):
        a >> _final >> b


def test_contract_reads_the_runs_file_and_outputs_from_the_annotations() -> None:
    assert contract(compare) == Final(
        "test_workflow:compare", {"runs": "centreline.csv"}, {"plot": "plots/compare.png"}
    )


@pytest.mark.parametrize(
    ("function", "message"),
    [
        (unfed, r"unfed needs a parameter Annotated\[Runs, 'file'\]"),
        (untyped, "untyped: make 'limit' a named parameter"),
        (positional, "positional: make 'runs' a named parameter"),
        (lambda runs: None, "must be a module-level def"),
    ],
    ids=["no Runs", "no annotation", "positional only", "lambda"],
)
def test_contract_rejects_a_function_it_cannot_export(function: object, message: str) -> None:
    with pytest.raises(TypeError, match=message):
        contract(function)  # type: ignore[arg-type]
