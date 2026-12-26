# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

# NB: no ``from __future__ import annotations`` — the dependency resolver matches
# ``param.annotation is Context``.

"""A runtime solves one region: its context, case files and ``Depends`` cache are its own.

``shared`` records a cached ``Depends`` (the context's region); the regions run
one after the other, each on its own thread, so a cache on the spec would hand
the second region the first one's value. ``cases/regions`` holds a different
increment per region and at the single-region path, so a wrong file shows.
``finalizing`` holds a :class:`Finalizer`, a model without ``finalize()`` and one
with a ``finalize`` that is no :class:`Finalizer` (as NeoN's ``Kokkos::finalize``).
"""

import threading
from typing import Annotated, Any, Optional

import pytest

from framework.solver.region_counter import counter
from neofoam.framework.context import Context
from neofoam.framework.initialization.depends import Depends
from neofoam.framework.operations import Operations, StepBuilder
from neofoam.framework.solver import Solver
from neofoam.framework.solver.runtime import Finalizer


def region_of(ctx: Context) -> Any:
    return ctx.region


shared = Solver("shared_by_regions")


@shared.initializer
def _initialize(self: Any) -> Context:
    return Context(fields={}, models={"seen": []})


@shared.execution_graph_step
def _execution_graph(self: Any, ctx: Context) -> tuple[StepBuilder, Operations]:
    builder = StepBuilder()
    builder.step(self.operations["record"])
    return builder, Operations()


@shared.operation()
def record(self: Any, ctx: Context, region: Annotated[Any, Depends(region_of)]) -> None:
    ctx.models["seen"].append(region)


def _run(region: str, contexts: dict[str, Context]) -> None:
    runtime = shared.instantiate(region=region)
    ctx = runtime.initialize()
    runtime.resolve_operations(ctx).run(ctx)
    contexts[region] = ctx


def test_two_regions_of_one_solver_spec_resolve_their_own_cached_dependency() -> None:
    contexts: dict[str, Context] = {}
    for region in ("left", "right"):
        thread = threading.Thread(target=_run, args=(region, contexts))
        thread.start()
        thread.join()

    assert {region: ctx.models["seen"] for region, ctx in contexts.items()} == {
        "left": ["left"],
        "right": ["right"],
    }


@pytest.mark.parametrize(("region", "expected"), [("left", 2.0), ("right", 3.0), (None, 1.0)])
def test_runtime_region_selects_the_region_configs(region: Optional[str], expected: float) -> None:
    ctx = counter.instantiate(region=region).initialize()

    assert ctx.models["increment"] == expected


def test_runtime_initialize_hands_its_region_to_the_context() -> None:
    ctx = counter.instantiate(region="left").initialize()

    assert ctx.region == "left"


class Releasing(Finalizer):
    """A model that logs its finalize."""

    def __init__(self, log: list[str]) -> None:
        self.log = log

    def finalize(self) -> None:
        self.log.append("finalize")


class Unrelated:
    """A model with a ``finalize`` it never opted in to the runtime's call."""

    def __init__(self, log: list[str]) -> None:
        self.log = log

    def finalize(self) -> None:
        self.log.append("unrelated finalize")


finalizing = Solver("finalizing")


@finalizing.initializer
def _initialize_finalizing(self: Any) -> Context:
    log: list[str] = []
    return Context(
        fields={}, models={"log": log, "releasing": Releasing(log), "unrelated": Unrelated(log)}
    )


def test_runtime_finalize_calls_only_the_finalizers() -> None:
    runtime = finalizing.instantiate()
    ctx = runtime.initialize()

    runtime.finalize(ctx)

    assert ctx.models["log"] == ["finalize"]
