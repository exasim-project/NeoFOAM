# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The :class:`Sweep` object — one value that owns the parameter-sweep round-trip.

Instead of hand-wiring :func:`cross_product`, :func:`sweep_snakefile`, the
:class:`~neofoam.tooling.workflow.rules.RulePlan` resolution and the
``sweep.meta.json`` sidecar, a caller describes the sweep once and gets
:meth:`Sweep.export` / :meth:`Sweep.load` plus the derived views
(:attr:`~Sweep.rows`, :attr:`~Sweep.plan`, :attr:`~Sweep.snakefile`) off one object.
The free functions it delegates to remain importable (they are its helpers), but a
new caller only needs this class.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from neofoam.tooling.workflow.rules import (
    RulePlan,
    RuleRegistry,
    default_registry,
)
from neofoam.tooling.workflow.sweep._codegen import SweepWorkflow, sweep_snakefile
from neofoam.tooling.workflow.sweep._io import (
    LoadedSweep,
    SweepExport,
    cross_product,
    export_sweep,
    load_sweep,
)


@dataclass(frozen=True)
class Sweep:
    """A parameter sweep as a value: dimensions + solver + base case, round-trip owned.

    ``dimensions`` maps each swept axis to its named variants
    (``{axis: {variant: payload}}``); the reserved ``mesh`` axis is keyed. ``classes``
    supplies the pydantic config class per axis, used to validate variants on
    :meth:`export`. ``merge`` lays each payload over the base case's config instead
    of replacing it (partial payloads: only ``executor``, only the blocks' cells).
    ``includes`` are extra Snakemake rule files and ``targets`` extra files the
    ``all`` rule requires, so one ``snakemake`` call also runs the included
    workflow (contract: :func:`~neofoam.tooling.workflow.sweep._codegen.sweep_snakefile`).

    :meth:`export` writes the runnable workflow directory; :meth:`load` reads one back.
    :attr:`rows`, :attr:`plan` and :attr:`snakefile` are derived read-only views — the
    caller never wires the underlying free functions together.
    """

    dimensions: Mapping[str, dict[str, dict[str, Any]]]
    solver_name: str
    base_case: str | Path
    classes: Mapping[str, type[BaseModel]] = field(default_factory=dict)
    registry: RuleRegistry | None = None
    enabled: Sequence[str] | None = None
    merge: bool = False
    includes: Sequence[str | Path] = ()
    targets: Sequence[str] = ()

    def export(self, out_dir: str | Path) -> SweepExport:
        """Write the runnable workflow dir (sweep.csv, params.yaml, Snakefile, configs)."""
        return export_sweep(
            out_dir, self._workflow, dimensions=self.dimensions, classes=self.classes
        )

    @classmethod
    def load(cls, out_dir: str | Path) -> Sweep:
        """Read an exported sweep directory back into a :class:`Sweep`.

        The reconstructed sweep carries no config ``classes`` (they are not
        persisted), so it is for inspection (:attr:`rows`, :attr:`plan`,
        :attr:`snakefile`) rather than re-:meth:`export`.
        """
        loaded: LoadedSweep = load_sweep(out_dir)
        return cls(
            dimensions=loaded.dimensions,
            solver_name=loaded.solver_name,
            base_case=loaded.base_case,
            enabled=loaded.enabled,
            merge=loaded.merge,
            includes=loaded.includes,
            targets=loaded.targets,
        )

    # -- derived read-only views -------------------------------------------
    @property
    def rows(self) -> list[dict[str, str]]:
        """The cross-product rows (``sweep.csv``)."""
        return cross_product(self.dimensions)

    @property
    def plan(self) -> RulePlan:
        """The resolved rule plan."""
        return (self.registry or default_registry()).plan(self.enabled)

    @property
    def snakefile(self) -> str:
        """The generated Snakefile text (same content :meth:`export` writes)."""
        return sweep_snakefile(self._workflow, sorted(self.dimensions))

    @property
    def _workflow(self) -> SweepWorkflow:
        """The solver, base case and rule selection the generated Snakefile runs."""
        return SweepWorkflow(
            solver_name=self.solver_name,
            base_case=self.base_case,
            registry=self.registry,
            enabled=self.enabled,
            merge=self.merge,
            includes=self.includes,
            targets=self.targets,
        )
