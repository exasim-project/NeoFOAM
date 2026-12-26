# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""One ``correct`` step of a case's turbulence closure, on each backend.

A test runs two of these functions on one case and compares the fields they return::

    neon = run(case, correct_neon)
    openfoam = run(case, correct_openfoam)

    assert_same_fields(neon, openfoam, rel=1e-8, peak=1e-10)
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Optional

import neon._neon as nn
import numpy as np
import pybFoam as pyf
import pytest
from pybFoam.turbulence import singlePhaseTransportModel

from neofoam import neofoam_bindings as nfb
from neofoam.framework.context import Context
from neofoam.turbulence.config import TurbulencePropertiesConfig
from neofoam.turbulence.fallback import OpenFOAMTurbulenceModel
from neofoam.turbulence.selection import select_turbulence_model

#: The time step both backends advance (the case's ``controlDict`` ``deltaT``).
DELTA_T = 5.0e-5


@dataclass(frozen=True)
class Closure:
    """The cell values of a closure's fields; ``None`` for a field the model does not have."""

    nut: np.ndarray
    k: Optional[np.ndarray]
    epsilon: Optional[np.ndarray]
    omega: Optional[np.ndarray]
    nuTilda: Optional[np.ndarray]


def assert_same_fields(
    closure: Closure, reference: Closure, *, rel: float, peak: float, cells: Any = slice(None)
) -> None:
    """Assert that both have the same fields, with equal values in *cells*.

    A cell may differ by *rel* of its reference value or *peak* of the reference field's
    peak, whichever is larger.
    """
    for name in (field.name for field in fields(Closure)):
        values, expected = getattr(closure, name), getattr(reference, name)
        assert (values is None) == (expected is None), f"only one side has {name}"
        if expected is not None:
            tolerance = peak * (np.abs(expected).max() or 1.0)
            approx = pytest.approx(expected[cells], rel=rel, abs=tolerance)
            assert values[cells] == approx, f"{name} differs"


def _read_openfoam_case() -> tuple[Any, ...]:
    """The current directory's ``U``, ``phi`` and transport model, and what they live on."""
    case = Path.cwd()
    time = pyf.Time(str(case.parent), case.name)
    mesh = pyf.fvMesh(time)
    U = pyf.volVectorField.read_field(mesh, "U")
    phi = pyf.createPhi(U)
    return time, mesh, U, phi, singlePhaseTransportModel(U, phi)


def _openfoam_fields(mesh: Any, model: Any) -> Closure:
    """The fields the pybFoam *model* registered on *mesh*."""

    def registered(name: str) -> Optional[np.ndarray]:
        field = pyf.volScalarField.from_registry(mesh, name)
        return None if field is None else np.asarray(field.internalField()).copy()

    nut = registered("nut")
    if nut is None:
        # laminar registers no nut; its nut() is a fresh zero tmp, whose ref() is allowed
        # (that of a RAS model is const).
        nut = np.asarray(model.nut().ref().internalField()).copy()
    return Closure(
        nut=nut,
        k=registered("k"),
        epsilon=registered("epsilon"),
        omega=registered("omega"),
        nuTilda=registered("nuTilda"),
    )


def correct_openfoam() -> Closure:
    """Take one ``correct`` step with the pybFoam turbulence model."""
    _time, mesh, U, phi, transport = _read_openfoam_case()
    model = OpenFOAMTurbulenceModel(U, phi, transport).build()

    model.correct()

    return _openfoam_fields(mesh, model)


def correct_fallback() -> Closure:
    """Take one ``correct`` step with the pybFoam fallback, the way ``incompressibleFluid`` does.

    ``select_turbulence_model(fallback=True)`` returns a ``FallbackHandle`` whose
    ``operations`` hold the model's ``fallback=True`` ``correct`` operation; the solver runs
    it with the handle in ``ctx.models["turbulence"]``.
    """
    _time, mesh, U, phi, transport = _read_openfoam_case()
    case = str(Path.cwd())
    config = TurbulencePropertiesConfig.load(case_dir=case)
    handle = select_turbulence_model(
        config, fallback=True, case_dir=case, U=U, phi=phi, transport=transport
    ).build()

    ctx = Context(fields={}, models={"turbulence": handle})
    for operation in handle.operations:
        operation.run(ctx)

    return _openfoam_fields(mesh, handle)


@dataclass(frozen=True)
class NeonCase:
    """The current directory's NeoN closure after ``validate``, its runtime and ``U``."""

    closure: Any
    runtime: Any
    U: Any
    #: The ``Foam::Time`` and its ``argList``: the runtime refers to the first and the first
    #: to the second without owning them, so both live as long as this object.
    owners: tuple[Any, Any]


def build_neon() -> NeonCase:
    """Build the NeoN closure of the case in the current directory."""
    nn.initialize(["neon"])
    case = Path.cwd()
    # The NeoN linear solve reads fvSolution and fvSchemes off the Foam::Time registry. Only
    # a Time built from an argList sets that up; Time(root, case) segfaults in the solve.
    arguments = pyf.argList(["neon", "-case", str(case)])
    time = pyf.Time(arguments)
    runtime = nfb.create_adapter_run_time(time)
    runtime.fv_schemes_dict = nfb.map_fv_schemes(runtime.fv_schemes_dict)
    solvers = runtime.fv_solution_dict.subDict("solvers")
    for name in ("k", "epsilon", "nuTilda", "omega"):
        for solver in (name, f"{name}Final"):
            if solvers.contains(solver):
                solvers.insert_dict(solver, nfb.map_fv_solution(solvers.subDict(solver)))
    runtime.dt = DELTA_T

    U = nfb.read_vector_volume_field(runtime, "U")
    nu = nfb.create_uniform_volume_field(runtime, "nu", nfb.read_transport_viscosity(runtime))
    config = TurbulencePropertiesConfig.load(case_dir=str(case))
    closure = select_turbulence_model(config, fallback=False, runtime=runtime, nu=nu, case_dir=case)
    closure.validate(U)
    return NeonCase(closure, runtime, U, owners=(time, arguments))


def correct_neon() -> Closure:
    """Take one ``correct`` step with the NeoN closure."""
    neon = build_neon()
    phi = nfb.create_phi(neon.runtime, "U")
    # the start of the step: old := initial, as OpenFOAM's oldTime
    neon.closure.rotate_old_times()
    neon.closure.correct(neon.U, phi, neon.runtime)

    def solved(name: str) -> Optional[np.ndarray]:
        try:
            field = neon.closure.field(name)
        except KeyError:
            return None  # the model does not own this field (laminar has no k)
        return np.asarray(field.internal_vector().copy_to_host()).copy()

    nut = solved("nut")
    assert nut is not None, "the closure has no nut"
    return Closure(
        nut=nut,
        k=solved("k"),
        epsilon=solved("epsilon"),
        omega=solved("omega"),
        nuTilda=solved("nuTilda"),
    )
