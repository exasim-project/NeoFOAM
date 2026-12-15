# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""``nfb.evaluate(expr, mesh, schemes)`` and ``nfb.residual(system, x)`` against OpenFOAM.

Both take div(phi, f) + laplacian(Gamma, f) of a scalar and a vector field: ``evaluate``
the explicit operators (``fvc``), ``residual`` the assembled system of the implicit ones
(``fvm``, the matrix applied to the field). NeoN reads the schemes from the case's
fvSchemes; ``DIV_SCHEME`` names the same entries for OpenFOAM.
"""

from __future__ import annotations

import numpy as np
import pytest
from backends import nb, pyb
from case_setup import Field, flux, simulation
from conftest import EXECUTORS, MESH_NAMES

#: The div(phi,<field>) entries of ``cases/common/system/fvSchemes``
DIV_SCHEME = {"T": "linear", "U": "boundedUpwind"}


def _fields(mesh: str, executor: str, name: str) -> tuple[Field, Field, Field]:
    """The seeded field ``name``, its flux phi and the uniform Gamma."""
    sim = simulation(mesh, executor)
    x, y, z = sim.mesh.cell_centres.T
    T, U = sim.field("T"), sim.field("U")
    T[:] = 2.0 + np.sin(np.pi * x) * np.cos(np.pi * y) + 0.3 * z
    U[:] = np.column_stack(
        [1.0 + np.sin(np.pi * y), 0.5 + np.cos(np.pi * x), 0.1 + 0.2 * np.sin(np.pi * z)]
    )
    return {"T": T, "U": U}[name], flux(U), sim.field("Gamma")


def _assert_close(actual: np.ndarray, expected: np.ndarray) -> None:
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-10 * np.abs(expected).max())


@pytest.mark.parametrize("executor", EXECUTORS)
@pytest.mark.parametrize("mesh", MESH_NAMES)
@pytest.mark.parametrize("name", ["T", "U"])
def test_evaluate_sums_the_explicit_operators(name: str, mesh: str, executor: str) -> None:
    psi, phi, gamma = _fields(mesh, executor, name)
    expected = pyb.fvc.div(phi, psi, scheme=DIV_SCHEME[name]) + pyb.fvc.laplacian(gamma, psi)
    _assert_close(nb.evaluate_sum(psi), expected)


@pytest.mark.parametrize("executor", EXECUTORS)
@pytest.mark.parametrize("mesh", MESH_NAMES)
@pytest.mark.parametrize("name", ["T", "U"])
def test_residual_applies_the_assembled_system(name: str, mesh: str, executor: str) -> None:
    psi, phi, gamma = _fields(mesh, executor, name)
    expected = pyb.fvm.div(phi, psi, scheme=DIV_SCHEME[name]) + pyb.fvm.laplacian(gamma, psi)
    _assert_close(nb.residual(psi), expected)


@pytest.mark.parametrize("name", ["T", "U"])
def test_evaluate_rejects_an_implicit_operator(name: str) -> None:
    psi, _, _ = _fields("cartesian_nx5", "Serial", name)
    with pytest.raises(RuntimeError, match="explicit spatial operators only"):
        nb.evaluate_sum(psi, laplacian="implicit")


@pytest.mark.parametrize("name", ["T", "U"])
def test_residual_rejects_a_vector_of_another_size(name: str) -> None:
    psi, _, _ = _fields("cartesian_nx5", "Serial", name)
    with pytest.raises(RuntimeError, match="one value per row"):
        nb.residual(psi, x="wrong size")
