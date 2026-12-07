# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Parity test: the turbulence ModelSpec on NeoN, validated against pybFoam.

Verifies that the pure-Python ModelSpec model built on the **NeoN** backend
produces the same eddy viscosity ``nut`` — the universal turbulence output (``0``
for ``laminar``, ``Cmu k^2/eps`` evolved by the transport PDEs for ``kEpsilon``) —
as the trusted **pybFoam** OpenFOAM model, both **after one ``correct`` step**.

The step advances the k / epsilon transport equations one ``deltaT`` over a small
uniform box with **no walls** (hence no wall functions, whose near-wall cell
overrides the pure-Python model does not replicate) and **random** initial ``k``
and ``epsilon`` fields, so the convection / diffusion / production / dissipation
terms are all genuinely exercised. Because both backends discretise the *same*
matrix and solve it to a tight linear tolerance, the two ``nut`` fields agree to
the linear-solver tolerance rather than merely qualitatively.

Every ``Foam::Time`` lives in its own subprocess (see :mod:`_parity_worker`):
mesh + field seeding, the pybFoam reference, and the NeoN subject each run in a
fresh process, because several ``Foam::Time`` objects in one process corrupt the
shared OpenFOAM registry and segfault. This module only orchestrates those
subprocesses and compares the ``.npy`` arrays they emit.

Adding a model is one entry in :data:`CASES`; the body is generic.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from _helpers import FPE_TRAP_OFF, run_python

from turbulence._parity_case import PARITY_WORKER, parity_case

#: Relative tolerance per cell: both backends take the same one step from the same
#: files, so they agree to round-off.
RTOL = 1e-8

#: Absolute tolerance as a fraction of the field's peak, where a field passes through zero.
ATOL_SCALE = 1e-10

#: Add a NeoN model by listing it here — :func:`_parity_case.turbulence_config` writes
#: the dictionary. The ``*Coeffs`` entries select the same closures through a
#: dictionary that sets every ``<model>Coeffs`` coefficient off its default (plus an
#: unknown key OpenFOAM ignores): both backends read that one dictionary, so agreement
#: can only mean the NeoN closure honours the overrides.
CASES = [
    "laminar",
    "kEpsilon",
    "SpalartAllmaras",
    "kOmegaSST",
    "kEpsilonCoeffs",
    "SpalartAllmarasCoeffs",
    "kOmegaSSTCoeffs",
]

#: Models exercised on the pybFoam **fallback** path (``select(fallback=True)``).
#: On this path the subject *is* pybFoam, so the model's closure arithmetic — and
#: therefore its ``*Coeffs`` variant — cannot make the two sides differ; what varies
#: between models is only the **shape** of the wiring, and there are three shapes:
#: a model that registers no ``nut`` (``laminar``), a dual model whose co-located
#: ``fallback=True`` op is scheduled (``kEpsilon``), and a fallback-only model built
#: straight from OpenFOAM's selection table (``realizableKE``). That *every*
#: registered model schedules its own correct op is pinned without a solver run by
#: ``test_selection.test_registered_model_schedules_its_own_fallback_correct_op``.
FALLBACK_CASES = ["laminar", "kEpsilon", "realizableKE"]


@pytest.mark.parametrize("name", CASES)
def test_neon_nut_matches_pybfoam(name: str, tmp_path: Path) -> None:
    """After one ``correct`` step, the NeoN model's ``nut`` equals pybFoam's, cell-by-cell."""
    case = parity_case(name).build_at(tmp_path / "case").path

    # mesh + identical random U / k / epsilon on disk
    run_python(PARITY_WORKER, case, "setup", str(case), env=FPE_TRAP_OFF)
    # pybFoam fields → reference_<field>.npy
    run_python(PARITY_WORKER, case, "reference", str(case), env=FPE_TRAP_OFF)
    # NeoN fields → subject_<field>.npy
    run_python(PARITY_WORKER, case, "subject", str(case), env=FPE_TRAP_OFF)

    # Every field the closure owns is checked, not just the derived viscosity:
    # ``nut`` universally, plus the transport unknowns ``k`` / ``epsilon`` when the
    # model solves them (a closure must publish the same set on both backends).
    compared = []
    for field in ("nut", "k", "epsilon", "nuTilda", "omega"):
        ref_path = case / f"reference_{field}.npy"
        sub_path = case / f"subject_{field}.npy"
        assert ref_path.exists() == sub_path.exists(), (
            f"{name}: only one backend produced {field!r} "
            f"(reference={ref_path.exists()}, subject={sub_path.exists()})"
        )
        if not ref_path.exists():
            continue
        reference = np.load(ref_path)
        result = np.load(sub_path)

        peak = float(np.max(np.abs(reference))) or 1.0
        max_abs = float(np.max(np.abs(result - reference)))
        print(f"[{name}] {field}: max abs diff = {max_abs:.3e} (peak = {peak:.3e})")
        np.testing.assert_allclose(
            result,
            reference,
            rtol=RTOL,
            atol=ATOL_SCALE * peak,
            err_msg=f"{name}: {field} differs on NeoN vs pybFoam after one correct step",
        )
        compared.append(field)

    assert "nut" in compared, f"{name}: nut was not compared"


@pytest.mark.parametrize("name", FALLBACK_CASES)
def test_fallback_nut_matches_pybfoam(name: str, tmp_path: Path) -> None:
    """The ``fallback=True`` path advances ``nut`` via the model's fallback op.

    ``select_turbulence_model(fallback=True)`` returns a ``FallbackHandle`` whose
    scheduled op wraps the pybFoam model — so its ``nut`` equals the pybFoam
    reference. This proves the FallbackHandle + op-dispatch wiring (the path
    ``incompressibleFluid`` uses), including for the fallback-only ``realizableKE``,
    which has no native NeoN closure.
    """
    case = parity_case(name).build_at(tmp_path / "case").path

    # mesh + identical random U / k / epsilon on disk
    run_python(PARITY_WORKER, case, "setup", str(case), env=FPE_TRAP_OFF)
    # pybFoam fields → reference_nut.npy
    run_python(PARITY_WORKER, case, "reference", str(case), env=FPE_TRAP_OFF)
    # fallback handle + op → subject_fb_nut.npy
    run_python(PARITY_WORKER, case, "subject_fb", str(case), env=FPE_TRAP_OFF)

    reference = np.load(case / "reference_nut.npy")
    result = np.load(case / "subject_fb_nut.npy")
    peak = float(np.max(np.abs(reference))) or 1.0
    np.testing.assert_allclose(
        result,
        reference,
        rtol=RTOL,
        atol=ATOL_SCALE * peak,
        err_msg=f"{name}: fallback nut differs from the pybFoam reference",
    )
