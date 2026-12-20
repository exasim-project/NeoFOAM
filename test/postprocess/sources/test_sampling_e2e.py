# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""End-to-end: what OpenFOAM cuts and interpolates for the surface sources.

**Integration, real OpenFOAM.** ``test_sampling.py`` pins the value layer with a
fake surface; this module pins the other half — that a declared plane really is
the plane the user asked for, that an iso-surface finds its level set, and that
``sample`` puts the field on those faces.

**Analytic expectations.** The two probe fields are seeded, not solved: ``p`` is
the cell-centre *x* coordinate and ``U = (x, y, 0)`` (see
:func:`sample_cavity`). That makes every expected number exact rather than a
tolerance around a solver result — the ``p == 0.05`` iso-surface *is* the plane
``x = 0.05``, whose area is the 0.1 x 0.01 m cross-section of the cavity, and a
``cell``-scheme sample of ``U`` on that plane is the value of each cut cell.

**Tolerances.** ``_AREA_RTOL`` is the plan's 2 % budget for a cut area (OpenFOAM
in fact returns it to round-off). ``_SPEED_RTOL`` is looser than round-off
because the reference averages the *analytic* cell centres while blockMesh
computes its own by face decomposition; the difference measured on this mesh is
~4e-12, and 1e-8 keeps four decades of headroom.

**The mean is unweighted**, so it equals the average over the three cut cells
only because the cut splits each of them into the same number of faces (two, on
this uniform mesh). A mesh where that fails would need ``SurfIntegrate``
divided by the area instead.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pybFoam as pyf
import pytest
from _helpers import run
from _templates.meshes import CAVITY_3X3
from solver.incompressibleFluid.case_presets import lid_driven_cavity

from neofoam.framework.context import Context
from neofoam.postprocess import Area, Mag, Mean, Pipeline, Sample, Sum, iso_surface, plane
from neofoam.tooling.casebuild import block_mesh, configs, empty, patch

#: ``CAVITY_3X3``: a 0.1 x 0.1 x 0.01 m box of 3 x 3 x 1 cells, so a cut
#: normal to x has this area and the cell centres sit at these y.
_CROSS_SECTION = 0.1 * 0.01
_CELL_CENTRES_Y = (1 / 60, 3 / 60, 5 / 60)
_PLANE_X = 0.05

#: Mean of ``|U| = |(x, y, 0)|`` over the three cells the mid-plane cuts.
_MEAN_SPEED = sum(math.hypot(_PLANE_X, y) for y in _CELL_CENTRES_Y) / len(_CELL_CENTRES_Y)

#: See the module docstring.
_AREA_RTOL = 0.02
_SPEED_RTOL = 1e-8


#: The cavity the probe fields are seeded on.
_CAVITY = (
    empty()
    | configs(*lid_driven_cavity())
    | patch("system/controlDict", writePrecision=16)
    | block_mesh(CAVITY_3X3)
)


@dataclass(frozen=True)
class Sampled:
    """What each pipeline of :func:`sample_cavity` evaluates to."""

    cut_area: float
    cut_area_via_area: float
    mean_face_area: float
    iso_area: float
    iso_p: float
    mean_speed_from_source: float
    mean_speed_from_sample: float


def sample_cavity() -> Sampled:
    """Seed ``p = x`` and ``U = (x, y, 0)`` on the case's mesh and evaluate the pipelines.

    Every plane is ``x = 0.05``, through the middle cell column. The iso-surface
    ``p == 0.05`` is the same plane, cut differently.
    """
    case = Path.cwd()
    # A directly constructed Time skips argList, which is what exports these.
    os.environ["FOAM_CASE"], os.environ["FOAM_CASENAME"] = str(case), case.name
    # Stays in scope until the pipelines are done: the mesh's registry is a child of it.
    runtime = pyf.Time(str(case.parent), case.name)
    mesh = pyf.fvMesh(runtime)

    x, y, _ = np.asarray(mesh.C().internalField()).T
    p = pyf.volScalarField.read_field(mesh, "p")
    np.asarray(p.internalField())[:] = x
    p.correctBoundaryConditions()
    U = pyf.volVectorField.read_field(mesh, "U")
    np.asarray(U.internalField())[:] = np.column_stack([x, y, np.zeros_like(x)])
    U.correctBoundaryConditions()
    ctx = Context(fields={"p": p, "U": U}, models={}, mesh=mesh)

    def value(pipeline: Pipeline) -> float:
        return float(pipeline.compute(ctx).values[0].value)

    point, normal = (_PLANE_X, 0.0, 0.0), (1.0, 0.0, 0.0)
    cut = plane(point, normal)
    U_on_plane = plane(point, normal, field="U", scheme="cell")
    cells_on_plane = plane(point, normal, scheme="cell")
    return Sampled(
        cut_area=value(cut | Sum(name="area")),
        cut_area_via_area=value(cut | Area() | Sum(name="area")),
        mean_face_area=value(cut | Mean(name="area")),
        iso_area=value(iso_surface("p", _PLANE_X) | Sum(name="area")),
        iso_p=value(iso_surface("p", _PLANE_X, field="p") | Mean(name="p")),
        mean_speed_from_source=value(U_on_plane | Mag() | Mean(name="speed")),
        mean_speed_from_sample=value(
            cells_on_plane | Sample(field="U") | Mag() | Mean(name="speed")
        ),
    )


def test_a_plane_cuts_the_cross_section_of_the_cavity(tmp_path: Path) -> None:
    case = _CAVITY.build_at(tmp_path / "cavity")

    sampled = run(case, sample_cavity)

    assert sampled.cut_area == pytest.approx(_CROSS_SECTION, rel=_AREA_RTOL)


def test_the_area_node_measures_the_same_cut(tmp_path: Path) -> None:
    case = _CAVITY.build_at(tmp_path / "cavity")

    sampled = run(case, sample_cavity)

    assert sampled.cut_area_via_area == pytest.approx(_CROSS_SECTION, rel=_AREA_RTOL)


def test_the_plane_cuts_the_three_cells_of_its_column_in_two(tmp_path: Path) -> None:
    case = _CAVITY.build_at(tmp_path / "cavity")

    sampled = run(case, sample_cavity)

    # Six faces of equal share — the premise of the unweighted mean below.
    assert sampled.mean_face_area == pytest.approx(_CROSS_SECTION / 6, rel=_AREA_RTOL)


def test_an_iso_surface_of_a_linear_field_is_the_plane_it_describes(tmp_path: Path) -> None:
    case = _CAVITY.build_at(tmp_path / "cavity")

    sampled = run(case, sample_cavity)

    assert sampled.iso_area == pytest.approx(_CROSS_SECTION, rel=_AREA_RTOL)


def test_a_field_sampled_on_its_own_iso_surface_is_the_iso_value(tmp_path: Path) -> None:
    case = _CAVITY.build_at(tmp_path / "cavity")

    sampled = run(case, sample_cavity)

    assert sampled.iso_p == pytest.approx(_PLANE_X, rel=_SPEED_RTOL)


def test_the_mean_of_a_field_named_on_the_plane_is_the_mean_over_the_cells_it_cuts(
    tmp_path: Path,
) -> None:
    case = _CAVITY.build_at(tmp_path / "cavity")

    sampled = run(case, sample_cavity)

    assert sampled.mean_speed_from_source == pytest.approx(_MEAN_SPEED, rel=_SPEED_RTOL)


def test_the_mean_of_a_sample_node_on_the_plane_is_the_mean_over_the_cells_it_cuts(
    tmp_path: Path,
) -> None:
    case = _CAVITY.build_at(tmp_path / "cavity")

    sampled = run(case, sample_cavity)

    assert sampled.mean_speed_from_sample == pytest.approx(_MEAN_SPEED, rel=_SPEED_RTOL)
