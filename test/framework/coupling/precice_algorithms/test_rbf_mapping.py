# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""preCICE's RBF mappings through ``neofoam.precice_algorithms``, between scattered points.

Consistent with the separate polynomial, a linear field is mapped exactly;
conservative, the sum of the values is kept. Both to the round-off of the RBF system's
dense solve on 40 points, ``RBF_SOLVE`` of the peak.
"""

from typing import Any

import numpy as np
import pytest
from _compare import assert_close
from pydantic import TypeAdapter

from neofoam.framework.coupling import (
    RBFGlobalDirectMapping,
    RBFMapping,
    RBFPumDirectMapping,
)
from neofoam.framework.coupling.config import MappingConfig
from neofoam.framework.coupling.location import Geometry

pytest.importorskip(
    "neofoam.precice_algorithms", reason="NeoFOAM built without NEOFOAM_WITH_PRECICE_ALGORITHMS"
)

RBF_SOLVE = 1e-12
RNG = np.random.default_rng(1)
# a plate's faces: scattered in x and y, all at z = 0.05 (a 2-D case's empty direction)
SOURCE = np.column_stack([RNG.uniform(size=(40, 2)), np.full(40, 0.05)])
TARGET = np.column_stack([RNG.uniform(0.1, 0.9, size=(15, 2)), np.full(15, 0.05)])

MAPPINGS = pytest.mark.parametrize(
    "mapping",
    [
        RBFMapping(),
        RBFGlobalDirectMapping(),
        RBFPumDirectMapping(basis_function={"type": "compact-polynomial-c6", "support-radius": 1}),
        RBFGlobalDirectMapping(basis_function={"type": "gaussian", "support-radius": 0.8}),
    ],
    ids=["rbf", "global-tps", "pum-c6", "global-gaussian"],
)


def _linear(points: Any) -> Any:
    """A linear field at ``points``: what an RBF mapping with a polynomial maps exactly."""
    return 1.0 + 2.0 * points[:, 0] - 3.0 * points[:, 1]


@MAPPINGS
def test_a_consistent_rbf_mapping_maps_a_linear_field_exactly(mapping: RBFMapping) -> None:
    mapper = mapping.bind(Geometry.of(SOURCE, None), Geometry.of(TARGET, None))

    mapped = mapper({"T": _linear(SOURCE), "U": np.column_stack([_linear(SOURCE), SOURCE[:, 0]])})

    expected_U = np.column_stack([_linear(TARGET), TARGET[:, 0]])
    assert_close(mapped["T"], _linear(TARGET), RBF_SOLVE, f"T, {mapping}")
    assert_close(mapped["U"], expected_U, RBF_SOLVE, f"U, {mapping}")


@MAPPINGS
def test_a_conservative_rbf_mapping_keeps_the_sum(mapping: RBFMapping) -> None:
    conservative = mapping.model_copy(update={"constraint": "conservative"})
    mapper = conservative.bind(Geometry.of(TARGET, None), Geometry.of(SOURCE, None))
    forces = RNG.uniform(size=(15, 3))

    mapped = mapper({"F": forces, "q": forces[:, 0]})

    assert mapped["F"].shape == (40, 3)
    assert_close(mapped["F"].sum(axis=0), forces.sum(axis=0), RBF_SOLVE, f"sum of F, {mapping}")
    assert_close(mapped["q"].sum(), forces[:, 0].sum(), RBF_SOLVE, f"sum of q, {mapping}")


def test_rbf_mappings_take_their_xml_options() -> None:
    mapping = TypeAdapter(MappingConfig).validate_python(
        {
            "type": "rbf-pum-direct",
            "constraint": "conservative",
            "polynomial": "off",
            "vertices-per-cluster": 20,
            "relative-overlap": 0.3,
            "basis-function": {"type": "compact-polynomial-c2", "support-radius": 0.5},
        }
    )

    assert isinstance(mapping, RBFPumDirectMapping)
    assert (mapping.vertices_per_cluster, mapping.basis_function.support_radius) == (20, 0.5)


@pytest.mark.parametrize(
    ("options", "error"),
    [
        ({"basis-function": {"type": "compact-polynomial-c2"}}, "exactly one support-radius"),
        ({"basis-function": {"type": "gaussian"}}, "support-radius or shape-parameter"),
        (
            {"basis-function": {"type": "thin-plate-splines", "support-radius": 1}},
            "takes no support-radius",
        ),
        ({"polynomial": "on"}, "separate or off, not on"),
    ],
    ids=["compact-without-radius", "gaussian-without-either", "tps-with-radius", "pum-on"],
)
def test_an_rbf_mapping_checks_its_options(options: dict[str, Any], error: str) -> None:
    with pytest.raises(ValueError, match=error):
        TypeAdapter(MappingConfig).validate_python({"type": "rbf", **options})


def test_an_rbf_mapping_needs_points_spread_in_two_directions() -> None:
    line = np.column_stack([np.linspace(0, 1, 5), np.zeros(5), np.zeros(5)])

    with pytest.raises(ValueError, match="spread in 2 or 3 directions; these spread in 1"):
        RBFMapping().bind(Geometry.of(line, None), Geometry.of(line, None))
