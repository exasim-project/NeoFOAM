# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The ``vtkhdf:`` block's ``precision`` and ``compression``, read from ``cases/vtkhdfConfig``.

The writer's handling of them is :mod:`io.test_vtkhdf`'s; here only what the solver
output passes it: the defaults (float64, deflate level 1), a block that sets both,
and a precision the writer has not, refused when the block is read.
"""

from pathlib import Path

import pytest
from pydantic import ValidationError

from neofoam.solver.vtkhdf_output import VtkHdfConfig

CASES = Path(__file__).parent / "cases" / "vtkhdfConfig"


@pytest.mark.parametrize(
    ("case", "precision", "compression"),
    [("defaults", "f64", 1), ("f32Uncompressed", "f32", 0)],
)
def test_vtkhdf_config_reads_precision_and_compression(
    case: str, precision: str, compression: int
) -> None:
    config = VtkHdfConfig.load(case_dir=CASES / case)

    assert (config.precision, config.compression) == (precision, compression), case


def test_vtkhdf_config_refuses_an_unknown_precision() -> None:
    with pytest.raises(ValidationError, match="precision"):
        VtkHdfConfig.load(case_dir=CASES / "f8")
