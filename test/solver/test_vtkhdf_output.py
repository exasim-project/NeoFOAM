# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The ``vtkhdf:`` block's ``precision`` and ``compression``, read from ``cases/vtkhdfConfig``.

The writer's handling of them is tested in NeoN (``neon.vtkhdf``); here only what the
solver output passes it: the defaults (float64, deflate level 1), a block that sets
both, and precisions the writer has not (``f8``, ``f16``), refused when the block is
read.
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


@pytest.mark.parametrize("case", ["f8", "f16"])
def test_vtkhdf_config_refuses_a_precision_but_f32_and_f64(case: str) -> None:
    with pytest.raises(ValidationError, match="precision"):
        VtkHdfConfig.load(case_dir=CASES / case)
