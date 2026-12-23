# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""incompressibleFluidNeoN detects its optional models in the case directory it is given.

A case directory other than the working directory is read as given, so detection
must not look at ``.``.
"""

from pathlib import Path

import pytest

from neofoam.solver.incompressibleFluidNeoN.models import incompressibleFluidNeoNModel

from .._mrf_rotor_box import MRF_ROTOR_BOX


def test_detect_models_reads_the_given_case_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    MRF_ROTOR_BOX.build_at(tmp_path / "fluid")
    monkeypatch.chdir(tmp_path)

    models = incompressibleFluidNeoNModel.detect_models(Path("fluid"))

    assert "mrf" in [m.spec.name for m in models]
