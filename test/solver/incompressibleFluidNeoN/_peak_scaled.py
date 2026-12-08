# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Field comparison whose absolute tolerance scales with each reference field's peak."""

from collections.abc import Iterable

import numpy as np
import pytest
from _helpers import Run


def assert_fields_match_to_peak(
    run: Run, reference: Run, names: Iterable[str], *, rel: float, abs_scale: float, label: str
) -> None:
    """Assert each field of *run* equals *reference*'s, with abs = abs_scale * peak |reference|.

    A cell may meet either bound. ``comparison_helpers.assert_fields_match`` holds every
    limit it is given, so it cannot express this.
    """
    assert run.time == reference.time > 0, f"{label}: times {run.time} vs {reference.time}"
    for name in names:
        expected = getattr(reference, name)
        peak = float(np.max(np.abs(expected))) or 1.0
        assert getattr(run, name) == pytest.approx(expected, rel=rel, abs=abs_scale * peak), (
            f"{label}: {name}"
        )
