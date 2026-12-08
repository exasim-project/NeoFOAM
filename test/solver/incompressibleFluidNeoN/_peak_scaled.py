# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Field comparison whose absolute tolerance scales with each reference field's peak."""

from collections.abc import Iterable

import numpy as np
from _helpers import Run, assert_fields_match


def assert_fields_match_to_peak(
    run: Run, reference: Run, names: Iterable[str], *, rel: float, abs_scale: float, label: str
) -> None:
    """Assert each field of *run* equals *reference*'s, with abs = abs_scale * peak |reference|."""
    for name in names:
        peak = float(np.max(np.abs(getattr(reference, name)))) or 1.0
        assert_fields_match(run, reference, (name,), rel=rel, abs=abs_scale * peak, label=label)
