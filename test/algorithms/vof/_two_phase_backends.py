# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The ``pyb`` / ``nb`` two-phase mixture operators of the parity tests."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np

from ._parity_backends import _Field, _neon_worker, _of_worker, _Worker

_NEON_SCRIPT = Path(__file__).parent / "_neon_two_phase_worker.py"


def _read_transport_properties(case_dir: Path) -> np.ndarray:
    """``[rho1, nu1, rho2, nu2, sigma]`` as a Serial neon worker on ``case_dir`` reads them."""
    worker = _Worker(_NEON_SCRIPT, case_dir, "neon_properties", argv=["Serial"])
    try:
        return worker.evaluate("twoPhase.properties", ())
    finally:
        worker.close()


def _phases(field: _Field) -> np.ndarray:
    """``[phase1, phase2]`` of ``read_two_phase_transport_properties``."""
    return _neon_worker(field).evaluate("twoPhase.phases", ())


class _TwoPhaseOps:
    """interFoam's two-phase mixture terms on either backend's worker."""

    def __init__(self, worker: Callable[[_Field], _Worker]) -> None:
        self._worker = worker

    def _face_op(self, func: str, field: _Field, into: bool) -> np.ndarray:
        # into: neon writes through out= into a stale buffer; pybFoam ignores it
        return self._worker(field).evaluate(func, (field.name,), data=np.array([into]))

    def density(self, alpha: _Field) -> np.ndarray:
        return self._worker(alpha).evaluate("twoPhase.density", (alpha.name,))

    def viscosity(self, alpha: _Field) -> np.ndarray:
        return self._worker(alpha).evaluate("twoPhase.viscosity", (alpha.name,))

    def rho_phi(self, alpha: _Field) -> np.ndarray:
        """``interpolate(rho)*phi``, createFields.H's initial mass flux."""
        return self._worker(alpha).evaluate("twoPhase.rhoPhi", (alpha.name,))

    def interpolate(self, rau: _Field, into: bool = False) -> np.ndarray:
        return self._face_op("twoPhase.interpolate", rau, into)

    def multiply(self, t: _Field, rau: _Field) -> np.ndarray:
        return self._worker(t).evaluate("twoPhase.multiply", (t.name, rau.name))


pyb = _TwoPhaseOps(_of_worker)
nb = _TwoPhaseOps(_neon_worker)
