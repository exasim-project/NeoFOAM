# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""What MULES reads from the case: the alpha solver dict and the ``ddt(alpha)`` off-centring."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Union

import pybFoam as pyf
from pydantic import ConfigDict, Field, ValidationError, model_validator
from typing_extensions import Self

from neofoam.io import OF, BaseConfig, IOStrategy, Label, Switch

__all__ = [
    "EULER_DDT_SCHEMES",
    "MulesAlphaControls",
    "MulesAlphaControlsConfig",
    "alpha_ddt_off_centring",
    "read_alpha_ddt_off_centring",
    "read_mules_alpha_controls",
]

# The ddt schemes alphaEqn.H integrates as Euler; incompressibleVoF's rhoPhi branches on them too.
EULER_DDT_SCHEMES = ("Euler", "localEuler")


class MulesAlphaControls(BaseConfig):
    """The ``solvers/alpha.<phase>`` dict as interFoam's MULES reads it, OpenFOAM's defaults.

    ``nAlphaCorr`` and ``nAlphaSubCycles`` are required (``alphaControls.H``), and so is
    ``cAlpha`` (``interfaceProperties``). ``nLimiterIter`` defaults to MULES' 3,
    ``boundaryExtremaCoeff`` to ``extremaCoeff`` (``MULESTemplates.C``), every other key to 0
    or ``no``. The compression, limiter and curvature keys are typed here and judged by the
    code that reads them: :func:`read_mules_alpha_controls` refuses a nonzero ``icAlpha`` or
    ``scAlpha``. The linear-solver keys of the ``MULESCorr`` predictor are the
    ``model_extra``, as read. Plain data: load it with :func:`read_mules_alpha_controls`.

    Example::

        controls = read_mules_alpha_controls("alpha.water")
        controls.nAlphaCorr
    """

    model_config = ConfigDict(extra="allow")

    nAlphaCorr: Label
    nAlphaSubCycles: Label = Field(ge=1)
    cAlpha: float
    MULESCorr: Switch = False
    alphaApplyPrevCorr: Switch = False
    nLimiterIter: Label = 3
    icAlpha: float = 0.0
    scAlpha: float = 0.0
    extremaCoeff: float = 0.0
    # None until validated: then extremaCoeff when the dict does not set it.
    boundaryExtremaCoeff: Optional[float] = None
    smoothLimiter: float = 0.0
    nAlphaSmoothCurvature: Label = 0

    @model_validator(mode="after")
    def _default_boundary_extrema_coeff(self) -> Self:
        """MULES' ``boundaryExtremaCoeff`` defaults to ``extremaCoeff``."""
        if self.boundaryExtremaCoeff is None:
            self.boundaryExtremaCoeff = self.extremaCoeff
        return self


@IOStrategy(OF("system/fvSolution", subdict="solvers"))
class MulesAlphaControlsConfig(BaseConfig):
    """The declared ``solvers/alpha.water`` MULES controls of a VoF solver.

    Declare it with ``spec.config(MulesAlphaControlsConfig)`` so the keys reach
    ``configurations(solver)``, the case wizard and the MCP; a regex key such as
    ``"alpha.water.*"`` loads into it. The run reads the phase it advects with
    :func:`read_mules_alpha_controls` instead, which takes any phase name.

    Example::

        spec.config(MulesAlphaControlsConfig)
    """

    # By name too: load_case dumps the field as alpha_water, which save_case validates.
    model_config = ConfigDict(populate_by_name=True)

    alpha_water: MulesAlphaControls = Field(alias="alpha.water")

    @classmethod
    def form_defaults(cls) -> Optional[dict[str, object]]:
        """The interFoam tutorials' controls: one corrector, no sub-cycle, ``cAlpha 1``.

        The case wizard's prefill for a new case (see
        :func:`neofoam.io.pydantic_schema.default_values`), since the required keys
        have no field defaults; a run never reads it.

        Example::

            MulesAlphaControlsConfig.form_defaults()["alpha.water"]["cAlpha"]
        """
        return {"alpha.water": {"nAlphaCorr": 1, "nAlphaSubCycles": 1, "cAlpha": 1.0}}


def read_mules_alpha_controls(
    alpha_name: str, case_dir: Union[Path, str] = "."
) -> MulesAlphaControls:
    """Read and validate the MULES controls of ``alpha_name`` from ``system/fvSolution``.

    Call it every alpha solve, as ``alphaEqn.H`` does, to pick up a changed ``fvSolution``,
    or once per run. The ``solvers`` entry is selected as OpenFOAM selects it, a regex key
    included. A missing entry raises ``KeyError``, an invalid one (a required key absent)
    ``ValueError``, both naming the entry, and a nonzero ``icAlpha`` or ``scAlpha``
    ``NotImplementedError``: the shared alpha equation implements only the ``cAlpha``
    compression.

    Example::

        controls = read_mules_alpha_controls("alpha.water")
    """
    try:
        controls = MulesAlphaControls.load(
            case_dir=case_dir, file="system/fvSolution", subdict=("solvers", alpha_name)
        )
    except KeyError as err:
        raise KeyError(
            f"system/fvSolution/solvers has no entry for {alpha_name!r}; MULES needs "
            "nAlphaCorr, nAlphaSubCycles and cAlpha from it"
        ) from err
    except ValidationError as err:
        raise ValueError(f"system/fvSolution/solvers/{alpha_name}: {err}") from err
    _refuse_extra_compression(alpha_name, controls)
    return controls


def _refuse_extra_compression(alpha_name: str, controls: MulesAlphaControls) -> None:
    """alphaEqn.H's isotropic and shear compression need U, which the alpha loop lacks."""
    for key in ("icAlpha", "scAlpha"):
        if getattr(controls, key) != 0.0:
            raise NotImplementedError(
                f"solvers/{alpha_name}/{key} is nonzero, but the MULES alpha equation "
                "implements only the standard cAlpha compression"
            )


def alpha_ddt_off_centring(
    scheme_name: str,
    scheme_coefficient: float,
    n_alpha_sub_cycles: int,
    after_first_time_step: bool,
) -> float:
    """``ocCoeff`` of ``alphaEqn.H`` for an already-read ``ddt(alpha)`` scheme.

    The decision table on its own, so it can be exercised without a mesh; use
    ``read_alpha_ddt_off_centring`` to get the inputs from a live case. 0 means
    "integrate exactly as Euler". Raises for the configurations native rejects.

    >>> alpha_ddt_off_centring("CrankNicolson", 0.5, 1, True)
    0.5
    """
    if scheme_name in EULER_DDT_SCHEMES:
        return 0.0
    if scheme_name != "CrankNicolson":
        raise ValueError(
            f"ddtSchemes/ddt(alpha) is '{scheme_name}': only Euler and "
            "CrankNicolson ddt schemes are supported for the alpha equation."
        )
    if n_alpha_sub_cycles > 1:
        raise ValueError(
            "Sub-cycling is not supported with the CrankNicolson ddt scheme "
            f"(nAlphaSubCycles = {n_alpha_sub_cycles})."
        )
    # The scheme needs an old-time alpha flux it does not have yet, so the first
    # step of a fresh run is integrated with Euler.
    return scheme_coefficient if after_first_time_step else 0.0


def read_alpha_ddt_off_centring(mesh: pyf.fvMesh, n_alpha_sub_cycles: int) -> float:
    """``ocCoeff`` for the alpha equation, read from the case's ``system/fvSchemes``.

    Re-read on every alpha solve, as alphaEqn.H does: the ``CrankNicolson``
    coefficient may be a ``Function1`` of time. A restart is treated as a fresh
    start — ``alphaPhi0.<phase>`` is neither written nor read here. Use
    :func:`alpha_ddt_off_centring` when the scheme is already known.

    Example::

        oc_coeff = read_alpha_ddt_off_centring(mesh, controls.nAlphaSubCycles)
    """
    scheme_name, scheme_coefficient = mesh.ddtSchemeInfo(pyf.Word("ddt(alpha)"))
    runtime = mesh.time()
    return alpha_ddt_off_centring(
        scheme_name,
        scheme_coefficient,
        n_alpha_sub_cycles,
        runtime.timeIndex() > runtime.startTimeIndex() + 1,
    )
