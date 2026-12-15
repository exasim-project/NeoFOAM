# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The MULES controls of an alpha solver dict, typed and declared."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Union

from pydantic import ConfigDict, Field, ValidationError, model_validator
from typing_extensions import Self

from neofoam.io import OF, BaseConfig, DictFile, IOStrategy

from .equation import AlphaControls

__all__ = ["MulesAlphaControls", "MulesAlphaControlsConfig", "read_mules_alpha_controls"]


class MulesAlphaControls(BaseConfig):
    """The ``solvers/alpha.<phase>`` dict as interFoam's MULES reads it, OpenFOAM's defaults.

    ``nAlphaCorr`` and ``nAlphaSubCycles`` are required (``alphaControls.H``), and so is
    ``cAlpha`` (``interfaceProperties``). ``nLimiterIter`` defaults to MULES' 3,
    ``boundaryExtremaCoeff`` to ``extremaCoeff`` (``MULESTemplates.C``), every other key to 0
    or ``no``. The compression, limiter and curvature keys are typed here and judged by the
    code that reads them: :func:`read_mules_alpha_controls` refuses a nonzero ``icAlpha`` or
    ``scAlpha``. The linear-solver keys of the ``MULESCorr`` predictor stay in the dict as
    read. Plain data: load it with :func:`read_mules_alpha_controls`.

    Example::

        controls = read_mules_alpha_controls("alpha.water")
        controls.loop_controls().n_alpha_corr
    """

    model_config = ConfigDict(extra="allow")

    nAlphaCorr: int
    nAlphaSubCycles: int
    cAlpha: float
    MULESCorr: bool = False
    alphaApplyPrevCorr: bool = False
    nLimiterIter: int = 3
    icAlpha: float = 0.0
    scAlpha: float = 0.0
    extremaCoeff: float = 0.0
    # None until validated: then extremaCoeff when the dict does not set it.
    boundaryExtremaCoeff: Optional[float] = None
    smoothLimiter: float = 0.0
    nAlphaSmoothCurvature: int = 0

    @model_validator(mode="after")
    def _default_boundary_extrema_coeff(self) -> Self:
        """MULES' ``boundaryExtremaCoeff`` defaults to ``extremaCoeff``."""
        if self.boundaryExtremaCoeff is None:
            self.boundaryExtremaCoeff = self.extremaCoeff
        return self

    def loop_controls(self) -> AlphaControls:
        """The controls of the ``alphaEqn.H`` corrector loop, as ``alpha_eqn`` takes them.

        Use it for a run that reads the dict once (:func:`read_mules_alpha_controls`);
        ``read_alpha_controls`` re-reads ``system/fvSolution`` every solve instead.

        Example::

            controls = read_mules_alpha_controls("alpha.water").loop_controls()
            controls.n_alpha_sub_cycles
        """
        return AlphaControls(
            self.nAlphaCorr, self.nAlphaSubCycles, self.MULESCorr, self.alphaApplyPrevCorr
        )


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

    Use it once per run: unlike ``alphaEqn.H``, which re-reads them every time step, a
    changed ``fvSolution`` is not picked up. The ``solvers`` entry is selected as OpenFOAM
    selects it, a regex key included. A missing entry raises ``KeyError``, an invalid one (a
    required key absent) ``ValueError``, both naming the entry, and a nonzero ``icAlpha`` or
    ``scAlpha`` ``NotImplementedError``: the shared alpha equation implements only the
    ``cAlpha`` compression.

    Example::

        controls = read_mules_alpha_controls("alpha.water")
    """
    solvers = DictFile(Path(case_dir) / "system" / "fvSolution").subDict("solvers")
    if not solvers.found(alpha_name):
        raise KeyError(
            f"system/fvSolution/solvers has no entry for {alpha_name!r}; MULES needs "
            "nAlphaCorr, nAlphaSubCycles and cAlpha from it"
        )
    try:
        controls = solvers.subDict(alpha_name).fill(MulesAlphaControls)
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
