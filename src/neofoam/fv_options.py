# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Finite-volume options (``fvOptions``) momentum sources, as an optional model.

Use it when a case's physics *is* a source term declared in an ``fvOptions``
dictionary — a rotor disk, a porosity block, a mean-velocity force. The model is
*detected*: without that file it is never instantiated and the pressure-velocity
algorithms, which inject it optionally and branch on ``None``, assemble exactly the
equations they did before this model existed.

It owns one runtime object, ``ctx.models["fv_options"]`` — OpenFOAM's own
:class:`Foam::fv::options` — whose hooks (the source matrix, ``constrain``,
``correct``) the algorithms apply where native's ``UEqn.H``/``pEqn.H`` apply them.
The contributions at the bottom of this module are one set per solver, because
the source call differs (``fvOptions(U)`` vs ``fvOptions(rho, U)`` for VoF).
Shared by ``incompressibleFluid`` and ``incompressibleVoF``, which each register
this one spec with their own plugin family.

Example::

    from neofoam.fv_options import fvOptions
    fvOptions.register_with(incompressibleFluidModel)
"""

from pathlib import Path
from typing import Annotated, Any, Optional

import pybFoam as pyf
from pybFoam import fvVectorMatrix, volScalarField, volVectorField
from pydantic import ConfigDict

from neofoam.framework.initialization import model
from neofoam.framework.model import Model, negated
from neofoam.io import OF, BaseConfig, IOStrategy, region_file

__all__ = ["FvOptionsConfig", "fvOptions"]

# OpenFOAM's own search order (``fv::options::createIOobject``), case-relative.
_FV_OPTIONS_PATHS = ("constant/fvOptions", "system/fvOptions")


def _dictionary_path(case_dir: Path, mesh_region: str = "region0") -> Optional[Path]:
    """First of the two locations of ``mesh_region`` that exists in ``case_dir``, relative to it."""
    for candidate in _FV_OPTIONS_PATHS:
        path = region_file(candidate, mesh_region)
        if (case_dir / path).is_file():
            return path
    return None


@IOStrategy(OF(_FV_OPTIONS_PATHS[0]))
class FvOptionsConfig(BaseConfig):
    """``constant/fvOptions`` (or ``system/fvOptions``) — one sub-dict per source.

    Declared so the file is part of the solver's config schema. The entries stay
    free-form: their values are consumed by ``fv::options`` straight off disk, so
    modelling the dozens of ``fv::option`` arms in pydantic would buy nothing. The
    ``system/`` location is handled by the spec's ``@load`` below.

    Example::

        FvOptionsConfig.load(case_dir=case).model_extra["porosity1"]["type"]
    """

    model_config = ConfigDict(extra="allow")


fvOptions = Model("fvOptions").labeled("Finite volume options (fvOptions)")
fvOptions.config(FvOptionsConfig)


@fvOptions.detect
def detect_model(case_dir: Path, mesh_region: str = "region0") -> bool:
    """fvOptions is active exactly when the region carries one of the two dictionaries."""
    return _dictionary_path(case_dir, mesh_region) is not None


@fvOptions.load
def load_config(
    case_dir: Path, _instance_id: Optional[str], mesh_region: str = "region0"
) -> FvOptionsConfig:
    """Load the dictionary from whichever of the two locations the region uses."""
    path = _dictionary_path(Path(case_dir), mesh_region)
    if path is None:
        raise FileNotFoundError(
            f"fvOptions model instantiated for a case without any of {_FV_OPTIONS_PATHS}"
        )
    return FvOptionsConfig.load(case_dir=case_dir, file=str(path), validate=False)


@fvOptions.build
def build(_config: FvOptionsConfig) -> list[Any]:
    """Publish the option list on the Context as ``models.fv_options``.

    Via ``fv::options::New``, which caches on the mesh registry — the native
    turbulence closures source their own equations from that same object, and a
    second list would double-apply every source. Named ``fv_options`` because the
    model runtime itself already occupies ``models.fvOptions``.
    """

    def create_fv_options(context: dict[str, Any]) -> pyf.fvOptions:
        return pyf.fvOptions.New(context["mesh"])

    return [model("fv_options", create_fv_options, depends_on=["mesh"])]


# ---------------------------------------------------------------------------
# Contributions — the fv::options hooks of UEqn.H / pEqn.H
# ---------------------------------------------------------------------------
# Imported below the spec: the solver package imports this module back, so
# ``fvOptions`` must already exist when that re-enters here mid-initialization.
from neofoam.solver.incompressibleFluid.models.pressure_velocity.extension import (  # noqa: E402
    momentum_extension,
    pressure_extension,
)


@fvOptions.contributes(momentum_extension.terms)
def fv_options_momentum_source(U: volVectorField, fv_options: Annotated[Any, "models"]) -> Any:
    # Native's ``== fvOptions(U)``: the source joins the sum subtracted.
    return negated(fv_options(U))


@fvOptions.contributes(momentum_extension.constrain)
def fv_options_constrain(UEqn: fvVectorMatrix, fv_options: Annotated[Any, "models"]) -> None:
    fv_options.constrain(UEqn)


@fvOptions.contributes(momentum_extension.correct)
def fv_options_momentum_correct(U: volVectorField, fv_options: Annotated[Any, "models"]) -> None:
    fv_options.correct(U)


@fvOptions.contributes(pressure_extension.correct)
def fv_options_pressure_correct(U: volVectorField, fv_options: Annotated[Any, "models"]) -> None:
    fv_options.correct(U)


# The VoF twins: same option list, mass-weighted source; import placed as above.
from neofoam.solver.incompressibleVoF.models.pressure_velocity.extension import (  # noqa: E402
    momentum_extension as vof_momentum_extension,
)
from neofoam.solver.incompressibleVoF.models.pressure_velocity.extension import (  # noqa: E402
    pressure_extension as vof_pressure_extension,
)


@fvOptions.contributes(vof_momentum_extension.terms)
def fv_options_vof_momentum_source(
    rho: volScalarField, U: volVectorField, fv_options: Annotated[Any, "models"]
) -> Any:
    # Native's ``== fvOptions(rho, U)``: the source joins the sum subtracted.
    return negated(fv_options(rho, U))


@fvOptions.contributes(vof_momentum_extension.constrain)
def fv_options_vof_constrain(UEqn: fvVectorMatrix, fv_options: Annotated[Any, "models"]) -> None:
    fv_options.constrain(UEqn)


@fvOptions.contributes(vof_momentum_extension.correct)
def fv_options_vof_momentum_correct(
    U: volVectorField, fv_options: Annotated[Any, "models"]
) -> None:
    fv_options.correct(U)


@fvOptions.contributes(vof_pressure_extension.correct)
def fv_options_vof_pressure_correct(
    U: volVectorField, fv_options: Annotated[Any, "models"]
) -> None:
    fv_options.correct(U)
