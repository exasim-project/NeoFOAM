# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Alpha-advection scheme selection / factory.

Resolves which registered advection scheme is active for a case from the
explicit ``advectionScheme`` key in ``system/fvSolution`` (default ``MULES``),
returning the matching :class:`ModelSpec`.

The discriminator is read through :class:`AdvectionSchemeConfig`, whose one
optional field is the top-level ``advectionScheme`` entry.

No upstream interIsoFoam tutorial declares ``advectionScheme`` (it is a
NeoFOAM-only key), so when it is absent ``select_from_case`` falls back to
inspecting the ``solvers`` block of the first phase's alpha field
(``alpha.<phase>``, as OpenFOAM looks it up) for isoAdvector-only controls.
"""

from pathlib import Path
from typing import Any, Optional

from pybFoam import Info

from neofoam.io import OF, BaseConfig, IOStrategy, mentions

from ...configs import TransportPropertiesConfig
from .advectionModel import ModelSpec, advectionModel

__all__ = [
    "AdvectionSchemeConfig",
    "model_name",
    "scheme_name_from_case",
    "select_advection_scheme",
    "select_from_case",
]

_DEFAULT_SCHEME = "MULES"
_ISO_ADVECTOR_SCHEME = "isoAdvector"
# Keys that only ever appear in an isoAdvector "alpha.*" solver sub-dict
# (Foam::isoAdvection's construction-time controls); MULES cases never carry
# any of these.
_ISO_ADVECTOR_DISCRIMINATOR_KEYS = (
    "reconstructionScheme",
    "isoFaceTol",
    "surfCellTol",
    "nAlphaBounds",
)


@IOStrategy(OF("system/fvSolution"))
class AdvectionSchemeConfig(BaseConfig):
    """The NeoFOAM-only ``advectionScheme`` entry of ``system/fvSolution``, optional.

    Use it to pick the alpha-advection scheme; ``None`` means the case does not name
    one and :func:`select_from_case` decides. Not declared on a model, so it is never
    written. Immutable once loaded.

    Example::

        scheme = AdvectionSchemeConfig.load().advectionScheme
    """

    advectionScheme: Optional[str] = None


def model_name(config: Any) -> str:
    """Resolve the advection-scheme name from a duck-typed config.

    Returns the ``advectionScheme`` attribute, or ``"MULES"`` when absent.
    """
    return str(getattr(config, "advectionScheme", _DEFAULT_SCHEME))


def select_advection_scheme(name: str) -> ModelSpec:
    """Return the registered spec for ``name``.

    Raises ``ValueError`` when ``name`` is not a registered scheme — a silent
    fallback to MULES would disguise a routing failure as a scheme error.
    """
    spec = advectionModel.find_spec(name)
    if spec is None:
        raise ValueError(
            f"Unknown advectionScheme '{name}'; registered: {advectionModel.registered_names()}"
        )
    return spec


def _alpha_name() -> str:
    """``alpha.<first phase>``: the field whose ``solvers`` block the alpha solve reads."""
    if not Path("constant/transportProperties").is_file():
        return f"alpha.{TransportPropertiesConfig().phases[0]}"
    return f"alpha.{TransportPropertiesConfig.load().phases[0]}"


def _isoadvector_controls_present(fv_solution: Path) -> bool:
    """True when the alpha field's ``solvers`` block carries isoAdvector controls."""
    alpha_name = _alpha_name()
    keys: set[tuple[str, ...]] = {
        ("solvers", alpha_name, key) for key in _ISO_ADVECTOR_DISCRIMINATOR_KEYS
    }
    return mentions(fv_solution, keys)


def scheme_name_from_case() -> str:
    """The advection-scheme name the case in the working directory asks for.

    Use it to resolve the name against your own family, as ``incompressibleVoFNeoN``
    does, so a case selects the same scheme in both solvers; :func:`select_from_case`
    is the alternative that also looks up the pybFoam spec.

    An explicit ``advectionScheme`` key always wins; otherwise ``isoAdvector``
    when the alpha field's ``solvers`` block carries isoAdvector controls (see
    :data:`_ISO_ADVECTOR_DISCRIMINATOR_KEYS`), and ``MULES`` is the fallback.
    A missing/unreadable fvSolution is logged so the scheme never changes silently.

    Example::

        name = scheme_name_from_case()
    """
    fv_solution = Path("system/fvSolution")
    if not fv_solution.is_file():
        Info(
            f"select_from_case: cannot read system/fvSolution (no such file); "
            f"using advectionScheme '{_DEFAULT_SCHEME}'."
        )
        return _DEFAULT_SCHEME
    scheme = AdvectionSchemeConfig.load().advectionScheme
    if scheme is not None:
        return str(scheme)
    if _isoadvector_controls_present(fv_solution):
        return _ISO_ADVECTOR_SCHEME
    return _DEFAULT_SCHEME


def select_from_case(case_dir: str = ".") -> ModelSpec:
    """Select the registered scheme :func:`scheme_name_from_case` names.

    Use it for the pybFoam family; :func:`select_advection_scheme` is the alternative
    when the name is already known. An unregistered name raises ``ValueError``.

    Example::

        spec = select_from_case()
    """
    return select_advection_scheme(scheme_name_from_case())
