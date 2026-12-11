# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Alpha-advection scheme selection / factory.

Resolves which registered advection scheme is active for a case from the
explicit ``advectionScheme`` key in ``system/fvSolution`` (default ``MULES``),
returning the matching :class:`ModelSpec`.

The discriminator is read straight from ``system/fvSolution`` via
``pyf.dictionary.read`` — mirroring :class:`PressureVelocityAlgorithm` and the
alpha-controls reader — rather than routed through an ``@IOStrategy`` config,
because the key lives nested alongside ``PIMPLE``/``solvers`` and only a single
string is needed to pick the scheme.

No upstream interIsoFoam tutorial declares ``advectionScheme`` (it is a
NeoFOAM-only key), so when it is absent ``select_from_case`` falls back to
inspecting the ``solvers`` "alpha.*" sub-dict for isoAdvector-only controls.
"""

from typing import Any, Optional

import pybFoam as pyf
from pybFoam import Info

from neofoam.io import OF, BaseConfig, Dictionary, IOStrategy

from .advectionModel import ModelSpec, advectionModel

__all__ = ["AdvectionSchemeConfig", "model_name", "select_advection_scheme", "select_from_case"]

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


def _isoadvector_controls_present(fv_solution: Dictionary) -> bool:
    """True when ``solvers`` has an "alpha.*" sub-dict with isoAdvector controls."""
    solvers = fv_solution.get("solvers", Dictionary({}))
    for name, entry in solvers.items():
        if not name.startswith("alpha.") or not isinstance(entry, Dictionary):
            continue
        if any(k in entry for k in _ISO_ADVECTOR_DISCRIMINATOR_KEYS):
            return True
    return False


def select_from_case(case_dir: str = ".") -> ModelSpec:
    """Read ``advectionScheme`` from ``system/fvSolution`` and select the scheme.

    An explicit ``advectionScheme`` key always wins; otherwise isoAdvector is
    selected when the ``solvers`` "alpha.*" sub-dict carries isoAdvector controls
    (see :data:`_ISO_ADVECTOR_DISCRIMINATOR_KEYS`), and MULES is the fallback.
    A missing/unreadable fvSolution is logged so the scheme never changes silently.
    """
    name = _DEFAULT_SCHEME
    try:
        fv_solution = Dictionary(pyf.dictionary.read("system/fvSolution"))
    except RuntimeError as err:
        # pybFoam raises RuntimeError when the file cannot be opened; a
        # malformed value inside the dict is a fatal OpenFOAM IO error instead.
        Info(
            f"select_from_case: cannot read system/fvSolution ({err}); "
            f"using advectionScheme '{_DEFAULT_SCHEME}'."
        )
    else:
        if "advectionScheme" in fv_solution:
            name = fv_solution.get[str]("advectionScheme")
        elif _isoadvector_controls_present(fv_solution):
            name = _ISO_ADVECTOR_SCHEME
    return select_advection_scheme(name)
