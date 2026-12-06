# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The declared fvSchemes entries a VoFNeoN model reads, and the linear-interpolation refusal."""

from collections.abc import Iterable
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from neofoam.foam import fvSchemes
from neofoam.foam.schemes import Linear

_SchemesT = TypeVar("_SchemesT", bound=fvSchemes)


def _load_schemes(schemes_slice: type[_SchemesT]) -> _SchemesT:
    """Load a fvSchemes slice; an entry its typed schemes cannot parse is not implemented."""
    try:
        return schemes_slice.load()
    except ValidationError as err:
        # A missing entry is an incomplete case, which the validation error already names.
        unparsed = [error for error in err.errors() if error["type"] != "missing"]
        if not unparsed:
            raise
        entries = "; ".join(
            f"{'/'.join(str(part) for part in error['loc'][:2])} ({error['msg']})"
            for error in unparsed
        )
        raise NotImplementedError(
            f"incompressibleVoFNeoN: system/fvSchemes names a scheme it does not implement: "
            f"{entries}"
        ) from err


def _declared_schemes(schemes: BaseModel, section: str) -> dict[str, Any]:
    """The typed entries a loaded fvSchemes slice declares in ``section``, by their key."""
    entries = getattr(schemes, section)
    return {
        str(info.alias): getattr(entries, name) for name, info in type(entries).model_fields.items()
    }


def _check_linear_interpolation(schemes: BaseModel, keys: Iterable[str]) -> None:
    """Refuse an interpolationSchemes entry of ``keys`` other than linear, which the port runs."""
    declared = _declared_schemes(schemes, "interpolationSchemes")
    for key in keys:
        if not isinstance(declared[key], Linear):
            raise NotImplementedError(
                f"incompressibleVoFNeoN: interpolationSchemes/{key} is "
                f"{declared[key].openfoam_str()!r}; only linear is implemented"
            )
