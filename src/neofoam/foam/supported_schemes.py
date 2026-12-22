# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The refusal of a ``system/fvSchemes`` entry that a hard-coded kernel does not implement."""

from typing import Optional

from neofoam.io import DictFile

__all__ = ["require_scheme", "selected_scheme"]


def selected_scheme(section: str, key: str) -> tuple[str, Optional[str]]:
    """The entry OpenFOAM reads for ``key``, itself or the section's ``default``, and its scheme.

    Reads the case in the working directory; the scheme is ``None`` when neither is there.

    Example::

        entry, scheme = selected_scheme("gradSchemes", "nHat")
    """
    schemes = DictFile("system/fvSchemes")
    name = key if schemes.found((section, key)) else "default"
    found = schemes.get[str]((section, name)) if schemes.found((section, name)) else None
    return f"{section}/{name}", found


def require_scheme(section: str, key: str, supported: str) -> None:
    """Raise ``NotImplementedError`` unless the case selects ``supported`` for ``key``.

    Call it at start-up for each scheme a NeoN kernel hard-codes; an operator that looks its
    scheme up in NeoN's factories refuses an unknown one itself.

    Example::

        require_scheme("interpolationSchemes", "interpolate(rAU)", "linear")
    """
    entry, scheme = selected_scheme(section, key)
    if scheme != supported:
        raise NotImplementedError(
            f"system/fvSchemes: {entry}, read for {key}, is {scheme!r}; "
            f"only {supported!r} is implemented on NeoN"
        )
