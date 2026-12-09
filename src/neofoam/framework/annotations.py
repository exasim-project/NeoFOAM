# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Type markers for parameters the dependency resolver injects."""

from typing import Annotated, TypeAlias, TypeVar

__all__ = ["Model"]

_T = TypeVar("_T")

# A generic alias rather than a class with __class_getitem__: mypy then sees
# ``Model[X]`` as ``X``, and at runtime it is ``Annotated[X, "models"]``, the
# form the resolver already matches.
Model: TypeAlias = Annotated[_T, "models"]
