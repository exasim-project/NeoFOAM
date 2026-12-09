# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The OpenFOAM backend: OpenFOAM's own solver and preconditioner names.

Importing it registers the plugins. A solver and a preconditioner may share a name, as
GAMG does, so each kind has its own module::

    from neofoam.linear_solvers.openfoam.solvers import GAMG
"""

# Imported for their registration of the plugins.
from neofoam.linear_solvers.openfoam import preconditioners, solvers  # noqa: F401
