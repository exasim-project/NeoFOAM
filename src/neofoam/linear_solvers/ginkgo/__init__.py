# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The Ginkgo backend: the solvers and preconditioners NeoN runs, by their Ginkgo names.

Importing it registers the plugins, one module per kind::

    from neofoam.linear_solvers.ginkgo.preconditioners import Multigrid
"""

# Imported for their registration of the plugins.
from neofoam.linear_solvers.ginkgo import preconditioners, solvers  # noqa: F401
