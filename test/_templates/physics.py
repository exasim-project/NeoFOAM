# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The physics the templates and two or more test areas share, as pipelines to compose.

A Newtonian fluid is one typed line at the template, ``configs(TransportPropertiesConfig(nu=...))``
(``neofoam.viscosity.config``), so it has no constant here. Physics one case alone uses (RAS,
LES, a dimensioned ``nu``, the VoF phases) stays a committed file of that case.
"""

from neofoam.tooling.casebuild import configs, empty
from neofoam.turbulence.config import TurbulencePropertiesConfig

#: Laminar flow: ``constant/turbulenceProperties`` with ``simulationType laminar``.
LAMINAR = empty() | configs(TurbulencePropertiesConfig(simulationType="laminar"))
