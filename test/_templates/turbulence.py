# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The turbulence setup the templates and two or more test areas share, as pipelines to compose.

RAS and LES stay committed files of the cases that use them. :data:`LAMINAR` is a plain dict,
not ``TurbulencePropertiesConfig``: ``_cases/cpp.py`` imports the templates in the C++ CI jobs,
which have no NeoN bindings, and ``neofoam.turbulence`` needs them.
"""

from neofoam.tooling.casebuild import empty, write

#: Laminar flow: ``constant/turbulenceProperties`` with ``simulationType laminar``.
LAMINAR = empty() | write("constant/turbulenceProperties", {"simulationType": "laminar"})
