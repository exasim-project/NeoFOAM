# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""preCICE as a coupling backend: a region of a case runs as one preCICE participant."""

from .backend import PreciceBackend, PreciceCouplingOp

__all__ = ["PreciceBackend", "PreciceCouplingOp"]
