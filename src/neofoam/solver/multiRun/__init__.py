# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""multiRun: one solver per region, on threads or MPI processes, coupled through a comm channel."""

from .multiRun import multiRun, run

__all__ = ["multiRun", "run"]
