# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""``mpirun … python _parallel_driver.py``: incompressibleVoFNeoN on one rank of a case."""

from neofoam.solver.incompressibleVoFNeoN import run

if __name__ == "__main__":
    run(["incompressibleVoFNeoN", "-parallel"])
