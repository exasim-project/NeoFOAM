# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The ``controlDict`` entries the test cases share, and how long a case runs.

A template or case writes its whole ``controlDict`` from :data:`CONTROL`, its run keys and
every key in which it differs given on top::

    write("system/controlDict", CONTROL | {"application": "simpleFoam", "endTime": 1, ...})

A test that runs a case for a while patches the end time and the write controls with
:func:`run_for`.
"""

from typing import Optional

from neofoam.tooling.casebuild import Pipeline, empty, patch

#: The entries the ``controlDict`` of the test templates and cases share.
CONTROL: dict[str, object] = {
    "startFrom": "startTime",
    "startTime": 0,
    "stopAt": "endTime",
    "writeControl": "timeStep",
    "purgeWrite": 0,
    "writeFormat": "ascii",
    "writePrecision": 16,
    "writeCompression": "off",
    "timeFormat": "general",
    "timePrecision": 6,
    "runTimeModifiable": False,
}

#: The ``controlDict`` of the parity cases, which are never run; with 17 significant digits
#: the fields round-trip unchanged, so both backends read the same doubles.
PARITY_CONTROL = CONTROL | {
    "application": "none",
    "endTime": 1,
    "deltaT": 1,
    "writeInterval": 1,
    "writePrecision": 17,
    "timePrecision": 16,
}


def run_for(end_time: float, every: Optional[float] = None, **more: object) -> Pipeline:
    """Run the case to *end_time*, writing every *every* seconds (only at the end without it).

    The write times adjust to the time step (``writeControl adjustable``) and the fields have
    16 digits, double precision; *more* sets other ``controlDict`` entries::

        from_template(PITZDAILY) | block_mesh() | run_for(0.01, deltaT=1e-4)
    """
    write_interval = end_time if every is None else every
    controls = {
        "endTime": end_time,
        "writeControl": "adjustable",
        "writeInterval": write_interval,
        "writePrecision": 16,
    }
    return empty() | patch("system/controlDict", {**controls, **more})
