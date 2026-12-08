# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The fvOptions dictionaries the incompressibleFluid and incompressibleVoF tests share."""

from neofoam.tooling.casebuild import Pipeline, empty, write


def source(zone: str) -> Pipeline:
    """A constant explicit momentum source ``(0 5 0)`` on the cellZone *zone*."""
    # ``volumeMode specific`` means the value is the source per unit volume, so
    # SemiImplicitSource adds it to the equation as ``eqn += Su``, i.e. shifts the matrix
    # source by ``+V*Su`` on those cells and by nothing elsewhere.
    return empty() | write(
        "system/fvOptions",
        {
            "momentumSource": {
                "type": "vectorSemiImplicitSource",
                "selectionMode": "cellZone",
                "cellZone": zone,
                "volumeMode": "specific",
                "sources": {"U": "((0 5 0) 0)"},
            }
        },
    )


def limit(zone: str) -> Pipeline:
    """A ``limitVelocity`` correction to ``max 1`` on the cellZone *zone*."""
    # A *correction*: it contributes nothing to the momentum matrix and acts only through
    # ``fvOptions.correct(U)``, by scaling U down to ``max`` in magnitude on the zone. That
    # makes it the cleanest probe for whether the correction is called at all, and whether
    # it is called *after* the momentum solve (before it, the solve would simply overwrite
    # the clamp). The file lives in ``constant/`` on purpose: fv::options searches
    # ``constant/`` first and ``system/`` second, and the solver must find it in either place.
    return empty() | write(
        "constant/fvOptions",
        {
            "velocityLimit": {
                "type": "limitVelocity",
                "selectionMode": "cellZone",
                "cellZone": zone,
                "max": 1,
            }
        },
    )
