# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The box meshes the templates, ``_cases/cpp.py`` or two or more test areas share.

Each is a :func:`~neofoam.tooling.casebuild.box` value: ``block_mesh(MESH)`` writes and
meshes it, ``write("system/blockMeshDict", MESH)`` only writes it, for a case that C++ or
a worker meshes later. A box one test area alone uses stays next to its tests; a mesh
that is not one axis-aligned box stays a committed ``blockMeshDict``.

Each value reproduces the geometry of the committed dictionary it replaced: a dictionary
that scaled its vertices (``scale 0.1``) gives ``dims`` as the same products
(``0.1 * 0.1``), so the points are the same doubles.
"""

from pathlib import Path

from neofoam.tooling.casebuild import (
    SIDES,
    BoxMesh,
    Patch,
    Pipeline,
    Side,
    Step,
    block_mesh,
    box,
    copy,
    empty,
    write,
)

#: Laminar 1 x 0.5 x 0.5 duct of 16 x 8 x 8 cells: inlet at x = 0, outlet at x = 1.
LAMINAR_DUCT = box(
    n=(16, 8, 8),
    dims=(1.0, 0.5, 0.5),
    patches={
        "inlet": Patch("xMin"),
        "outlet": Patch("xMax"),
        "walls": Patch("yMin", "yMax", "zMin", "zMax", type="wall"),
    },
)

#: Unit cube of 3 x 3 x 3 cells, inlet at x = 1 and outlet at x = 0: the RAS and LES
#: templates and the C++ ``setup_backwardDdt``.
RAS_CUBE = box(
    n=(3, 3, 3),
    dims=(1.0, 1.0, 1.0),
    patches={
        "fixedWalls": Patch("yMax", "yMin", "zMin", "zMax", type="wall"),
        "inlet": Patch("xMax"),
        "outlet": Patch("xMin"),
    },
)

#: The lid-driven cavity's patches: the lid at y = max, one cell thick in z.
_CAVITY_PATCHES = {
    "movingWall": Patch("yMax", type="wall"),
    "fixedWalls": Patch("xMin", "xMax", "yMin", type="wall"),
    "frontAndBack": Patch("zMin", "zMax", type="empty"),
}

#: Lid-driven cavity, 0.1 x 0.1 x 0.1 m in 20 x 20 x 1 cells.
CAVITY_20X20 = box(n=(20, 20, 1), dims=(0.1, 0.1, 0.1), patches=_CAVITY_PATCHES)

#: Lid-driven cavity, 0.1 x 0.1 x 0.01 m in 3 x 3 x 1 cells; blockMesh numbers its cells
#: with ``x`` fastest.
CAVITY_3X3 = box(n=(3, 3, 1), dims=(0.1, 0.1, 0.1 * 0.1), patches=_CAVITY_PATCHES)

#: The cavity as a 0.1 m cube of 5 x 5 x 5 cells with the z sides walls too: the C++
#: ``setup_ddtCorr``.
DDT_CORR_CUBE = box(
    n=(5, 5, 5),
    dims=(0.1, 0.1, 0.1),
    patches={
        "movingWall": Patch("yMax", type="wall"),
        "fixedWalls": Patch("xMin", "xMax", "yMin", "zMin", "zMax", type="wall"),
    },
)


#: Every side of a box in one ``walls`` patch, in the order the committed operator meshes
#: listed them: the ``patches`` of the operator cubes and the VoF closed rows.
ONE_WALL = {"walls": Patch("zMin", "zMax", "yMax", "xMin", "xMax", "yMin", type="wall")}

#: The meshes of the operator and VoF parity tests: two unit cubes and a non-orthogonal box.
#: The last one runs on two ranks (:data:`TWO_RANKS`).
PARITY_MESHES = ["cartesian_nx5", "cartesian_nx20", "sheared", "sheared_np2"]

#: The suffix of a parity mesh that ``_parity.WorkerPool`` decomposes in two along x.
TWO_RANKS = "_np2"


def simple_decomposition(ranks: int, coeffs: dict[str, object]) -> Step:
    """The ``simple`` decomposition into *ranks* subdomains with *coeffs* (``n``, ``transform``)."""
    return write(
        "system/decomposeParDict",
        {"numberOfSubdomains": ranks, "method": "simple", "coeffs": coeffs},
    )


def parity_mesh(name: str, cases_dir: Path) -> Pipeline:
    """Write and mesh one of :data:`PARITY_MESHES`, all its sides in one ``walls`` patch.

    Any other name is a test area's own mesh, ``<cases_dir>/<name>/blockMeshDict``.
    """
    if name.endswith(TWO_RANKS):
        one_rank = parity_mesh(name.removesuffix(TWO_RANKS), cases_dir)
        return one_rank | simple_decomposition(2, {"n": "(2 1 1)"})
    if name.startswith("cartesian_nx"):
        n = int(name.removeprefix("cartesian_nx"))
        return empty() | block_mesh(box(n=(n, n, n), dims=(1.0, 1.0, 1.0), patches=ONE_WALL))
    mesh = cases_dir / name / "blockMeshDict"
    if name == "sheared":
        mesh = Path(__file__).parent / "sheared_box" / "system" / "blockMeshDict"
    return empty() | copy(mesh, "system/blockMeshDict") | block_mesh()


#: Unit square of 4 x 4 x 1 cells (centres at 0.125 ... 0.875), ``walls`` and an ``empty``
#: ``frontAndBack``: the preprocess setFields box and the VoF dam-break box.
UNIT_SQUARE_4X4 = box(n=(4, 4, 1), dims=(1.0, 1.0, 1.0))


def scalar_square(n: int, size: float = 1.0) -> BoxMesh:
    """The Laplacian test square: *size* wide, ``0.1 * size`` thick, in n x n x 1 cells."""
    return box(
        n=(n, n, 1),
        dims=(size, size, 0.1 * size),
        patches={
            "fixedWalls": Patch("yMax", "xMin", "xMax", "yMin", type="wall"),
            "frontAndBack": Patch("zMin", "zMax", type="empty"),
        },
    )


def unit_cube(cells: tuple[int, int, int], walls: tuple[Side, ...]) -> BoxMesh:
    """The unit cube of *cells* cells, each side its own patch; the sides *walls* are walls."""
    return box(
        n=cells,
        dims=(1.0, 1.0, 1.0),
        patches={side: Patch(side, type="wall" if side in walls else "patch") for side in SIDES},
    )


#: The turbulence base: unit cube of 8 x 8 x 8 cells, only zMin a wall (for wallDist).
TURBULENCE_CUBE = unit_cube((8, 8, 8), ("zMin",))
