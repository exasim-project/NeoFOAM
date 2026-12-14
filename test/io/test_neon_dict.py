# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""``to_neon`` keeps each value's type and nests sub-dictionaries."""

import neon as nn

from neofoam.io import to_neon


def test_to_neon_keeps_value_types() -> None:
    d = to_neon({"solver": "CG", "maxIter": 100, "tol": 1e-6, "verbose": True}, nn.Dictionary())
    assert (
        d.get_string("solver"),
        d.get_int("maxIter"),
        d.get_double("tol"),
        d.get_bool("verbose"),
    ) == (
        "CG",
        100,
        1e-6,
        True,
    )


def test_to_neon_nests_sub_dictionaries() -> None:
    d = to_neon({"preconditioner": {"type": "Jacobi"}}, nn.Dictionary())
    assert d.subDict("preconditioner").get_string("type") == "Jacobi"
