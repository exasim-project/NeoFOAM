# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The table that ends multiRun's stdout, from board_cooling's summary (air and pcb).

Under MPI a region's ranges are merged from those of its processes (``merged_ranges``).

Its air row has values as wide as their columns' fixed widths once were
(``319.561`` next to ``2.70492e-05``), which ran together in the log.

A Python region's field need not be an array: a dolfinx ``fem.Function`` is a UFL
sequence without ``__array__``, and ``np.asarray`` on it never returns. A plain
``object()`` stands in for it; the summary leaves such a field out (``-``).
"""

import re
from typing import Any

import numpy as np

from neofoam.solver.multiRun._summary import (
    RegionReport,
    field_ranges,
    merged_ranges,
    summary,
    summary_table,
)

_COUPLING_ITERATIONS = {"steps": 500, "min": 4, "mean": 6.088, "max": 9}
#: The ``summary.json`` of a board_cooling run.
SUMMARY: dict[str, Any] = {
    "wall_time_s": 1048.3146754890004,
    "regions": {
        "air": {
            "solver": "incompressibleFluidNeoN",
            "wall_time_s": 1048.093048109,
            "solves": 18264,
            "linear_iterations": 219069,
            "coupling_iterations": _COUPLING_ITERATIONS,
            "fields": {
                "T": {"min": 296.6054917633444, "max": 319.5613848543059},
                "magU": {"min": 2.7049242871681067e-05, "max": 0.996457357728629},
            },
        },
        "pcb": {
            "solver": "heatConductionNeoN",
            "wall_time_s": 1045.8455197919993,
            "solves": 3044,
            "linear_iterations": 3546,
            "coupling_iterations": _COUPLING_ITERATIONS,
            "fields": {"T": {"min": 317.8397676924799, "max": 318.4113415966603}},
        },
    },
}


def _table_lines() -> list[str]:
    return summary_table(SUMMARY).splitlines()[1:]


def test_summary_table_keeps_adjacent_values_apart() -> None:
    lines = _table_lines()

    assert [re.split(r" {2,}", line.strip()) for line in lines] == [
        ["region", "wall [s]", "solves", "lin. its", "coupling its/step"]
        + ["T min", "T max", "|U| min", "|U| max"],
        ["air", "1048.09", "18264", "219069", "4 / 6.1 / 9"]
        + ["296.605", "319.561", "2.70492e-05", "0.996457"],
        ["pcb", "1045.85", "3044", "3546", "4 / 6.1 / 9", "317.84", "318.411", "-", "-"],
    ]


def test_summary_table_right_aligns_the_columns() -> None:
    lines = _table_lines()

    ends = [[match.end() for match in re.finditer(r"\S+(?: \S+)*", line)][1:] for line in lines]
    assert ends[1] == ends[0]
    assert ends[2] == ends[0]


def test_summary_table_shows_a_field_without_array_values_as_missing() -> None:
    fields = {"T": object(), "U": np.array([[3.0, 4.0, 0.0]])}
    report = RegionReport("fenicsxSolid", 1.0, 0, 0, field_ranges(fields))

    table = summary_table(summary({"solid": report}, [], 1.0))

    row = re.split(r" {2,}", table.splitlines()[2].strip())
    assert row == ["solid", "1.00", "0", "0", "-", "-", "-", "5", "5"]


def test_merged_ranges_keeps_a_field_that_only_some_processes_have() -> None:
    parts = [
        {"T": {"min": 300.0, "max": 310.0}},
        {"T": {"min": 295.0, "max": 305.0}, "magU": {"min": 0.0, "max": 1.5}},
    ]

    assert merged_ranges(parts) == {
        "T": {"min": 295.0, "max": 310.0},
        "magU": {"min": 0.0, "max": 1.5},
    }
