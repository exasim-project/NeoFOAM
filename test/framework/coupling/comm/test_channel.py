# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The tags of the coupling's messages."""

import pytest

from neofoam.framework.coupling.comm.channel import Tag


@pytest.mark.parametrize(
    ("tag", "expected"),
    [
        (Tag.data("x", "T_sink,h"), "data:x/T_sink,h"),
        (Tag.port("x"), "port:x"),
        (Tag.loop("outer", "decision"), "outer/decision"),
        (Tag.TIME_DT, "time/dt"),
    ],
    ids=["data", "port", "loop", "time_dt"],
)
def test_tag_builds_each_message_tag(tag: str, expected: str) -> None:
    assert tag == expected
