# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""End to end: an MCP client lists and calls the study tool of the real server over stdio.

The server runs as ``python -m neofoam.mcp.server`` in a subprocess (the stdio entry
point an MCP client launches), and the official ``mcp`` client (``ClientSession`` over
``stdio_client``) talks to it, once, in a module fixture (starting the server costs
seconds). The tools' answers are tested in ``test_tools.py``; here only the transport:
the listing, and a refused study (its ``solve`` table names a mesh no mesh run has)
coming back as a tool error.
"""

import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("fastmcp")
mcp = pytest.importorskip("mcp")

from mcp.client.stdio import StdioServerParameters, stdio_client  # noqa: E402

MESH_STUDY = Path(__file__).parents[1] / "tooling" / "study" / "cases" / "mesh_study"


async def _calls(workdir: Path) -> dict[str, Any]:
    study = json.loads((MESH_STUDY / "study.json").read_text())
    study["workflows"]["solve"]["table"] = "unknown_mesh.csv"
    server = StdioServerParameters(
        command=sys.executable, args=["-m", "neofoam.mcp.server"], env=dict(os.environ)
    )
    async with stdio_client(server) as (read, write):
        async with mcp.ClientSession(read, write) as session:
            await session.initialize()
            return {
                "tools": await session.list_tools(),
                "invalid": await session.call_tool(
                    "study_export",
                    {"study": study, "workdir": str(workdir), "study_dir": str(MESH_STUDY)},
                ),
            }


@pytest.fixture(scope="module")
def session(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    return asyncio.run(_calls(tmp_path_factory.mktemp("work")))


def test_stdio_server_lists_the_study_tool(session: dict[str, Any]) -> None:
    assert "study_export" in {tool.name for tool in session["tools"].tools}


def test_stdio_study_export_reports_an_unknown_mesh_as_a_tool_error(
    session: dict[str, Any],
) -> None:
    assert session["invalid"].isError
    assert "'n80' is not one run of ['hex', 'tet']" in session["invalid"].content[0].text
