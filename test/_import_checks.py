# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Import-boundary checks: what a module's source imports, and what importing it loads."""

import ast
import subprocess
import sys
from pathlib import Path


def imported_roots(path: Path) -> set[str]:
    """The top-level package of every absolute ``import x`` / ``from x import y`` in a module."""
    roots: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            roots.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None and node.level == 0:
            roots.add(node.module.split(".")[0])
    return roots


def assert_imports_without_mcp(module: str) -> None:
    """Importing ``module`` into a fresh interpreter loads neither ``neofoam.mcp`` nor fastmcp.

    A subprocess, because this session may already have imported both, and reloading
    classes in-process would break the isinstance checks of the rest of the suite.
    """
    code = (
        f"import sys, {module}\n"
        "assert not any(m.startswith('neofoam.mcp') for m in sys.modules), 'mcp leaked'\n"
        "assert 'fastmcp' not in sys.modules, 'fastmcp leaked'\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
