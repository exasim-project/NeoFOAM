# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Spec for the Ginkgo plugin: a ``solver Ginkgo`` block as NeoN's fvSolution mapper reads it.

Ginkgo's short solver names (``solver Cg``) are not typed: the mapper does not read them.
"""

from pathlib import Path

import pytest

from linear_solvers._helpers import _blocks, _case_with_p, _family_union, _saved_p, _slice
from neofoam.linear_solvers import GinkgoNative

_NATIVE_BLOCKS = ["ConfigFile", "ConfigFileControls", "NativeCg", "NativeCriteria"]


@pytest.mark.parametrize("name", _NATIVE_BLOCKS)
def test_native_block_selects_the_native_plugin(name: str) -> None:
    block = _family_union(GinkgoNative).validate_python(_blocks("ginkgoBlocks")[name])
    assert type(block) is GinkgoNative


@pytest.mark.parametrize("name", _NATIVE_BLOCKS)
def test_native_block_is_saved_as_it_was_read(name: str, tmp_path: Path) -> None:
    block = _blocks("ginkgoBlocks")[name]
    case = _case_with_p(tmp_path, block)
    assert _saved_p(_slice(f"RoundTrip{name}"), case) == block
