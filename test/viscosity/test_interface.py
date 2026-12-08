# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Tests for the viscosityModel interface: spec lookup and names outside the family.

The checks every plugin family shares live in ``test/test_plugin_family_interface.py``.

Expected members are derived from the *actually registered* names and from the
discovered cases, never from string literals: adding a native model (with its
case) extends these checks automatically.
"""

# Importing the package registers the bundled natives (Newtonian).
import neofoam.viscosity  # noqa: F401
from neofoam.framework.model import ModelSpec
from neofoam.viscosity.viscosityModel import viscosityModel
from viscosity.conftest import CASES

FALLBACK_NAMES = {
    c.selection["model_name"] for c in CASES if c.selection["resolves_to"] == "fallback"
}


def test_find_spec_round_trips_registered_names() -> None:
    for name in viscosityModel.registered_names():
        spec = viscosityModel.find_spec(name)
        assert isinstance(spec, ModelSpec)
        assert spec.name == name


def test_find_spec_unknown_returns_none() -> None:
    # A fallback case's transportModel has no native spec by definition.
    for name in FALLBACK_NAMES:
        assert viscosityModel.find_spec(name) is None


def test_registered_specs_detect_true() -> None:
    for name in viscosityModel.registered_names():
        spec = viscosityModel.find_spec(name)
        assert spec is not None
        assert spec.run_detect() is True
