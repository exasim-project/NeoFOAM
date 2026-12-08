# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Tests for the momentumTransportModel interface: spec lookup and names outside the family.

The checks every plugin family shares live in ``test/test_plugin_family_interface.py``.

Expected members are derived from the *actually registered* names and from the
discovered cases, never from string literals: adding a native model (with its
case) extends these checks automatically.
"""

# Importing the package registers the bundled natives (laminar).
import neofoam.turbulence  # noqa: F401
from neofoam.framework.model import ModelSpec
from neofoam.turbulence.momentumTransport import momentumTransportModel
from turbulence.conftest import CASES

UNREGISTERED_NAMES = {
    c.selection["model_name"] for c in CASES if c.selection["resolves_to"] == "unregistered"
}


def test_every_registered_name_resolves_to_a_detecting_spec_with_a_family() -> None:
    for name in momentumTransportModel.registered_names():
        spec = momentumTransportModel.find_spec(name)
        assert isinstance(spec, ModelSpec)
        assert spec.name == name
        assert spec.run_detect() is True
        # The family is what lets selection refuse a RAS closure for an LESModel
        # entry, so a model registered without one would silently reopen that hole.
        assert momentumTransportModel.family_of(name) in ("laminar", "RAS", "LES")


def test_unregistered_names_have_no_spec_and_no_family() -> None:
    # An unregistered case's model name (e.g. Smagorinsky) is unknown to the family.
    for name in UNREGISTERED_NAMES:
        assert momentumTransportModel.find_spec(name) is None
        assert momentumTransportModel.family_of(name) is None
