# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The former path of :mod:`neofoam.neon_runtime`, which neofoam_ui still imports."""

from neofoam.neon_runtime import NeoNControlConfig, ensure_neon_initialized, requested_executor

__all__ = ["NeoNControlConfig", "ensure_neon_initialized", "requested_executor"]
