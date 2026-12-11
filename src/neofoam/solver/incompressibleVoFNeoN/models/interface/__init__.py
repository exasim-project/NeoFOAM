# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The interface of incompressibleVoFNeoN: normal and curvature from grad(alpha1)."""

from .grad_alpha import gradAlphaInterface

__all__ = ["gradAlphaInterface"]
