# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The op table both operator workers serve: ``(func, args)`` to a function of scheme and data."""

from __future__ import annotations

from typing import Callable

import numpy as np
from _worker import serve

Op = Callable[[str, "np.ndarray | None"], "np.ndarray | None"]


def serve_ops(ops: dict[tuple[str, tuple[str, ...]], Op]) -> None:
    """Answer each request of the tests with its op."""
    serve(
        lambda request: ops[(request["func"], tuple(request["args"]))](
            request["scheme"], request["data"]
        )
    )
