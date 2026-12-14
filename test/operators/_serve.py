# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The JSON-line request loop both operator workers serve on stdin."""

from __future__ import annotations

import json
import sys
from typing import Callable

import numpy as np

Op = Callable[[str, "np.ndarray | None"], "np.ndarray | None"]


def serve_ops(ops: dict[tuple[str, tuple[str, ...]], Op]) -> None:
    """Answer each stdin request with its op until an ``exit`` request or end of input."""
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        request = json.loads(line)
        if request.get("exit"):
            return
        try:
            data = np.load(request["data"]) if request.get("data") else None
            result = ops[(request["func"], tuple(request["args"]))](request.get("scheme"), data)
            if result is not None:
                np.save(request["out"], result)
            reply: dict[str, str] = {"status": "ok"}
        except Exception as exc:  # noqa: BLE001 — report to the client, keep serving
            reply = {"status": "error", "message": f"{type(exc).__name__}: {exc}"}
        print("#RESULT " + json.dumps(reply), flush=True)
