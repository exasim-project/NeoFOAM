# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The worker side of ``_parity.Worker``: a persistent worker ends with ``serve(answer)``."""

from __future__ import annotations

import json
import sys
from collections.abc import Callable
from typing import Any, Optional

import numpy as np


def serve(answer: Callable[[dict[str, Any]], Optional[np.ndarray]]) -> None:
    """Answer the JSON-line requests of a ``_parity.Worker`` until ``exit`` or end of input.

    *answer* gets the request, its ``data`` loaded; an array it returns is saved as the result.
    """
    print("#READY", flush=True)
    for line in sys.stdin:
        request = json.loads(line)
        if request.get("exit"):
            return
        try:
            if request["data"] is not None:
                request["data"] = np.load(request["data"])
            result = answer(request)
            if result is not None:
                np.save(request["out"], result)
            reply = {"status": "ok"}
        except Exception as exc:  # noqa: BLE001 — report to the client, keep serving
            reply = {"status": "error", "message": f"{type(exc).__name__}: {exc}"}
        print("#RESULT " + json.dumps(reply), flush=True)
