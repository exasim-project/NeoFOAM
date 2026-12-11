# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The JSON-line request loop and the ``sharpSphere`` field names the parity workers share."""

from __future__ import annotations

import json
import sys
from typing import Any, Callable, Optional

import numpy as np

_Op = Callable[[Optional[np.ndarray]], Optional[np.ndarray]]
_Ops = dict[tuple[str, tuple[str, ...]], _Op]

_RESULT_PREFIX = "#RESULT "

_ALPHA_FIELDS = (
    "alpha",
    "alphaFixed",
    "alphaFixedShifted",
    "alphaSmooth",
    "alphaInletOutlet",
    "alphaOutletInlet",
)


def _reply(ops: _Ops, request: dict[str, Any]) -> dict[str, str]:
    """Run one request's op, saving an array result as its ``out`` .npy."""
    try:
        data = np.load(request["data"]) if request.get("data") else None
        result = ops[(request["func"], tuple(request["args"]))](data)
        if result is not None:
            np.save(request["out"], result)
    except Exception as exc:  # noqa: BLE001 — report to the client, keep serving
        return {"status": "error", "message": f"{type(exc).__name__}: {exc}"}
    return {"status": "ok"}


def _serve(ops: _Ops) -> None:
    """Answer requests from stdin until EOF or ``{"exit": true}``."""
    for line in sys.stdin:
        if not line.strip():
            continue
        request = json.loads(line)
        if request.get("exit"):
            return
        print(_RESULT_PREFIX + json.dumps(_reply(ops, request)), flush=True)
