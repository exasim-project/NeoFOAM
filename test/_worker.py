# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The worker side of ``_helpers.run_worker`` and ``_parity.Worker``.

A worker runs in the case directory (``_helpers.run_worker`` sets it as the working
directory) and ends with ``emit(result)``; the test gets ``result`` back as a dict::

    from _worker import emit, internal

    emit({"alpha": internal(ctx.fields["alpha1"])})

A persistent worker of ``_parity.Worker`` ends with ``serve(answer)`` instead.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, Optional

import numpy as np

#: The file :func:`emit` writes in the case.
RESULT = "result.json"


def internal(field: Optional[Any]) -> Optional[list[Any]]:
    """A field's internal values as a JSON list (``None`` stays ``None``)."""
    if field is None:
        return None
    values: list[Any] = np.asarray(field.internalField()).tolist()
    return values


def emit(result: Mapping[str, Any]) -> None:
    """Write *result* for ``_helpers.run_worker`` to read."""
    (Path.cwd() / RESULT).write_text(json.dumps(result, indent=1))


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
