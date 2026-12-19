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
import os
import sys
import traceback
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pybFoam as pyf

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


def arg_list(name: str) -> Any:
    """The worker's ``argList``, parallel when ``_parity.Worker`` started it on several ranks."""
    return pyf.argList([name, *(arg for arg in sys.argv if arg == "-parallel")])


def faces_in_neon_order(field: Any) -> list[np.ndarray]:
    """Views of a pybFoam surface field's internal faces, then of each processor patch's."""
    boundary = field.mesh().boundary()
    patches = [str(boundary[i].name()) for i in range(len(boundary))]
    processor = [field[patch] for patch in patches if patch.startswith("procBoundary")]
    return [np.asarray(faces) for faces in (field.internalField(), *processor)]


def in_neon_order(field: Any, patches: Sequence[str] = ()) -> np.ndarray:
    """A pybFoam field's values in the layout of a NeoN field, the physical *patches* last."""
    surface = isinstance(field, (pyf.surfaceScalarField, pyf.surfaceVectorField))
    internal = faces_in_neon_order(field) if surface else [np.asarray(field.internalField())]
    return np.concatenate([*internal, *(np.asarray(field[patch]) for patch in patches)])


def _requests() -> Iterator[str]:
    """The lines of stdin: mpirun gives it to rank 0, which hands them to rank 1 in a pipe."""
    if not pyf.Pstream.parRun():
        yield from sys.stdin
        return
    pipe = Path(f"requests.{os.getppid()}")
    if pyf.Pstream.master():
        os.mkfifo(pipe)
    _wait_for_all_ranks()
    if pyf.Pstream.master():
        with pipe.open("w") as rank_1:
            for line in sys.stdin:
                rank_1.write(line)
                rank_1.flush()
                yield line
    else:
        with pipe.open() as lines:
            yield from lines


def _wait_for_all_ranks() -> None:
    pyf.gMax(pyf.scalarField([0.0]))


def serve(answer: Callable[[dict[str, Any]], Optional[np.ndarray]]) -> None:
    """Answer the JSON-line requests of a ``_parity.Worker`` until ``exit`` or end of input.

    *answer* gets the request, its ``data`` loaded; an array it returns is saved as the result.
    On two ranks both answer and rank 0 replies; one that fails ends them both, as
    the other may wait for it.
    """
    parallel = pyf.Pstream.parRun()
    suffix = f".{pyf.Pstream.myProcNo()}.npy" if parallel else ""
    if pyf.Pstream.master():
        print("#READY", flush=True)
    for line in _requests():
        request = json.loads(line)
        if request.get("exit"):
            return
        try:
            if request["data"] is not None:
                request["data"] = np.load(request["data"])
            result = answer(request)
            if result is not None:
                np.save(request["out"] + suffix, result)
            reply = {"status": "ok"}
        except Exception as exc:  # noqa: BLE001 — report to the client, keep serving
            if parallel:
                traceback.print_exc()
                os._exit(1)  # no MPI_Finalize, so mpirun ends the other rank
            reply = {"status": "error", "message": f"{type(exc).__name__}: {exc}"}
        if parallel:
            _wait_for_all_ranks()  # each has saved its result
        if pyf.Pstream.master():
            print("#RESULT " + json.dumps(reply), flush=True)
