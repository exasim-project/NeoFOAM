# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""multiRun's output: each region's into ``log.<region>``, multiRun's own to stdout."""

import sys
import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any, Optional, TextIO

from neofoam import neofoam_bindings as nfb

# the region log of the region thread this context runs, none on other threads
_region_log: ContextVar[Optional[Any]] = ContextVar("neofoam_region_log", default=None)


def log_path(region: str) -> Path:
    """Where ``region`` logs: ``log.<region>`` in the case, as OpenFOAM's tutorials log."""
    return Path(f"log.{region}")


class _RegionStream:
    """``sys.stdout`` or ``sys.stderr`` while regions run on threads: a region's to its log."""

    def __init__(self, original: TextIO) -> None:
        self._original = original

    def write(self, text: str) -> int:
        log = _region_log.get()
        if log is None:
            return self._original.write(text)
        log.write(text)
        return len(text)

    def flush(self) -> None:
        log = _region_log.get()
        (log or self._original).flush()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._original, name)


@contextmanager
def threaded_output() -> Iterator[TextIO]:
    """Send the Python output of a region thread in :func:`region_output` to its log.

    Yields multiRun's own stream, the stdout the process had.
    """
    original = sys.stdout, sys.stderr
    sys.stdout = _RegionStream(original[0])
    sys.stderr = _RegionStream(original[1])
    try:
        yield original[0]
    finally:
        sys.stdout, sys.stderr = original


@contextmanager
def region_output(path: Path) -> Iterator[None]:
    """On a region's thread: its C++ and Python stdout and stderr into the file ``path``."""
    # std::cout and std::cerr are the process's: a stream buffer of the bindings hands each
    # thread's output to its own log (fd redirection would take every thread's)
    log = nfb.RegionLog(str(path))  # sends this thread's output to it until close()
    token = _region_log.set(log)
    try:
        yield
    finally:
        _region_log.reset(token)
        log.close()
        if log.failed:
            warnings.warn(
                f"the region log {path} lost output: a write into it failed", stacklevel=3
            )
