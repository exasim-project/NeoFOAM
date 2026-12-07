# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""multiRun's output: each region's into ``log.<region>``, multiRun's own to stdout."""

import ctypes
import os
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


@contextmanager
def mpi_output(path: Path, root: bool) -> Iterator[tuple[TextIO, TextIO]]:
    """Under MPI: a region's ``root`` process's stdout and stderr into the file ``path``.

    Yields the stdout and stderr the process had, multiRun's own; another process of
    the region keeps them.
    """
    if not root:
        yield sys.stdout, sys.stderr
        return
    # each region runs in processes of its own: a process's fds are its region's alone
    _flush_all()
    kept = os.dup(1), os.dup(2)
    log = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    os.dup2(log, 1)
    os.dup2(log, 2)
    os.close(log)
    streams = (
        open(kept[0], "w", buffering=1, closefd=False),
        open(kept[1], "w", buffering=1, closefd=False),
    )
    try:
        yield streams
    finally:
        _flush_all()
        for stream in streams:
            stream.close()
        os.dup2(kept[0], 1)
        os.dup2(kept[1], 2)
        os.close(kept[0])
        os.close(kept[1])


def _flush_all() -> None:
    """Flush Python's and C's stdio buffers, before the fds under them change."""
    sys.stdout.flush()
    sys.stderr.flush()
    # std::cout writes through C's stdout: its buffer holds what is not yet written
    ctypes.CDLL(None).fflush(None)
