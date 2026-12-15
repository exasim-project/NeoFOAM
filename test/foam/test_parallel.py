# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""One rank that raises ends the whole ``mpirun`` job with a non-zero exit.

Without :func:`~neofoam.foam.parallel.abort_parallel_run_on_uncaught_error` the
rank that raised prints its traceback and reaches ``MPI_Finalize`` in ``~argList``,
while the other rank waits in its next collective, and the job never ends.
``_failing_rank_worker.py`` builds exactly that: rank 1 raises, rank 0 waits in a
``gMax``. A collective needs real ranks, so the worker runs under ``mpirun -np 2``
on the laminar box decomposed in two. Each rank first reads ``p`` onto a NeoN runtime,
once per executor: the abort has to end a process holding device memory too. Reading
``p`` exchanges its processor-patch values, and NeoN hands device pointers to MPI unless
``NEON_FORCE_HOST_BUFFER`` is set; with an MPI that is not CUDA-aware the GPU leg then
segfaults before rank 1 raises, so the job runs with host staging.

**Timeout.** The worker meshes nothing and solves nothing; both ranks are done in a
few seconds. A job still running after ``_TIMEOUT`` hangs. Its process group is then
killed so no rank outlives the test.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
from pathlib import Path

import pytest
from _templates import LAMINAR_BOX

from neofoam.tooling.casebuild import run, write

_WORKER = Path(__file__).parent / "_failing_rank_worker.py"

#: Seconds; see the module docstring.
_TIMEOUT = 60

_DECOMPOSED_IN_TWO = (
    LAMINAR_BOX
    | write(
        "system/decomposeParDict",
        {"numberOfSubdomains": 2, "method": "simple", "coeffs": {"n": "(2 1 1)"}},
    )
    | run("blockMesh")
    | run("decomposePar")
)


@pytest.mark.parametrize("executor", ["Serial", "CPU", "GPU"])
def test_a_rank_that_raises_ends_the_mpirun_job_with_a_non_zero_exit(
    tmp_path: Path, executor: str
) -> None:
    case = _DECOMPOSED_IN_TWO.build_at(tmp_path / "decomposed").path
    job = subprocess.Popen(
        ["mpirun", "-np", "2", sys.executable, str(_WORKER), executor],
        cwd=case,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
        env={**os.environ, "NEON_FORCE_HOST_BUFFER": "1"},
        start_new_session=True,
    )

    try:
        output, _ = job.communicate(timeout=_TIMEOUT)
    except subprocess.TimeoutExpired:
        os.killpg(job.pid, signal.SIGKILL)
        output, _ = job.communicate()
        pytest.fail(f"mpirun still running after {_TIMEOUT} s:\n{output[-3000:]}")

    assert job.returncode != 0, f"mpirun exited 0:\n{output[-3000:]}"
    assert "rank 1 fails on purpose" in output
