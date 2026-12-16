# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Whether field arithmetic results have exchanged ghost cells, per rank: ``[-parallel]``."""

from __future__ import annotations

import gc
import json
import sys
from pathlib import Path

import neon._neon as nn
import pybFoam as pyf

from neofoam import neofoam_bindings as nfb


def _run(parallel: list[str]) -> None:
    """Record the flags; all NeoN objects die with this frame, before finalize."""
    arg_list = pyf.argList(["fieldArithmeticParallelWorker", *parallel])
    run_time = pyf.Time(arg_list)
    rt = nfb.create_adapter_run_time(run_time, "Serial")
    exchanged = nfb.read_scalar_volume_field(rt, "T")
    unexchanged = nn.ScalarVolumeField(nn.SerialExecutor(), "unexchanged", rt.nf_mesh)
    flags = {
        "T": exchanged.ghosts_exchanged(),
        "unexchanged": unexchanged.ghosts_exchanged(),
        "T * T": (exchanged * exchanged).ghosts_exchanged(),
        "T + unexchanged": (exchanged + unexchanged).ghosts_exchanged(),
        "unexchanged * T": (unexchanged * exchanged).ghosts_exchanged(),
    }
    (Path.cwd() / f"flags_{pyf.Pstream.myProcNo()}.json").write_text(json.dumps(flags))


def _main() -> None:
    nn.initialize(["fieldArithmeticParallelWorker"])
    _run(sys.argv[1:])
    gc.collect()
    nn.finalize()


if __name__ == "__main__":
    _main()
