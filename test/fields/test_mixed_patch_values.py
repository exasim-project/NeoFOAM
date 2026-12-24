# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Activate a configured mixed patch after the reference model becomes available.

The first patch of the shared cube has four faces. Exact binary fractions
let us check each face without a tolerance. Run native code in a child
process so Foam::Time and Kokkos each initialize once.
"""

import gc
import os
import subprocess
import sys
from pathlib import Path
from weakref import ref

from neofoam.tooling.casebuild import block_mesh, copy, from_template


def test_mixed_patch_tracks_live_reference(tmp_path: Path) -> None:
    cases = Path(__file__).parent / "cases"
    system = copy(cases / "bcComparison/system", "system")
    pipeline = from_template(cases / "mixedPatch") | system | block_mesh()
    case = pipeline.build_at(tmp_path / "mixedPatch").path
    subprocess.run(
        [sys.executable, "-m", "fields.test_mixed_patch_values", case],
        cwd=cases.parents[1],
        check=True,
    )


def check_values(case: Path) -> None:
    import neon  # noqa: PLC0415 - initialize only in the worker
    import pybFoam as foam  # noqa: PLC0415 - worker only

    from neofoam import neofoam_bindings as bindings  # noqa: PLC0415 - worker only
    from neofoam.fields.mixed import load_mixed_patches  # noqa: PLC0415
    from neofoam.io.dictfile import DictFile  # noqa: PLC0415

    from .mixed_patch_solver import initialize, step  # noqa: PLC0415

    path = case / "0/T"
    (patch,) = load_mixed_patches(path)
    config = DictFile(path)
    patch.write(config)
    config.write()
    assert load_mixed_patches(path) == [patch]

    args = foam.argList(["mixedPatch", "-case", str(case)])
    time = foam.Time(args)
    runtime = bindings.create_adapter_run_time(time, os.getenv("NEON_TEST_EXECUTOR", "Serial"))

    foam_T = foam.volScalarField.read_field(runtime.mesh, "T")
    neon_T = bindings.read_scalar_volume_field(runtime, "T")

    def check(expected: list[int]) -> None:
        assert list(foam_T["xMin"]) == expected
        # The other five patches retain their zero-gradient owner values.
        reference = neon.ScalarVector(runtime.executor, expected + [300] * 20)
        assert neon.equal(neon_T.boundary_data_value(), reference), expected

    foam_T.correctBoundaryConditions()
    check([280] * 4)

    foam_ctx = initialize(case, runtime.mesh, foam_T)
    neon_ctx = initialize(case, runtime.mesh, neon_T)
    check([340, 320, 300, 320])

    for target, expected in [(350, [350, 325, 300, 325]), (320, [320, 310, 300, 310])]:
        step(foam_ctx, target)
        step(neon_ctx, target)
        check(expected)

    # The native correction keeps the last coefficients, also after context teardown.
    contexts = ref(foam_ctx), ref(neon_ctx)
    del foam_ctx, neon_ctx
    gc.collect()
    assert all(context() is None for context in contexts)
    foam_T.correctBoundaryConditions()
    neon_T.correct_boundary_conditions()
    check([320, 310, 300, 310])


if __name__ == "__main__":
    import neon  # noqa: PLC0415 - initialize only in the worker

    neon.initialize(["mixedPatch"])
    try:
        check_values(Path(sys.argv[1]))
    finally:
        neon.finalize()
