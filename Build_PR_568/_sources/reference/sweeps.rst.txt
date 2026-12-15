Parameter sweeps
================

``neofoam.tooling.workflow.sweep.Sweep`` turns named variants of a solver's configs
into a runnable Snakemake workflow directory (``sweep.csv``, ``params.yaml``,
``Snakefile``, ``sweep.meta.json``, ``configs/``). Each dimension of ``params.yaml``
is a config class's snake-case name (the reserved ``mesh`` dimension maps config
names to payloads); a case is one variant per dimension:

.. code-block:: python

    Sweep(
        dimensions={
            "mesh": {"n64": {"block_mesh_dict_config": {"blocks": [{"cells": [64, 1, 64]}]}}},
            "neo_n_control_config": {"Serial": {"executor": "Serial"}, "GPU": {"executor": "GPU"}},
        },
        solver_name="incompressibleFluidNeoN",
        base_case="case",
        classes=config_classes_by_name(resolve_solver("incompressibleFluidNeoN")),
        enabled=["all", "setup_mesh", "blockMesh", "setup", "solve"],
        merge=True,
        includes=["verify.smk"],
        targets=["report.md"],
    ).export("results/executors")

The pipeline is ``setup_mesh → blockMesh [→ snappyHexMesh → checkMesh]`` once per
mesh variant, then ``setup → solve`` once per case; ``setup`` also runs the base
pipeline's case-level tools (:doc:`preprocessing`). ``solve`` calls
``neofoam solver <cmd>``, the solver's name lowercased.

Replace or merge
----------------

By default a payload *replaces* its config: the keys it omits get their defaults, so
every variant carries the whole config (UI sweeps do). With ``merge=True`` (recorded
as ``"merge": true`` in ``sweep.meta.json``, ``MERGE = True`` in the ``Snakefile``)
each payload is laid over the base case's config, at export (validation) and at
setup: mappings merge per key, lists of mappings of equal length per item, every
other value replaces. ``{executor: GPU}`` then changes one ``controlDict`` entry and
``{blocks: [{cells: [64, 1, 64]}]}`` only the cell counts. The base dicts are read
through OpenFOAM, which expands ``#include`` and ``$var``, so a rewritten file holds
their values; a mesh variant's mini-case copies only ``controlDict``, ``fvSchemes``,
``fvSolution``, ``blockMeshDict`` and ``snappyHexMeshDict``, so those must not
include other files.

Extra rule files
----------------

``includes`` adds ``include:`` lines (absolute paths) after the packaged rules, and
``targets`` adds files to the ``all`` rule, so one ``snakemake`` call also runs a
workflow that consumes the cases (checks, plots, a report). Both are recorded in
``sweep.meta.json``. An included file shares the ``Snakefile``'s namespace; its
contract is:

- ``cases`` — the case names, in ``sweep.csv`` order;
- ``cases/{case}/done`` — written by ``solve`` once case ``cases/{case}/`` is solved;
- ``sweep.csv`` / ``params.yaml`` — each case's variant per dimension;
- ``SOLVER``, ``BASE_CASE``, ``FINAL_PATTERN`` — the solver name, the base case path
  and the per-case target of ``all``.

.. code-block:: python

    rule report:
        input: expand("cases/{case}/done", case=cases)
        output: "report.md"
        shell: "python -m my_package.report {input} > {output}"
