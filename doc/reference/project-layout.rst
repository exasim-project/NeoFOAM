Project layout
==============

Where to find things in the ``neofoam`` package (``src/neofoam/``). Everything
is **config-driven**: a case is a set of validated pydantic configs that
serialize to OpenFOAM/JSON/YAML files. Each entry below is a one-line map; follow
the linked reference pages for the full API.

``io/``
    Binds config classes to files (``BaseConfig`` + ``@IOStrategy``), writes and
    deep-merges case files, and exposes the frontend-agnostic config-introspection
    surface (``schema.py``).

``fields/``
    Boundary-condition types, ``FieldValue`` scalar/vector values, and the
    synthesised ``0/<name>`` field schemas.

``foam/``
    ``fvSchemes``/``fvSolution`` config builders, the typed ``fvSolution``
    algorithm blocks (``PIMPLE``/``PISO``/``SIMPLE``), and FoamFile helpers.

``framework/``
    The Spec/Runtime core — see :mod:`neofoam.framework`.

    - ``model/`` — ``ModelSpec``/``Model``, the decorator-driven model definition
      and its runtime. See :mod:`neofoam.framework.model`.
    - ``solver/`` — ``SolverSpec``/``Solver``, core/optional model selection and
      the case-free config schema; a runtime of a region solves that region
      (``instantiate(region=..., coupling=...)``). See :mod:`neofoam.framework.solver`.
    - ``initialization/`` — staged init (load → resolve → build) via ``InitStep``
      and ``InitializerBuilder``. See :mod:`neofoam.framework.initialization`.
    - ``graph/`` — operation-graph sort, resolution, validation, and
      visualization, and the loops that wrap fields (``wrapping``). See
      :mod:`neofoam.framework.graph`.
    - ``coupling/`` — ``@coupled`` instances on their locations (``coupled``,
      ``data``, ``location``), field ports, the case's ``system/coupling.yaml``
      (``config``), the ``Exchange`` of two ports and the ``CouplingLoop``\ s
      (``exchanges``), a region's ``Participant`` (``model``), the loop op and
      its leader (``loop/``), the ``CommChannel`` between regions
      (``comm/``) and the mapping, acceleration and convergence families
      (``strategies/``). See :mod:`neofoam.framework.coupling`.
    - ``validation/`` — case-correctness checks: a registry of isolated checks
      with a structurally honest ``ok``.

``algorithms/solution_loop/``
    The pure-Python time loop, with an injectable constraint list and a named
    measurement registry; time-step rules are opt-in models.

``solver/incompressibleFluid/``
    The reference solver: its ``SolverSpec``, field wiring, and the
    PIMPLE/viscosity/turbulence/boussinesq/adaptiveTimeStep models.

``solver/multiRun/``
    Several solvers, one per region, in one case: ``system/controlDict.yaml``
    lists ``participants``, each region is a mesh region of the case
    (``constant/<region>``, ``system/<region>``, ``0/<region>``), and every region
    runs on its own thread; ``system/coupling.yaml`` lists the
    ``exchanges`` and ``couplings`` (its schema: ``framework/coupling/config.py``).

``solver/regions.py``
    What the solvers share to run as the regions of a ``multiRun`` case, such as
    the case's ``system/controlDict.yaml`` (``ControlDictConfig``), so a
    single-region solver does not import ``multiRun``.

``solver/vtkhdf_output.py``
    A region's VTKHDF output beside its time directories, the ``vtkhdf`` block of
    ``system/controlDict.yaml``, written by NeoN's ``neon.vtkhdf``: see :doc:`vtkhdf-output`.

``lifecycle.py``, ``mpi.py``
    What a process starts once and ends at exit, in reverse order: an entry's
    ``init`` and ``teardown`` (``register``). MPI is the first entry (``mpi.py``,
    through mpi4py), so it is finalized last, after the communicators
    (``register_comm``); OpenFOAM argLists made while MPI is initialized are kept
    until then.

``turbulence/``
    The momentum-transport plugin family: the bundled models (``models/``) and
    ``select_turbulence_model``, which builds the native-NeoN or the pybFoam
    fallback handle.

``viscosity/``
    The ``viscosityModel`` plugin family (native ``newtonian``), with a fallback to
    pybFoam's ``singlePhaseTransportModel``.

``tools/``
    Solver-agnostic preprocessing tools (``blockMesh``, ``snappyHexMesh``,
    ``checkMesh``, ``setFields``, ``surfaceTransformPoints``, ``splitMeshRegions``,
    ``restore0Dir``, ``potentialFoam``), their registry, and the ``system/preprocess.yaml`` runner behind
    ``neofoam preprocess`` and ``multiRun``.

``telemetry/``
    Opt-in OpenTelemetry performance tracing (``telemetry`` extra) and the trace
    reports behind ``neofoam telemetry``.

``cli/``
    The Typer app behind the ``neofoam`` command — see :doc:`cli`.

``mcp/``
    The frontend-neutral tool layer: case-free ``f(solver, ...)`` functions returning
    pydantic DTOs (``tools.py``, ``dto.py``), the solver registry, and the FastMCP
    server behind ``neofoam mcp serve``. The case wizard of ``neofoam_ui`` calls the same
    functions.

``core/``
    ``PluginSystem`` — discriminated registries for constraints, time-integration
    regimes, and model families.

``postprocess/``
    In-situ post-processing: a case declares *tables* (a source, pipeline nodes
    and a write cadence) in ``system/postProcess.yaml`` or ``system/postProcess.py``
    and the ``postProcess`` model appends them to ``postProcessing/<name>.csv``
    while the solver runs (wired into ``incompressibleFluid``,
    ``incompressibleVoF`` and ``incompressibleFluidNeoN``; on the NeoN backend
    only the ``internal`` source works, see :doc:`postprocessing`).
    The data contract (``node.py``), the two front doors (``config.py``,
    ``script.py``) and the table registry stay at the top level;
    the plugins are grouped into ``postprocess/nodes/`` (selectors, binning,
    field functions, aggregators, row output, debug), ``postprocess/sources/``
    (cell/patch/probe fields, sampled surfaces, solver residuals, and the
    geometry adapters they hand the nodes) and ``postprocess/writers/`` (the
    ``TableWriter`` interface and the CSV writer a table gets by default).
    See :doc:`postprocessing`.

``preprocess/``
    Pre-processing: a case declares a default per field plus a list of regions in
    ``system/setFields.yaml`` or ``system/setFields.py`` and the ``setFields``
    tool writes the values into the case's ``0/`` fields before the run. The
    regions are the post-processing selectors, imported from ``postprocess/``.
    The two front doors (``config.py``, ``script.py``) are pure numpy;
    ``apply.py`` is the one module that touches pybFoam, which is what makes the
    tool pybFoam-only. See :doc:`preprocessing`.

``tooling/``
    The "above the library" layer: the stdlib-only ``Workspace`` path sandbox and
    other frontend/trust-boundary concerns.

    - ``casebuild/`` — pipe-composed case construction (``from_template(...) | step``)
      and, with ``Pipeline.over(table)``, workflows run once per table row.
    - ``study/`` — parameter studies: workflows chained into stages (``&``, ``>>``)
      and a final function, exported as a Snakefile (``Study.export``) and run by
      Snakemake (``Study.run``); ``{study_dir}`` in a ``run`` arg is the study's folder.
