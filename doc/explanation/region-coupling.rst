Region coupling
===============

A multi-region case (``multiRun``) runs one solver per region, each with its own
graph and time loop on its own thread. Regions share nothing but a
**comm channel**, point to point; coupled ports exchange data over it.

.. list-table::
   :header-rows: 1

   * - part
     - owns
   * - coupled instance (``@coupled``: a boundary condition, a source)
     - what it sends and receives, a data model each, in the mesh order of its
       location; no patch, geometry or context.
   * - location (``Patch(name)``, ``Cells()``, ``Global(name)``)
     - the part of the mesh, and so the geometry: face centres and areas, cell
       centres and volumes, from the region's ``MeshGeometry``.
   * - solver
     - its coupling model, ``ctx.models["coupling"] = Participant(self.coupling,
       geometry, fields)``, and the binding of its instances,
       ``coupling(ctx).add(Patch("top"), bc)``: a **port**.
   * - case (``system/coupling.yaml``)
     - the **field ports** (``ports``), the **exchanges** (pairs of ports and
       their mapping) and the **coupling loops** (``couplings``).
   * - framework
     - one coupling op ``<region>.<loop>`` per loop of a region, placed in the
       region's graph; the loop's last region (its **leader**) decides
       convergence.
   * - ``multiRun``
     - reads ``participants`` and the case file, creates the comm channel, runs
       every region on its own thread (under ``mpirun``: on its own processes).

Regions that exchanges connect form a **group**; its last region in
``participants`` order agrees the time step. Each region is a mesh region of
the case, in OpenFOAM's multi-region layout (as ``chtMultiRegionFoam`` and
``foamMultiRun`` read it): its files are ``constant/<region>/`` (with
``polyMesh``), ``0/<region>/`` and ``system/<region>/`` (``fvSchemes``,
``fvSolution``); the case has one ``system/controlDict``, and a region writes
``<time>/<region>/`` and ``postProcessing/<region>/``. A case with a region's
files in ``<region>/`` is refused, naming this layout.

While a region has no ``constant/<region>/polyMesh`` yet, ``multiRun`` first runs
the case's ``system/preprocess.yaml`` once on the case root, e.g. blockMesh,
snappyHexMesh and ``splitMeshRegions``, which writes one mesh region per cellZone
(see :doc:`../reference/preprocessing`). A rerun keeps the mesh; removing it
meshes the case again; without the file nothing changes.

The coupled instance
--------------------

.. code-block:: python

    class WallTemperature(FaceData):     # one row per face of a Patch
        T: Array


    class WallHeatFlux(FaceData):
        q: Array


    @coupled
    class CoupledHeatFlux(ConductionPatch):
        @coupled.sends
        def wall_temperature(self) -> WallTemperature: ...

        @coupled.receives
        def heat_in(self, data: WallHeatFlux) -> None: ...   # already mapped


    # solver init
    coupling(ctx).add(Patch("top"), CoupledHeatFlux(...))

The annotations are the declaration (string annotations resolve, so
``from __future__ import annotations`` is fine). A class sends, receives or
both, each data field once; ``@coupled`` checks this as the class is defined.
The base class names the entity of a row: ``FaceData`` lives on a ``Patch``,
``CellData`` on ``Cells``, ``ValueData`` (``Scalar`` fields) and ``ProbeData``
(a row per probe point) on a ``Global``. Instances bound to one location merge
into its port. ``add`` raises ``ValueError`` when no exchange connects the port;
at start-up an array with another row count than its location raises.
``test/solver/multiRun/test_dirichlet_neumann_slabs.py`` couples two slabs this
way (``test/solver/multiRun/slab_solver.py``).

**Field ports.** A region's field on a location needs no Python: the case
names it, and the solver's ``FieldAccess`` reads or writes it. ``direction``
is ``out`` (read, the default), ``in`` (write) or ``inout``; an exchange of two
field ports connects ``out`` to ``in`` or ``inout`` to ``inout``, and a field
on a location is written by one port (checked as the file loads).

.. code-block:: yaml

    ports:
      fluid:
        - {name: T_out, field: T, patch: outlet}             # Patch("outlet"), out
        - {name: T_cells, field: T}                          # the cells
        - {name: U_in, field: U, patch: inlet, direction: in}

The case file
-------------

.. code-block:: yaml

    exchanges:
      - {name: wall-T, ports: {fluid: wall, solid: right}}   # mapping: nearest-neighbor
      - {ports: {fluid: inlet, pipe: outlet}, mapping: identity}   # name: fluid-pipe
      - {name: mean, ports: {fluid: T_out, controller: T}, mapping: area-mean}
    couplings:                       # outer to inner; each exchange in exactly one
      - name: wall                   # the ops <region>.wall
        scheme: serial               # serial (default) | parallel
        maxIterations: 50            # default 100
        exchanges:
          - {name: wall-T, acceleration: {type: aitken, relaxation: 0.5}}
          - fluid-pipe               # a plain name: no acceleration
        convergence:                 # every measure must hold; data: a data field
          - {type: relative, data: T, limit: 1.0e-6}
          - {type: relative, data: q, limit: 1.0e-6}
        wraps:                       # per region; default: the whole time step
          fluid: {operations: [solve_T]}
          pipe: {operations: [inner_loop]}   # a loop, held whole
    commChannelTimeout: 600          # seconds; 0 or null: no timeout (default on threads)

``wraps`` places the loop's op around the named operations and everything
downstream of them; without it the op wraps the body of the loop before it, or
the whole time step. ``mapping``, ``acceleration`` and ``convergence`` name a
strategy of the families ``CouplingMapping``, ``CouplingAcceleration`` and
``CouplingConvergence`` by ``type``, with its options.

An exchange pairs what one port sends with what the other receives by the data
models' field names, one message per model; each direction needs a pair. The
mapping moves a model between the locations' entities:

.. list-table::
   :header-rows: 1

   * - mapping
     - maps
   * - ``nearest-neighbor`` (default), ``identity``
     - faces to faces, cells to cells (``identity``: also values)
   * - ``area-mean``, ``area-integral``
     - a patch's faces to one value, weighted by the face areas
   * - ``volume-mean``, ``volume-integral``
     - the cells to one value, weighted by the cell volumes
   * - ``uniform``
     - one value to every face or cell
   * - ``probe`` (``{type: probe, points: [[x, y, z], ...]}``)
     - the cells nearest each point to a row each (``ProbeData``)

The value mappings take scalar fields only. A region's data field (``T``,
``q``) is in at most one coupling loop.

**Serial or parallel.** Parallel: a port receives what its partner sent in the
iteration before. Serial: from a region that steps before its own, what it sent in
the same iteration, so a serial iteration waits for the partner's whole iteration. Hence a
serial coupling loop may neither enclose a loop coupling two of its regions
nor hold their time step: place it around named operations or make it
parallel. A steady region has no time step, so a serial loop may wrap it whole.

**One acceleration over all exchanges.** An acceleration per exchange relaxes that
exchange's streams alone, blind to how the other interfaces move them: where one
region touches several interfaces, each acceleration takes the others' changes for
its own. ``acceleration`` on the loop instead relaxes the carried data of all its
exchanges as one vector, the loop's interface quasi-Newton (IQN-ILS, Degroote et
al., as in preCICE), which then fits the cross terms too:

.. code-block:: yaml

    couplings:
      - name: cht
        exchanges: [air-pcb, air-heatSink, pcb-heatSink]   # no per-exchange acceleration
        acceleration: {type: iqn-ils, initial-relaxation: 1.0, time-windows-reused: 10,
                       data: [T]}
        convergence:
          - {type: relative, data: T, limit: 1.0e-7}

A loop has one or the other (checked at load). Any ``CouplingAcceleration`` works
there, but only a multi-dimensional one (IQN-ILS) gains from it. The carried data is
what the scheme relaxes: serial, the streams from later-stepping regions to earlier
ones; parallel, all of them. ``iqn-ils`` is preCICE's own ``IQNILSAcceleration``
(``neofoam.precice_algorithms``, NeoFOAM built with
``NEOFOAM_WITH_PRECICE_ALGORITHMS``) with its options and defaults: each data field
of each stream is a preCICE data, so the ``residual-sum`` preconditioner scales each
stream's ``T`` (K) and ``q`` (W/m^2) by its own residual; ``filter`` (QR1, QR2, QR3)
drops the near linearly dependent columns; ``time-windows-reused`` keeps the columns
of past time steps; ``initial-relaxation`` is the first time step's first
relaxation. ``data`` names the primary data, the others follow: on Robin interfaces
accelerate ``T`` only, since a side's ``kDelta`` does not depend on the partner's
temperature (constant in a solid and in an energy-only fluid loop), so its residual
is zero and would only feed the preconditioner zero sub-vectors.
``test_three_blocks_iqn`` (three blocks, two Robin interfaces, steady steps) needs
6 and 4 iterations against 131 and 36 unaccelerated, 122 and 43 with Aitken per
exchange, 126 and 38 with an IQN-ILS per exchange. On board_cooling (nine interfaces,
1 ms steps, limit 1e-7) it takes Dirichlet-Neumann from 6.6 iterations per step with
Aitken to 3.2, but not the unrelaxed Robin interfaces' 4: a Robin pass alone cuts the
change about 500 times (3e-4 to 7e-7 in the second iteration), which IQN-ILS's first
quasi-Newton step, even with past time steps' columns, does not better, so the third
iteration converges either way, then the final one. IQN-ILS only cuts the third
iteration's change from about 3e-8 to 1e-11. A Dirichlet-Neumann pass costs more
than a Robin one, so unrelaxed Robin stays the fastest there (0.82 s per step
against 1.0).

The file is checked as it loads, by the same ``check_exchanges`` as
``participant_exchanges``: unknown keys, types or options, an exchange in no loop
or in two, two exchanges or loops of one name, a port in two exchanges, a
``wraps`` region the loop does not couple, and a serial loop enclosing a loop
of two of its regions. A serial loop holding the time step is found as the
region's graph is resolved.

How it runs
-----------

.. code-block:: text

    multiRun.run()                          main thread
      CouplingConfig.participant_exchanges(...) -> ParticipantExchanges per region
      run_participants: one thread per region; the first error is raised
        |
        +-- thread "a":  instantiate(region="a", coupling=...).run()
        |     the coupling model adds a.coupling (placed by its wraps) and,
        |     transient, a.time_step between set_time_step and increment_time
        +-- thread "b" (leader): the same; its op holds the leader
                     ^
                     |   CommChannel: send / receive (source, target, tag)
                     v

**The time step.** Every region of a group sends the time step it asks for to
the leader, which sends back the smallest. Ops marked ``first`` (the time-step
ops, a solver's old-time storage) run in the first iteration of a coupling loop
only.

**An iteration.** An iteration of a coupling loop is a pass of its loop op, the
entry of ``ctx.loops`` it counts. The first loop test tells each partner what a
port sends and its geometry, checks the pairs, binds the mappings once and builds the leader. Each test then sends the ports' data, a stream per data model
(serial: to later partners at once), and the leader's decision, convergence
and acceleration (per exchange over its streams, or one over the loop's) included, comes back; on
another iteration each port receives its partner's data, mapped and validated. All
regions leave the loop on the same iteration.

**The final iteration.** Once every measure holds, the leader runs one more iteration,
the final one; the last iteration ``maxIterations`` allows is final regardless (it
warns, ``CouplingNotConvergedWarning``). ``maxIterations: 1`` is explicit
coupling: one iteration, no warning. Ops marked ``final`` (such as
``write_output``) run in the final iteration only.

**Failures.** A region that fails closes the comm channel, so none waits for it
forever. A deadlock raises ``CouplingDeadlock`` at once; if the case sets
``commChannelTimeout``, a receive also raises ``CouplingTimeout`` after that many seconds.

**Observers.** Every region reports to the execution observer from its own
thread (``coupling_exchanged``, ``coupling_iterated``, ``coupling_finished``, its
graph), so hooks must be thread safe; a hook that blocks pauses its region and
those coupled with it.

Logs
----

Each region writes its output into ``log.<region>`` in the case: OpenFOAM's and
NeoN's (``std::cout`` and ``std::cerr``: ``Info``, the banner, the linear
solves) and Python's (``print``, warnings). The regions run on threads of one
process, so ``multiRun`` installs a stream buffer in ``std::cout`` and
``std::cerr`` that hands a region thread's output to its log (the bindings'
``RegionLog``) and the other threads' to the stream it had; ``sys.stdout`` and
``sys.stderr`` do the same by a context variable. A region's ``std::cerr`` also
goes to the process's stderr: OpenFOAM's ``FatalError`` ends the process from the
region's thread, and its message must not be in the region log alone. The
process's stdout keeps ``multiRun``'s own lines: the regions it starts, a line
per coupling iteration, and the summary at the end; besides them only what the
process writes outside the regions' threads (the meshing of
``system/preprocess.yaml``, NeoN's ``Initializing NeoN`` and ``Finalizing
NeoN``)::

    multiRun: 2 regions on threads: left (heatConductionNeoN), right (heatConductionNeoN); each logs to log.<region>
    coupling right.coupling: time 1000000, iteration 1, relative change T 1.249999e-01, q 1.000000e+00, converged no
    ...
    coupling right.coupling: time 2000000, iteration 5, relative change T 7.103869e-15, q 1.616984e-13, converged yes
    multiRun summary: 2 regions in 0.38 s (coupling its/step: min / mean / max)
    region          wall [s]   solves  lin. its     coupling its/step        T min        T max    |U| min    |U| max
    left                0.02       10        43           5 / 5.0 / 5      334.375      390.625          -          -
    right               0.02       10        63           5 / 5.0 / 5      302.083      322.917          -          -

A coupling line holds the iteration's relative change of each data field
(``|current - previous| / |current|``, the largest over its streams, as the
leader measures it; ``inf`` before one is measured) and whether the loop's
convergence held. ``postProcessing/multiRun/coupling.csv`` has the same rows
(columns ``coupling, time, iteration``, a column per data field, ``converged``)
and ``postProcessing/multiRun/summary.json`` the summary::

    {"wall_time_s": 0.38,
     "regions": {"left": {"solver": "heatConductionNeoN", "wall_time_s": 0.02,
                          "solves": 11, "linear_iterations": 43,
                          "coupling_iterations": {"steps": 2, "min": 5, "mean": 5.5, "max": 6},
                          "fields": {"T": {"min": 334.375, "max": 390.625}}}}}

``solves`` and ``linear_iterations`` count the region log's ``Solving for``
lines; ``coupling_iterations`` is ``null`` for an uncoupled region; ``fields``
has the range of ``T`` and of the magnitude of ``U`` (``magU``) in the cells at
the end, of those the region has. Under ``mpirun`` a region's root process
writes ``log.<region>`` (its file descriptors redirected; the other processes
keep their output), the leader's root writes the coupling lines, and rank 0
the files and the summary.

Each region builds a ``Foam::argList``, while OpenFOAM keeps one ``JobInfo``
per process: solvers build theirs with ``neofoam.foam.initialization.arg_list``,
which keeps the first argList's JobInfo for the process.

A NeoN solver: heatConductionNeoN
---------------------------------

``heatConductionNeoN`` solves ``dT/dt = laplacian(k/(rho cp), T) + Q/(rho cp)``
on NeoN (``constant/thermalProperties``). A patch of ``0/T`` is coupled when its
``coupled`` entry names the condition; its ``type`` is ``calculated``, so NeoN
leaves its values to the coupling:

.. code-block:: c++

    interface
    {
        type        calculated;
        coupled     coupledTemperature;   // Dirichlet side; or coupledHeatFlux
        value       uniform 350;
    }

``coupledTemperature`` takes the wall temperature and sends the heat flux
``q = k dT/dn`` into its region (``WallHeatFlux``); ``coupledHeatFlux`` takes
that flux as an explicit source in the cells of its faces and sends its wall
temperature (``WallTemperature``, both in ``neofoam.solver.regions``). The
solver binds each to ``Patch(name)``; ``NeoNGeometry``
(``neofoam.solver.neon_runtime``) gives the face centres, so the faces need not
match, and ``NeoNFields`` the field ports' access. Each region is a mesh
region of the case, beside the case's ``system/controlDict.yaml`` and
``system/coupling.yaml``.
``tutorials/heatConductionNeoN/coupledBlocks`` couples two blocks through 3
against 5 faces, serial with Aitken around ``solve_T``.

Robin (mixed) interfaces
~~~~~~~~~~~~~~~~~~~~~~~~

Instead of a Dirichlet-Neumann pair both sides can be ``coupledMixed``, as OpenFOAM's
``turbulentTemperatureCoupledBaffleMixed``: each side sends the temperature of its
cells next to the faces and their conductance ``kDelta = kappa * deltaCoeffs``
(``NearWallTemperature``), and takes the partner's as a mixed condition, reference
value the partner's ``T`` and ``valueFraction = kDelta_partner / (kDelta_partner +
kDelta_own)``, implicit in the laplacian (the binding ``set_patch_mixed_values``).
After a solve the face values are refreshed from the cells, so the written ``T`` and
the ``wallHeatFlux`` source hold the wall temperature. At convergence wall
temperature and heat flux agree on both sides; where the faces match one to one the
heat is conserved face by face. ``incompressibleFluidNeoN`` takes it too (``kDelta =
rho cp (nu/Pr + alphat) deltaCoeffs``); ``incompressibleFluid`` (OpenFOAM) does not:
pybFoam binds no ``mixed`` patch.

.. code-block:: c++

    interface { type calculated; coupled coupledMixed; value uniform 350; }  // both sides

Both sides send and receive the same data, so the interface works serial and
parallel alike, and its direction (which side is the less conductive) does not
matter. ``kDelta`` is a half cell's conductance: the scheme suits steps whose
thermal penetration ``sqrt(alpha dt)`` is a few cells or less, the usual transient
CHT. Then it converges without relaxation, typically in fewer iterations than
Dirichlet-Neumann with Aitken: board_cooling (nine interfaces, 1 ms steps) needs 4
iterations per step instead of 6.6, the buoyant CHT test case 5 instead of 7. On a
long (steady) step it converges slowly unrelaxed (``test_mixed_blocks``: 38
iterations where Aitken needs 5), and on a one-dimensional interface, where Aitken
fits the single error mode exactly, it gains nothing; Aitken still applies, to ``T``
and ``kDelta`` together, but on board_cooling it slows the mixed iteration (6.1
per step). Converge on ``T``: a mixed side sends no ``q``.

An OpenFOAM solver: incompressibleFluid
---------------------------------------

``incompressibleFluid`` runs as a region the same way: OpenFOAM reads the mesh
region (``fvMesh`` of the region), on the times of the case's
``system/controlDict.yaml``. Its
``coupledTemperature`` patch is ``fixedValue``, so the energy equation takes
the received values as the wall temperature:

.. code-block:: c++

    interface
    {
        type        fixedValue;
        coupled     coupledTemperature;
        value       uniform 310;
    }

It sends ``q = rho cp (nu/Pr + alphat) dT/dn`` into the fluid; ``rho`` and
``cp`` are entries of the Boussinesq model in ``constant/transportProperties``.
There is no Neumann or mixed side on OpenFOAM: pybFoam binds no setter for a
``fixedGradient`` or ``mixed`` patch. Neither OpenFOAM's ``fixedValue`` nor
NeoN's ``calculated`` writes the ``coupled`` entry, so both solvers wrap their
field writer's hook (``keep_coupled_entries`` in ``neofoam.solver.regions``)
and a written time restarts coupled.

What a fluid's coupling loop wraps decides what each iteration solves again; both
fluid solvers (``incompressibleFluid``, ``incompressibleFluidNeoN``) take either
(``system/coupling.yaml``):

.. code-block:: text

    wraps: {fluid: {operations: [inner_loop]}, solid: {operations: [solve_T]}}  # PIMPLE loop
    wraps: {fluid: {operations: [solve_T]}, solid: {operations: [solve_T]}}     # energy alone

``inner_loop``: every iteration repeats momentum, pressure and the energy equation
of every outer corrector, so the buoyancy of the step takes the coupled ``T``. With
``solve_T`` the energy equation leaves the PIMPLE loop: each step solves momentum and
pressure once, then the loop repeats ``solve_T`` (the energy equation, with the step's
final flux; ``TFinal`` on NeoN) and ``update_rhok``, so the buoyancy lags one time
step. Only the Boussinesq model has ``solve_T``; a region without it raises. An
iteration then costs an energy solve instead of a PIMPLE pass; take it where the
step is small against the buoyant time scale and check the difference on the case
(``test_buoyant_cht_energy_coupling`` compares both).

``tutorials/flowOverHeatedPlate`` (after preCICE's flow over a heated plate)
couples the fluid over a ``heatConductionNeoN`` plate, serial with Aitken. The
fluid as the Dirichlet side is the less stable direction: without relaxation
the iterations diverge. At ``t = 1 s`` the fluid's mean wall temperature is
303.751 K (preCICE's reference 303.774 K). Nearest-neighbor mapping between the
161 fluid and 100 plate faces does not conserve the heat: the sides differ by
0.2 %.

Regions on MPI processes
------------------------

Under ``mpirun`` each region runs on processes of its own instead of a thread
(``neofoam.solver.multiRun._launch``; mpi4py, the extra ``neofoam[mpi]``). A region
entry gives its number of processes, a plain name is one::

    participants:
      left: {solver: mySolver, processes: 2}
      right: mySolver

    mpirun -np 3 python -m neofoam.solver.multiRun

``multiRun`` tells a launch by the launcher's environment (``OMPI_COMM_WORLD_SIZE``,
``PMI_SIZE``, ``PMIX_SIZE``, ``MV2_COMM_WORLD_SIZE``, srun's ``SLURM_STEP_NUM_TASKS``).
Without one on more than one process, it runs the regions on threads and refuses a
region on more than one process: an unknown launcher would start every process as a
run of its own.

An entry may also name the region's ``executor``, which places its fields instead
of the case's ``executor`` (threaded or under ``mpirun``), e.g. the fluid on the
GPU and a solid on the CPU::

    executor: GPU
    participants:
      fluid: myFluidSolver
      solid: {solver: mySolidSolver, executor: CPU}

The regions take the ranks of ``MPI_COMM_WORLD`` in blocks, in ``participants``
order. Every region runs OpenFOAM with ``-parallel -world <region>`` on
``processor0/constant/<region>`` .. ``processor<n-1>`` (``decomposePar -region
<region>`` with ``system/<region>/decomposeParDict``; no case-level
``decomposeParDict`` when the regions run on different numbers of processes,
since every world checks its ``numberOfSubdomains``), and a NeoN region communicates on that world (a region that does not use NeoN,
like incompressibleFluid, skips that check). Rank 0 refuses a case that does
not fit the run before it starts; an error on any process aborts every process.

Decomposing stays a step of its own, so under ``mpirun`` ``multiRun`` meshes
nothing: mesh first (``neofoam preprocess .``, which runs the same
``system/preprocess.yaml``), then decompose, then run::

    neofoam preprocess .
    decomposePar -allRegions
    mpirun -np 3 python -m neofoam.solver.multiRun

Only a region's root (its rank 0) talks to other regions, over an
``MpiCommChannel`` (``neofoam.framework.coupling.comm.mpi``). Its coupling ops run on
the whole ports: the root gathers each port's geometry once and what every
process sends of a patch or the cells, and scatters what they receive; a
``Global`` port sends the root's value and every process receives it. The other
processes run a follower op that takes the root's decision, and have no comm
channel. ``close`` waits at most
``commChannelTimeout`` for the partners, naming those that did not finish; a
deadlock between processes shows only as that timeout (600 s by default). The
root gathers a port's rows in rank order, so a port of a region on more than one
process refuses the ``identity`` mapping. The
whole interface on the root is an intermediate step, before a distributed
exchange (``test/solver/multiRun/test_regions_on_processes.py``).

Extension points
----------------

.. list-table::
   :header-rows: 1

   * - to change
     - extend
   * - mapping
     - a ``CouplingMapping``: ``kinds`` (the entities it maps) and
       ``bind(source, target)`` once on both ports' ``Geometry``, returning the
       ``data -> data`` map of every iteration.
   * - backend
     - a ``MeshGeometry`` (face centres and areas, cell centres and volumes)
       and a ``FieldAccess`` (read and write a field on a location).
   * - acceleration
     - a ``CouplingAcceleration``: ``__call__(carried data, iteration) -> data``.
   * - convergence
     - a ``CouplingConvergence``: ``__call__(list of StreamChange) -> bool``.
   * - comm channel
     - a ``CommChannel`` (a Protocol): ``send`` (never blocks), ``receive``
       (blocks; in order per tag), ``close``, ``start``, ``abort``.

A strategy is a pydantic model with a ``type: Literal[...]`` that registers
with its family as its module is imported; the case file then names it:

.. code-block:: python

    @CouplingMapping.register
    class RadialBasisMapping(CouplingMapping):
        type: Literal["rbf"] = "rbf"
        support_radius: float = Field(gt=0)

        def bind(self, source, target): ...
