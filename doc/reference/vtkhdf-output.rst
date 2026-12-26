VTKHDF output
=============

A case asks for VTKHDF output with a ``vtkhdf`` block in ``system/controlDict.yaml``;
each region then writes its fields as VTKHDF beside its OpenFOAM time directories,
and one file joins all regions for ParaView, so post-processing needs no
``case.foam``. The time directories are written as before: a restart reads them.

.. code-block:: yaml

   # system/controlDict.yaml
   vtkhdf:
     enabled: true          # the default once the block is there
     fields: [T, U, p_rgh]  # default: the fields the time directories get
     patches: true          # all but processor and empty patches; a list; or false
     directory: VTK         # relative to the case
     compression: 1         # deflate level after shuffle, 0 to 9; 0: off
     precision: f64         # the fields' type: f64 or f32

``incompressibleFluidNeoN``, ``heatConductionNeoN`` and ``incompressibleFluid`` write it
(``neofoam.solver.vtkhdf_output.add_vtkhdf_output`` in their ``initialize``), alone
or on a named mesh region of the case. ``incompressibleFluidNeoN`` adds the turbulence model's ``nut``. A moving mesh is
refused: the files hold one static mesh.

Files
-----

``VTK/<region>/internalMesh.vtkhdf``
    The region's cells and their fields, one step per write time and one at the start. A
    VTKHDF ``UnstructuredGrid`` with ``Steps``: the mesh once, the fields appended,
    written by NeoN's ``neon.vtkhdf.VtkHdfWriter`` (``NeoN::io::VtkHdfWriter``).
``VTK/<region>/patches/<patch>.vtkhdf``
    The faces of each patch with the fields' boundary values, likewise.
``VTK/case.vtkhdf``
    A ``PartitionedDataSetCollection`` over all files: its ``Assembly`` is the tree
    ``<region>/internalMesh`` and ``<region>/patches/<patch>``, its arrays are external
    links into the files, and its steps are those every file has, so it reads
    consistently while one region is a step ahead (``neon.vtkhdf.case``). Each
    region rewrites it after its write over the regions of the case's ``participants``
    that have written (``VTK/.records/<region>.json`` holds what it needs; a lock orders
    the rewrites of threads and processes). A region without VTKHDF output (a Python
    solver) is left out; multiRun warns about it at the end of the run.

A single-region case writes ``VTK/internalMesh.vtkhdf`` and ``VTK/patches/<patch>.vtkhdf``.

The mesh comes from OpenFOAM's own ``vtk::vtuCells`` (``neofoam_bindings.vtk_cells``),
not decomposed: a cell no primitive shape matches stays a ``VTK_POLYHEDRON`` with its
faces. Such a file is VTKHDF version 2.8; VTK 9.7 (ParaView 6.2.1, pip ``vtk`` 9.7.2)
reads it, ParaView 6.0.1 shows the polyhedra empty. A mesh of primitive cells only
stays version 2.1, which ParaView 6.0 reads too.

Compression and precision
-------------------------

Every array but the per-part sizes and the steps is stored in chunks of at most 1 MiB,
shuffled and deflated (HDF5's own filters, which every VTKHDF reader has). Level 1 is
the default: on a 244k-cell CFD mesh it takes a file to about a third of its
size, the higher levels gain little more and cost time. Under ``mpirun`` the ranks
write the filtered datasets collectively.

``precision`` is the type the fields are stored in; the writer rounds the solver's
float64 to it before the write (a conversion inside HDF5 would make the MPI write
independent, which a compressed dataset refuses). ``f32`` halves the fields at 7
significant digits. The points of the mesh stay float64.

A continued file keeps what it has: its fields stay in the type and compression they
were written with, whatever the block says now; only a field new to the file takes them.

Reading
-------

In ParaView, open ``VTK/case.vtkhdf``; with ``Extract Block`` select a region by the
assembly (``Assembly = "Assembly"``, selector ``/assembly/<region>/internalMesh``). In
Python, VTK's ``vtkHDFReader`` reads it; pyvista 0.49 wraps no
``PartitionedDataSetCollection``, so read it with VTK and wrap a block with
``pyvista.wrap``. VTK 9.7's reader reads a collection's first step whatever time is
asked for once ``UpdateInformation`` ran first; call ``UpdateTimeStep(t)`` alone::

    reader = vtkHDFReader()
    reader.SetFileName("VTK/case.vtkhdf")
    reader.UpdateTimeStep(0.5)
    collection = reader.GetOutput()

Restart and MPI
---------------

A run that starts after time 0 continues the files: their steps after its start time
are dropped and it writes on after the rest; each file gets the start step unless it
has it already. The fields and the mesh (also its decomposition) must stay what the
files hold, else the run stops with ``holds another mesh``; the files must hold the
same steps before the start (no patch added on a restart), else it stops with ``hold
different steps before the start``. Remove ``VTK/`` to start anew. A run from time
0 starts the files anew.

Under ``mpirun`` every rank of a region writes its piece into the region's files, one
part per rank, through collective HDF5 over the region's communicator
(``neofoam.solver.regions.region_comm``: ``MPI_COMM_WORLD`` (mpi4py) unless
``use_region_comm`` set the region's own); the region's first rank writes the
record and the index. Writing needs ``h5py`` (the index, the ``vtkhdf`` extra) and NeoN
built with ``NeoN_WITH_HDF5=ON`` (the default; ``neon.__has_hdf5__``).
