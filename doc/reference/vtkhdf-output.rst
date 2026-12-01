VTKHDF output
=============

A case asks for VTKHDF output with a ``vtkhdf`` block in ``system/controlDict.yaml``;
the solver then writes its fields as VTKHDF beside its OpenFOAM time directories,
and one file joins the cells and patches for ParaView, so post-processing needs no
``case.foam``. The time directories are written as before: a restart reads them.

.. code-block:: yaml

   # system/controlDict.yaml
   vtkhdf:
     enabled: true          # the default once the block is there
     fields: [T, U, p_rgh]  # default: the fields the time directories get
     patches: true          # all but processor and empty patches; a list; or false
     directory: VTK         # relative to the case
     compression: 1         # deflate level after shuffle, 0 to 9; 0: off
     precision: f64         # the fields' type: f64, f32 or f16

``incompressibleFluidNeoN`` and ``incompressibleFluid`` write it
(``neofoam.solver.vtkhdf_output.add_vtkhdf_output`` in their ``initialize``).
``incompressibleFluidNeoN`` adds the turbulence model's ``nut``. A moving mesh is
refused: the files hold one static mesh.

Files
-----

``VTK/internalMesh.vtkhdf``
    The cells and their fields, one step per write time and one at the start. A
    VTKHDF ``UnstructuredGrid`` with ``Steps``: the mesh once, the fields appended,
    written by NeoN's ``neon.vtkhdf.VtkHdfWriter`` (``NeoN::io::VtkHdfWriter``).
``VTK/patches/<patch>.vtkhdf``
    The faces of each patch with the fields' boundary values, likewise.
``VTK/case.vtkhdf``
    A ``PartitionedDataSetCollection`` over all files: its ``Assembly`` is the tree
    ``internalMesh`` and ``patches/<patch>``, its arrays are external links into the
    files, and its steps are those every file has (``neofoam.io.vtkhdf_case``). The
    solver rewrites it after each write (``VTK/.records/region0.json`` holds what it
    needs; a lock orders rewrites from several processes).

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
significant digits; ``f16`` (IEEE half precision) quarters them at 3 (steps of 0.25 K
at 300 K) and overflows above 65504, so it suits a look at the flow, not a restart or
a balance. VTK 9.7 and ParaView (6.0.1 and 6.2.1 tried) read ``f16`` as float32. The
points of the mesh stay float64.

A continued file keeps what it has: its fields stay in the type and compression they
were written with, whatever the block says now; only a field new to the file takes them.

Reading
-------

In ParaView, open ``VTK/case.vtkhdf``; with ``Extract Block`` select a block by the
assembly (``Assembly = "Assembly"``, selector ``/assembly/internalMesh``). In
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
are dropped and it writes on after the rest; the start step is not written twice. The
fields and the mesh (also its decomposition) must stay what the files hold, else the
run stops with ``holds another mesh``; remove ``VTK/`` to start anew. A run from time
0 starts the files anew.

Under ``mpirun`` every rank writes its piece into the files, one part per rank,
through collective HDF5 over ``MPI_COMM_WORLD`` (mpi4py); the first rank writes the
record and the index. Writing needs ``h5py`` (the index, the ``vtkhdf`` extra) and NeoN
built with ``NeoN_WITH_HDF5=ON`` (the default; ``neon.__has_hdf5__``).
