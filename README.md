**[Requirements](#requirements)** |
**[Installation](#installation)** |
**[Documentation](https://exasim-project.com/NeoFOAM/develop)** |
# NeoFOAM

**NeoFOAM** is an open-source **Python framework for performance-portable finite-volume CFD**. Solvers are written in Python and composed from models and plugins; the heavy lifting runs in [NeoN](https://github.com/exasim-project/NeoN) through a C++ core and its Python bindings, so the same solver runs on **CPUs and GPUs**. NeoFOAM reads and writes OpenFOAM cases and is validated against OpenFOAM.

> [!IMPORTANT]
> **Looking for the compiled C++ solvers?** `neoIcoFoam`, `neoPisoFoam`, `neoPimpleFoam`, `neoSimpleFoam` and their tutorials moved to
> **[NeoFOAM-solver](https://github.com/exasim-project/NeoFOAM-solver)**. New C++ solver work belongs there. This repository
> keeps only the C++ code the Python bindings need.

## Key Features

- Solvers written in Python, e.g. `incompressibleFluid` (PIMPLE/SIMPLE) and `incompressibleVoF`
- Extensible through plugins: separately installed packages can add models and solvers
- Execution on
  - serial CPU
  - multithreaded CPU
  - MPI-based distributed systems
  - GPUs from NVIDIA, AMD, and Intel
- Portability across Linux, macOS, and Windows
- OpenFOAM-compatible mesh and field conversion
- Validation against OpenFOAM or literature results for numerical reproducibility

## Requirements

* Python _3.11+_
* OpenFOAM _2406_+, sourced in the shell
* _cmake 3.22+_ and _gcc >= 12_ or _clang >= 18_ to build the C++ core
* NeoN (bundled as a submodule, otherwise fetched at build time)

## Installation

From a checked-out NeoFOAM tree:

    uv venv                # create the virtualenv
    uv pip install pip     # bootstrap pip into the venv
    pip install .[all] -v  # build NeoN, the C++ core and the bindings, and install everything

Then run a solver from an OpenFOAM case directory, for example

    neofoam solver incompressiblefluid

`neofoam --help` lists the commands. Check the documentation for [details](https://exasim-project.com/NeoFOAM/develop/how-to/install.html),
including how to build the C++ core on its own with the CMake presets.

## Structure

The repository is structured in the following way:
- *src/neofoam* is the Python package: the solver framework, the solvers, models, IO and the `neofoam` command line
- *src/bindings* provides the Python bindings of the C++ core
- *src* and *include* implement the C++ core the bindings use: conversion between OpenFOAM and NeoN, and the finite-volume algorithms
- *test* holds the Python tests and the unit tests of the C++ core
- *examples* holds the tutorials and how-to guides of the documentation
- *tutorials* provides cases for the Python solvers that run like typical OpenFOAM cases

## Agentic coding

We provide an `AGENTS.md` file to support LLM-based coding workflows.
Please instruct AI coding tools to reference this file, for example by prompting: “See `AGENTS.md` for shared project instructions.”
