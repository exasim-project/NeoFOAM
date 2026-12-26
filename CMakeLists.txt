# SPDX-License-Identifier: Unlicense
# SPDX-FileCopyrightText: 2024 NeoFOAM authors

cmake_minimum_required(VERSION 3.22.0)

project(
  NeoFOAM
  LANGUAGES C CXX
  VERSION 0.1.0
  DESCRIPTION "An implementation of FOAM")

if(NOT DEFINED ENV{FOAM_SRC})
  message(FATAL_ERROR "You must source OpenFOAM before building NeoFOAM")
endif()
if(NOT $ENV{FOAM_API} GREATER_EQUAL 2406)
  message(WARNING "OpenFOAM version < 2406")
endif()

option(NEOFOAM_BUILD_TESTS "Build the unit tests" OFF)
option(NEOFOAM_BUILD_BENCHMARKS "Build benchmarks" OFF)
option(NEOFOAM_WITH_MPI "Enable MPI support" ON)
option(NEOFOAM_USE_INSTALLED_NEON
       "Use an installed NeoN (find_package), e.g. the neon-pde conda package" OFF)
option(NEOFOAM_ENABLE_KOKKOS_TOOLS "Enable Kokkos Tools" OFF)

option(NEOFOAM_BUILD_PYTHON_BINDINGS "Build Python bindings" OFF)
# neofoam.precice_algorithms: preCICE's IQN-ILS, convergence measures and RBF mappings for the
# native couplings, compiled from preCICE's sources (PRECICE_SOURCE_DIR, else downloaded; src/
# bindings/precice_algorithms; it also builds on its own)
option(NEOFOAM_WITH_PRECICE_ALGORITHMS "Build neofoam.precice_algorithms from preCICE's sources"
       OFF)

# Detect if building with scikit-build-core
if(DEFINED SKBUILD)
  message(STATUS "Building with scikit-build-core")
  set(NEOFOAM_BUILD_PYTHON_BINDINGS
      ON
      CACHE BOOL "" FORCE)
  set(BUILD_SHARED_LIBS
      ON
      CACHE BOOL "" FORCE)

  # Install layout (wheel build): route every CMake-installed file under the neofoam/ package dir.
  # Set before NeoN and its deps are added so they inherit it (via GNUInstallDirs). This keeps the
  # bundled deps' *Config.cmake out of the site-packages prefix root, where NeoN's
  # find_package(Kokkos/Ginkgo/nlohmann_json) would otherwise pick them up and flip the include
  # paths build-tree<->installed on every `pip install` (recompiling all of NeoN). The Python
  # bindings install to explicit destinations (neon/, neofoam/), so they stay importable.
  set(CMAKE_INSTALL_INCLUDEDIR "neofoam/include")
  set(CMAKE_INSTALL_LIBDIR "neofoam/lib")
  set(CMAKE_INSTALL_BINDIR "neofoam/bin")
  set(CMAKE_INSTALL_DATAROOTDIR "neofoam/share")

  # The loader's "directory of this library" token: $ORIGIN on Linux, @loader_path on macOS (which
  # ignores $ORIGIN, so the installed bindings would not find libNeoFOAM.dylib next to them).
  if(APPLE)
    set(_origin "@loader_path")
  else()
    set(_origin "$ORIGIN")
  endif()

  # All native libs land in neofoam/lib. $ORIGIN(/lib) covers libs/bindings inside neofoam/;
  # $ORIGIN/../lib and $ORIGIN/../../lib reach a couple of deps (camp, cpptrace) that hardcode lib/
  # and leak to the site-packages root.
  set(CMAKE_SKIP_BUILD_RPATH FALSE)
  set(CMAKE_BUILD_WITH_INSTALL_RPATH FALSE)
  set(CMAKE_INSTALL_RPATH_USE_LINK_PATH TRUE)
  set(CMAKE_INSTALL_RPATH "${_origin}" "${_origin}/lib" "${_origin}/../lib" "${_origin}/../../lib")
endif()

set(NEOFOAM_BENCHMARK_MODE
    "all"
    CACHE STRING "perform only a subset of the benchmarks")

set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CXX_STANDARD 20)

set(CMAKE_POSITION_INDEPENDENT_CODE ON)
# Add the cmake folder so the find_package command finds custom packages
set(CMAKE_MODULE_PATH "${PROJECT_SOURCE_DIR}/cmake" ${CMAKE_MODULE_PATH})

# Set the output directories for all binaries and libraries
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)

include(cmake/OpenFOAM.cmake)
include(cmake/KokkosTools.cmake)

set(NeoN_WITH_MPI
    ${NEOFOAM_WITH_MPI}
    CACHE BOOL "" FORCE)
if(NEOFOAM_USE_INSTALLED_NEON)
  find_package(NeoN CONFIG REQUIRED)
  message(STATUS "using installed NeoN from ${NeoN_DIR}")
  # Both change NeoN's public API, so they have to match what NeoN was built with. NeoNConfig.cmake
  # sets NeoN_WITH_MPI, the label width is a compile definition of NeoN::NeoN_public_api.
  if(NOT (NeoN_WITH_MPI AND NEOFOAM_WITH_MPI) AND (NeoN_WITH_MPI OR NEOFOAM_WITH_MPI))
    message(FATAL_ERROR "NEOFOAM_WITH_MPI=${NEOFOAM_WITH_MPI} but the installed NeoN was built "
                        "with NeoN_WITH_MPI=${NeoN_WITH_MPI}")
  endif()
  get_target_property(_neon_definitions NeoN::NeoN_public_api INTERFACE_COMPILE_DEFINITIONS)
  if("NeoN_DP_LABEL=1" IN_LIST _neon_definitions)
    set(_neon_dp_label ON)
  else()
    set(_neon_dp_label OFF)
  endif()
  if(NOT _neon_dp_label STREQUAL NeoN_DEFINE_DP_LABEL)
    message(FATAL_ERROR "OpenFOAM needs NeoN_DEFINE_DP_LABEL=${NeoN_DEFINE_DP_LABEL} but the "
                        "installed NeoN was built with ${_neon_dp_label}")
  endif()
  # Otherwise NeoN's CxxThirdParty.cmake provides nanobind. Take it from the Python environment, as
  # NeoN_EXTERNAL_NANOBIND and pybFoam do. The installed NeoN brings its own _neon module, which
  # shares types with these bindings only if both use the same nanobind ABI.
  if(NEOFOAM_BUILD_PYTHON_BINDINGS)
    find_package(
      Python
      COMPONENTS Interpreter Development.Module
      REQUIRED)
    execute_process(
      COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
      OUTPUT_STRIP_TRAILING_WHITESPACE
      OUTPUT_VARIABLE nanobind_ROOT)
    find_package(nanobind CONFIG REQUIRED)
  endif()
elseif(NOT DEFINED NEOFOAM_NEON_DIR)
  if(EXISTS ${PROJECT_SOURCE_DIR}/src/NeoN/CMakeLists.txt AND NOT DEFINED NEOFOAM_NEON_VERSION)
    message(STATUS "src/NeoN/CMakeLists.txt found, using NeoN")
    add_subdirectory(src/NeoN)
  else()
    message(STATUS "src/NeoN/CMakeLists.txt not found, using CPM")
    set(NEOFOAM_NEON_VIA_CPM ON)
  endif()
else()
  message(STATUS "using NEOFOAM_NEON_DIR ${NEOFOAM_NEON_DIR}")
  add_subdirectory(${NEOFOAM_NEON_DIR} ${CMAKE_CURRENT_BINARY_DIR}/NeoN)
endif()

include(cmake/CxxThirdParty.cmake)

# Bundle pybFoam into the wheel rather than depending on it from PyPI, where it is sdist-only and
# would have to be compiled on every user's machine. Its own CMakeLists installs to `pybFoam/` when
# SKBUILD is defined, so the layout needs no overriding. The reason to build it here rather than
# alongside: our modules link nanobind statically and exchange types with pybFoam through nanobind's
# shared internals, which are keyed by its ABI version. Building both in one tree makes that key
# match by construction instead of by a version pin kept in step by hand.
if(DEFINED SKBUILD)
  cpmaddpackage(NAME pybFoam GITHUB_REPOSITORY HenningScheufler/pybFoam GIT_TAG v0.8.1)

  # pybFoam's own CMake installs only __init__.py and _version.py. Everything else in its wheel —
  # examples.py, the io/ subpackage, py.typed and the .pyi stubs — comes from its scikit-build-core
  # configuration, which CPM does not use. A bundled build therefore drops them, and pybFoam becomes
  # unimportable: its __init__.py does `from .examples import clone_example, ...` unconditionally.
  #
  # Install the whole python layer rather than named files, so this does not have to be revisited
  # each time pybFoam adds a module.
  if(pybFoam_SOURCE_DIR)
    install(
      DIRECTORY "${pybFoam_SOURCE_DIR}/src/pybFoam/"
      DESTINATION pybFoam
      COMPONENT python
      FILES_MATCHING
      PATTERN "*.py"
      PATTERN "*.pyi"
      PATTERN "py.typed")
  endif()
endif()

# NeoN hard-sets the _neon binding's INSTALL_RPATH to "$ORIGIN/../lib" (correct only for the old
# flat layout). _neon installs to site-packages/neon/ while the native libs live in neofoam/lib, so
# point it at $ORIGIN/../neofoam/lib (+ $ORIGIN/../lib for camp/cpptrace, which leak to the root).
if(DEFINED SKBUILD AND TARGET _neon)
  set(_neon_rpath "${_origin}/../neofoam/lib;${_origin}/../lib")
  set_target_properties(_neon PROPERTIES INSTALL_RPATH "${_neon_rpath}")
endif()

# libNeoN.so is relocated into neofoam/lib by the consolidation step below, but its own rpath is
# "$ORIGIN/../lib" — which then points at neofoam/lib itself, not at site-packages/lib where the
# ginkgo/kokkos libs land. Add the two-levels-up path so its NEEDED entries resolve after the move.
if(DEFINED SKBUILD AND TARGET NeoN)
  set(_neon_lib_rpath "${_origin};${_origin}/../lib;${_origin}/../../lib")
  set_target_properties(NeoN PROPERTIES INSTALL_RPATH "${_neon_lib_rpath}")
endif()

# TODO(rpath workaround): remove once umpire/camp ship a relocatable install upstream (BLT bakes an
# absolute INSTALL_RPATH and hardcodes DESTINATION lib/). Track via the NeoN dependency bump. umpire
# and its BLT-bundled camp dependency bake an absolute INSTALL_RPATH pointing at the temp
# wheel-staging dir (deleted after the build), so the installed libumpire.so can never find
# libcamp.so. They only depend on each other, so once both sit in neofoam/lib a plain $ORIGIN rpath
# resolves everything. Pin it explicitly and disable the link-path heuristic that re-injects the
# stale absolute path. (camp's install DESTINATION is hardcoded to lib/ by BLT and is relocated into
# neofoam/lib by the consolidation step at the end of this file.)
if(DEFINED SKBUILD)
  foreach(_dep umpire camp)
    if(TARGET ${_dep})
      set_target_properties(${_dep} PROPERTIES INSTALL_RPATH "${_origin}")
      set_target_properties(${_dep} PROPERTIES INSTALL_RPATH_USE_LINK_PATH FALSE)
    endif()
  endforeach()
endif()

add_subdirectory(include)
add_subdirectory(src)

if(NEOFOAM_BUILD_TESTS)
  enable_testing()
  add_subdirectory(test)
endif()

if(NEOFOAM_BUILD_BENCHMARKS)
  enable_testing()
  add_subdirectory(benchmarks)
endif()

if(NEOFOAM_BUILD_PYTHON_BINDINGS)
  add_subdirectory(src/bindings)
endif()

if(NEOFOAM_WITH_PRECICE_ALGORITHMS)
  add_subdirectory(src/bindings/precice_algorithms)
endif()

# TODO(install-layout workaround): drop this consolidation step once bundled deps honour
# CMAKE_INSTALL_LIBDIR upstream (see the umpire/camp rpath TODO above). Some bundled deps (camp, via
# BLT) hardcode `DESTINATION lib`/`include` and so leak to the wheel root instead of honouring
# CMAKE_INSTALL_LIBDIR=neofoam/lib. Run last (after every add_subdirectory install rule) to fold
# those stray files back under neofoam/ so every native lib lives in one folder and a plain `pip
# install` is self-contained in any environment.
if(DEFINED SKBUILD)
  install(
    CODE [=[
    foreach(_sub lib include)
      set(_stray_dir "${CMAKE_INSTALL_PREFIX}/${_sub}")
      if(EXISTS "${_stray_dir}")
        file(GLOB _stray "${_stray_dir}/*")
        foreach(_f ${_stray})
          get_filename_component(_n "${_f}" NAME)
          message(STATUS "Consolidating stray ${_sub}/${_n} -> neofoam/${_sub}")
          file(COPY "${_f}" DESTINATION "${CMAKE_INSTALL_PREFIX}/neofoam/${_sub}")
        endforeach()
        file(REMOVE_RECURSE "${_stray_dir}")
      endif()
    endforeach()
  ]=])
endif()

include(cmake/banner.cmake)
