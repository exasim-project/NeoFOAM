# SPDX-License-Identifier: Unlicense
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

# neofoam.precice_algorithms: nanobind bindings to preCICE's internal algorithms (IQN-ILS
# acceleration, convergence measures, Eigen RBF mappings) for NeoFOAM's native coupling strategies.
#
# preCICE hides every non-API symbol of libprecice, so the module compiles preCICE's sources itself
# (PRECICE_SOURCE_DIR, the release the module was written against: 3.5.0; downloaded when not given)
# into a static library it links: serial (no MPI), no PETSc, Ginkgo, Kokkos or Python actions. The
# interface is numpy arrays only, so the module links nanobind statically and shares nothing with
# NeoFOAM's own bindings. Boost (≥ 1.83 with Boost.Log) and Eigen3 are the system's when found, else
# downloaded; LibXml2 must be installed.
#
# Built by the top-level CMake with NEOFOAM_WITH_PRECICE_ALGORITHMS=ON, or on its own: cmake -S
# src/bindings/precice_algorithms -B build-pa cmake --build build-pa -j4 && cmake --install build-pa
# --component precice_algorithms

cmake_minimum_required(VERSION 3.22)
project(neofoam_precice_algorithms LANGUAGES CXX)

if(NOT COMMAND cpmaddpackage)
  include("${CMAKE_CURRENT_LIST_DIR}/../../../cmake/CPM.cmake")
endif()

set(PRECICE_SOURCE_DIR
    ""
    CACHE PATH "preCICE source tree (3.5) whose algorithms the module binds; empty: download it")
if(NOT PRECICE_SOURCE_DIR)
  cpmaddpackage(
    NAME
    precice
    VERSION
    3.5.0
    URL
    https://github.com/precice/precice/archive/refs/tags/v3.5.0.tar.gz
    URL_HASH
    SHA256=cf60ae64b5f738a45c5bc06e39321c3b3a987f4115b401a30246222194797e99
    DOWNLOAD_ONLY
    YES)
  set(PRECICE_SOURCE_DIR "${precice_SOURCE_DIR}")
endif()
if(NOT EXISTS "${PRECICE_SOURCE_DIR}/src/sources.cmake")
  message(FATAL_ERROR "NEOFOAM_WITH_PRECICE_ALGORITHMS needs PRECICE_SOURCE_DIR, the preCICE "
                      "source tree; '${PRECICE_SOURCE_DIR}' is none")
endif()

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(
  Python 3.9
  COMPONENTS Interpreter Development.Module
  REQUIRED)
if(NOT COMMAND nanobind_add_module)
  execute_process(
    COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
    OUTPUT_STRIP_TRAILING_WHITESPACE
    OUTPUT_VARIABLE nanobind_ROOT)
  find_package(nanobind CONFIG REQUIRED)
endif()

# preCICE's own dependencies, as its CMakeLists finds them
if(POLICY CMP0167)
  cmake_policy(SET CMP0167 NEW)
endif()
# Probed through boost_log: a Boost without it (e.g. Ubuntu's default packages) would still define
# Boost::headers, which clashes with the downloaded Boost's targets.
find_package(boost_log 1.83.0 CONFIG QUIET)
if(boost_log_FOUND)
  find_package(Boost 1.83.0 REQUIRED CONFIG COMPONENTS log log_setup program_options thread)
else()
  # Shared, as preCICE requires: a static Boost.Log is initialized after preCICE's static loggers
  # use it. Boost::boost carries the header-only libraries preCICE includes.
  function(_add_boost)
    set(BUILD_SHARED_LIBS ON)
    set(CMAKE_INSTALL_RPATH "$ORIGIN")
    set(BOOST_SKIP_INSTALL_RULES ON)
    set(BOOST_ENABLE_COMPATIBILITY_TARGETS ON)
    set(BOOST_INCLUDE_LIBRARIES
        log
        program_options
        thread
        accumulators
        algorithm
        asio
        container
        geometry
        io
        range
        stacktrace
        uuid
        vmd)
    cpmaddpackage(
      NAME
      Boost
      VERSION
      1.90.0
      URL
      https://github.com/boostorg/boost/releases/download/boost-1.90.0/boost-1.90.0-cmake.tar.xz
      URL_HASH
      SHA256=aca59f889f0f32028ad88ba6764582b63c916ce5f77b31289ad19421a96c555f
      EXCLUDE_FROM_ALL
      YES)
  endfunction()
  _add_boost()
  # the shared libraries the module loads (geometry links graph), installed next to it
  set(_boost_libraries
      boost_atomic
      boost_chrono
      boost_container
      boost_date_time
      boost_filesystem
      boost_graph
      boost_log
      boost_log_setup
      boost_program_options
      boost_stacktrace_backtrace
      boost_thread)
endif()
find_package(Eigen3 5 NO_MODULE QUIET)
if(NOT Eigen3_FOUND)
  find_package(Eigen3 3.4 NO_MODULE QUIET)
endif()
if(NOT Eigen3_FOUND)
  # header-only; Eigen's own CMake project is not added (it defines targets such as "uninstall")
  cpmaddpackage(
    NAME
    Eigen3
    VERSION
    3.4.0
    URL
    https://gitlab.com/libeigen/eigen/-/archive/3.4.0/eigen-3.4.0.tar.gz
    URL_HASH
    SHA256=8586084f71f9bde545ee7fa6d00288b264a2b7ac3607b974e54d13e7162c1c72
    DOWNLOAD_ONLY
    YES)
  add_library(Eigen3::Eigen INTERFACE IMPORTED)
  target_include_directories(Eigen3::Eigen SYSTEM INTERFACE "${Eigen3_SOURCE_DIR}")
endif()
find_package(LibXml2 REQUIRED)
if(NOT TARGET fmtlib-static)
  add_subdirectory("${PRECICE_SOURCE_DIR}/thirdparty/fmt" "${CMAKE_CURRENT_BINARY_DIR}/fmt")
endif()

# the library's sources as preCICE lists them, and the files its CMakeLists generates
file(STRINGS "${PRECICE_SOURCE_DIR}/src/sources.cmake" _precice_sources REGEX "^ *src/.*\\.cpp$")
list(TRANSFORM _precice_sources STRIP)
list(TRANSFORM _precice_sources PREPEND "${PRECICE_SOURCE_DIR}/")
file(STRINGS "${PRECICE_SOURCE_DIR}/CMakeLists.txt" _precice_project
     REGEX "^project\\(preCICE VERSION")
string(REGEX MATCH "VERSION ([0-9]+)\\.([0-9]+)\\.([0-9]+)" _ "${_precice_project}")
set(preCICE_VERSION "${CMAKE_MATCH_1}.${CMAKE_MATCH_2}.${CMAKE_MATCH_3}")
set(preCICE_VERSION_MAJOR ${CMAKE_MATCH_1})
set(preCICE_VERSION_MINOR ${CMAKE_MATCH_2})
set(preCICE_VERSION_PATCH ${CMAKE_MATCH_3})
set(preCICE_REVISION "neofoam.precice_algorithms")
foreach(_feature MPI_COMMUNICATION PETSC_MAPPING GINKGO_MAPPING PYTHON_ACTIONS)
  set(PRECICE_FEATURE_${_feature}_VAL "N")
endforeach()
set(PRECICE_BINDINGS_C_VAL "N")
set(PRECICE_BINDINGS_FORTRAN_VAL "N")
set(_generated "${CMAKE_CURRENT_BINARY_DIR}/precice-generated")
configure_file("${PRECICE_SOURCE_DIR}/src/precice/impl/versions.hpp.in"
               "${_generated}/precice/impl/versions.hpp" @ONLY)
configure_file("${PRECICE_SOURCE_DIR}/src/precice/Version.h.in" "${_generated}/precice/Version.h"
               @ONLY)
configure_file("${PRECICE_SOURCE_DIR}/src/precice/impl/versions.cpp.in"
               "${_generated}/precice/impl/versions.cpp")

add_library(precice_internals STATIC ${_precice_sources} "${_generated}/precice/impl/versions.cpp")
set_target_properties(
  precice_internals
  PROPERTIES CXX_STANDARD 17
             CXX_STANDARD_REQUIRED YES
             CXX_EXTENSIONS NO
             POSITION_INDEPENDENT_CODE YES
             CXX_VISIBILITY_PRESET hidden
             VISIBILITY_INLINES_HIDDEN YES
             UNITY_BUILD YES
             UNITY_BUILD_MODE GROUP)
# a unity source per preCICE directory, as preCICE builds itself
foreach(_source IN LISTS _precice_sources)
  if(_source MATCHES "/src/([a-z0-9]+)/[^/]*$")
    set_source_files_properties("${_source}" PROPERTIES UNITY_GROUP "${CMAKE_MATCH_1}")
  endif()
endforeach()
include(GenerateExportHeader)
generate_export_header(
  precice_internals
  EXPORT_FILE_NAME
  "${_generated}/precice/export.h"
  BASE_NAME
  PRECICE
  EXPORT_MACRO_NAME
  PRECICE_API
  INCLUDE_GUARD_NAME
  PRECICE_EXPORT)
target_include_directories(precice_internals PUBLIC "${PRECICE_SOURCE_DIR}/src" "${_generated}")
target_compile_definitions(
  precice_internals
  PUBLIC BOOST_ALL_DYN_LINK
         BOOST_ASIO_ENABLE_OLD_SERVICES
         BOOST_GEOMETRY_DISABLE_DEPRECATED_03_WARNING
         PRECICE_NO_MPI
         PRECICE_NO_PETSC
         PRECICE_NO_GINKGO
         PRECICE_NO_KOKKOS_KERNELS
         PRECICE_NO_PYTHON
         _GNU_SOURCE)
target_link_libraries(
  precice_internals
  PUBLIC Boost::boost
         Boost::log
         Boost::log_setup
         Boost::program_options
         Boost::thread
         Eigen3::Eigen
         LibXml2::LibXml2
         fmtlib-static
         ${CMAKE_DL_LIBS})

if(DEFINED SKBUILD)
  set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
endif()
nanobind_add_module(precice_algorithms NOMINSIZE module.cpp acceleration.cpp convergence.cpp
                    mapping.cpp)
target_link_libraries(precice_algorithms PRIVATE precice_internals)
# the env's libstdc++ and Boost, wherever the module is installed
set_target_properties(precice_algorithms PROPERTIES INSTALL_RPATH_USE_LINK_PATH TRUE)

if(DEFINED SKBUILD)
  set(_destination neofoam)
else()
  set(NEOFOAM_PRECICE_ALGORITHMS_INSTALL_DIR
      "${CMAKE_INSTALL_PREFIX}/lib/python/neofoam"
      CACHE PATH "where neofoam.precice_algorithms installs: the neofoam package directory")
  set(_destination "${NEOFOAM_PRECICE_ALGORITHMS_INSTALL_DIR}")
endif()
install(TARGETS precice_algorithms LIBRARY DESTINATION "${_destination}"
                                           COMPONENT precice_algorithms)
if(_boost_libraries)
  set_property(
    TARGET precice_algorithms
    APPEND
    PROPERTY INSTALL_RPATH "$ORIGIN/lib")
  install(TARGETS ${_boost_libraries} LIBRARY DESTINATION "${_destination}/lib"
                                              COMPONENT precice_algorithms)
endif()
