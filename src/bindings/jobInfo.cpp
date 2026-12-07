// SPDX-FileCopyrightText: 2026 NeoFOAM authors
// SPDX-License-Identifier: GPL-3.0-or-later

// One JobInfo per process although every region of a multiRun builds a Foam::argList.

#include <nanobind/nanobind.h>

// OpenFOAM headers
#include "JobInfo.H"

#include "bindings.hpp"

namespace nb = nanobind;
using namespace nb::literals;

namespace NeoFOAM::bindings
{

namespace
{

// A Foam::argList adds the start of its job to the process's one Foam::jobInfo and writes it;
// dictionary::add warns for every entry already there, so from the second argList of a process
// on (each region of a multiRun builds one) the first one's JobInfo is kept as it was.
nb::object keepJobInfo(nb::callable make)
{
    if (Foam::jobInfo.toc().empty()) return make();
    const Foam::dictionary first(Foam::jobInfo);
    const bool write = Foam::JobInfo::writeJobInfo;
    Foam::jobInfo.clear();
    Foam::JobInfo::writeJobInfo = false;
    auto restore = [&]
    {
        static_cast<Foam::dictionary&>(Foam::jobInfo) = first;
        Foam::JobInfo::writeJobInfo = write;
    };
    try
    {
        nb::object made = make();
        restore();
        return made;
    }
    catch (...)
    {
        restore();
        throw;
    }
}

} // namespace

void registerJobInfo(nb::module_& m)
{
    m.def(
        "keep_job_info",
        &keepJobInfo,
        "make"_a,
        "make(), an argList construction; after the process's first argList, Foam::jobInfo "
        "stays as the first one wrote it."
    );
}

} // namespace NeoFOAM::bindings
