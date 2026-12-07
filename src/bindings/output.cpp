// SPDX-FileCopyrightText: 2026 NeoFOAM authors
// SPDX-License-Identifier: GPL-3.0-or-later

// multiRun's output: a log per region thread for what C++ writes to std::cout and std::cerr
// (Foam::Info, NeoN's log).

#include <cstring>
#include <fstream>
#include <iostream>
#include <mutex>
#include <stdexcept>
#include <streambuf>
#include <string>

#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>

#include "bindings.hpp"

namespace nb = nanobind;
using namespace nb::literals;

namespace NeoFOAM::bindings
{

namespace
{

// the stream buffer of the calling thread's region log; none outside a region thread
thread_local std::streambuf* threadTarget = nullptr;

// A stream buffer without a buffer of its own: every character goes through xsputn.
class UnbufferedStreamBuf : public std::streambuf
{
protected:

    int_type overflow(int_type c) override
    {
        if (traits_type::eq_int_type(c, traits_type::eof())) return traits_type::not_eof(c);
        const char character = traits_type::to_char_type(c);
        return xsputn(&character, 1) == 1 ? c : traits_type::eof();
    }
};

// Installed in std::cout and std::cerr: hands a region thread's output to its log, every other
// thread's to the buffer the stream had. It buffers nothing itself, so each character goes to
// the right buffer at once. On std::cerr (tee) a region thread's output goes to both: OpenFOAM's
// FatalError and NeoN's fatal errors end the process from the region's thread, so its message
// must reach the process's stderr too.
class ThreadStreamBuf : public UnbufferedStreamBuf
{
public:

    ThreadStreamBuf(std::streambuf* fallback, bool tee)
        : fallback_(fallback)
        , tee_(tee)
    {}

protected:

    std::streamsize xsputn(const char* text, std::streamsize n) override
    {
        if (!threadTarget) return fallback_->sputn(text, n);
        if (tee_) fallback_->sputn(text, n);
        return threadTarget->sputn(text, n);
    }

    int sync() override
    {
        if (!threadTarget) return fallback_->pubsync();
        if (tee_) fallback_->pubsync();
        return threadTarget->pubsync();
    }

private:

    std::streambuf* fallback_;
    bool tee_;
};

void installThreadStreams()
{
    static std::once_flag once;
    // never deleted: std::cout and std::cerr write through them until the process exits
    std::call_once(
        once,
        []
        {
            std::cout.rdbuf(new ThreadStreamBuf(std::cout.rdbuf(), false));
            std::cerr.rdbuf(new ThreadStreamBuf(std::cerr.rdbuf(), true));
        }
    );
}

// A region's log file, flushed at every line so a running case can be followed (tail -f).
// C++ writes through std::cout/std::cerr of an attached thread and Python's write() share one
// buffer, so their lines stay in the order they were written. A failed write (a full disk) is
// kept in failed() and reported to the stream as a success: a short write would set badbit on
// the process's std::cout, which ends OpenFOAM's output (FatalIOError) for every thread.
class RegionLog : public UnbufferedStreamBuf
{
public:

    // attaches the constructing thread: its std::cout and std::cerr go here until close()
    explicit RegionLog(const std::string& path)
    {
        if (!file_.open(path, std::ios::out | std::ios::trunc))
        {
            throw std::runtime_error("cannot open the region log " + path);
        }
        installThreadStreams();
        threadTarget = this;
    }

    ~RegionLog() override { detach(); }

    void write(const std::string& text) { xsputn(text.data(), std::streamsize(text.size())); }

    void flush() { sync(); }

    void close()
    {
        detach();
        std::lock_guard<std::mutex> lock(mutex_);
        if (!file_.close()) failed_ = true;
    }

    bool failed()
    {
        std::lock_guard<std::mutex> lock(mutex_);
        return failed_;
    }

protected:

    std::streamsize xsputn(const char* text, std::streamsize n) override
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (file_.sputn(text, n) != n) failed_ = true;
        if (std::memchr(text, '\n', std::size_t(n)) != nullptr && file_.pubsync() != 0)
        {
            failed_ = true;
        }
        return n;
    }

    int sync() override
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (file_.pubsync() != 0) failed_ = true;
        return 0;
    }

private:

    void detach()
    {
        if (threadTarget == this) threadTarget = nullptr;
    }

    std::mutex mutex_;
    std::filebuf file_;
    bool failed_ = false;
};

} // namespace

void registerOutput(nb::module_& m)
{
    nb::class_<RegionLog>(
        m,
        "RegionLog",
        "A region's log file: what the thread that opens it writes to std::cout and std::cerr "
        "(that also to the process's stderr) until close(), and write(); flushed at every line."
    )
        .def(nb::init<const std::string&>(), "path"_a)
        .def("write", &RegionLog::write, "text"_a, "Append text.")
        .def("flush", &RegionLog::flush, "Flush the file.")
        .def("close", &RegionLog::close, "Send the calling thread's output back; close the file.")
        .def_prop_ro(
            "failed",
            &RegionLog::failed,
            "Whether a write into the file failed (output lost)."
        );
}

} // namespace NeoFOAM::bindings
