// SPDX-FileCopyrightText: 2026 NeoFOAM authors
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include "NeoN/finiteVolume/cellCentred/fields/surfaceField.hpp"
#include "NeoN/finiteVolume/cellCentred/fields/volumeField.hpp"

#include "Function1.H"
#include "vector.H"

#include "NeoFOAM/datastructures/runTime.hpp"

namespace NeoFOAM
{

namespace nnfvcc = NeoN::finiteVolume::cellCentred;

/* @brief gh = (g & C) - ghRef of gh.H, from constant/g and the optional constant/hRef. */
nnfvcc::VolumeField<NeoN::scalar> createGh(const RunTime& rt);

/* @brief ghf = (g & Cf) - ghRef of gh.H. */
nnfvcc::SurfaceField<NeoN::scalar> createGhf(const RunTime& rt);

/* @brief gh/ghf of a domain in an accelerating frame, e.g. a braking road tanker.
 *
 * @detail They are gh.H's for g - a(t), with a(t) the Function1<vector> `acceleration` of
 * constant/frameAcceleration, which must exist (the frame's acceleration in the inertial frame).
 * Construction evaluates them at the start time; update overwrites the same fields, on the
 * executor. The runtime must outlive the object.
 */
class FrameGravity
{
public:

    explicit FrameGravity(const RunTime& rt);

    /* @brief Move gh and ghf to the time @p t. */
    void update(NeoN::scalar t);

    nnfvcc::VolumeField<NeoN::scalar>& gh() { return gh_; }

    nnfvcc::SurfaceField<NeoN::scalar>& ghf() { return ghf_; }

private:

    Foam::vector g_;
    Foam::scalar hRef_;
    Foam::autoPtr<Foam::Function1<Foam::vector>> acceleration_;
    // On the executor for the per-step kernel: 24 bytes per cell and face.
    nnfvcc::VolumeField<NeoN::Vec3> cellCentres_;
    nnfvcc::SurfaceField<NeoN::Vec3> faceCentres_;
    nnfvcc::VolumeField<NeoN::scalar> gh_;
    nnfvcc::SurfaceField<NeoN::scalar> ghf_;
};

} // namespace NeoFOAM
