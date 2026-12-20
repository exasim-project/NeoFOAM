// SPDX-License-Identifier: GPL-3.0-or-later
//
// SPDX-FileCopyrightText: 2023 NeoFOAM authors

#include "NeoFOAM/auxiliary/comparison.hpp"
#include "NeoFOAM/auxiliary/typeConversion.hpp"
#include "NeoFOAM/auxiliary/convert.hpp"
#include "NeoFOAM/auxiliary/readers.hpp"
#include "NeoN/core/vector/vectorFreeFunctions.hpp"

namespace NeoFOAM
{

template<typename NT, typename OT>
bool operator==(const NeoN::Vector<NT>& nf, const Foam::Field<OT>& of)
{
    auto nfHost = nf.copyToHost();
    auto nfView = nfHost.view();
    for (int i = 0; i < nfView.size(); i++)
    {
        if (nfView[i] != convert(of[i]))
        {
            return false;
        }
    }
    return true;
};

#define FIELD_EQUALITY_OPERATOR(NF_TYPE, OF_TYPE)                                                  \
    template bool                                                                                  \
    operator== <NF_TYPE, OF_TYPE>(const NeoN::Vector<NF_TYPE>&, const Foam::Field<OF_TYPE>&)

FIELD_EQUALITY_OPERATOR(NeoN::label, Foam::label);
FIELD_EQUALITY_OPERATOR(NeoN::scalar, Foam::scalar);
FIELD_EQUALITY_OPERATOR(NeoN::Vec3, Foam::vector);

template<typename NT, typename OT>
bool operator==(
    fvcc::VolumeField<NT>& nf,
    const Foam::GeometricField<OT, Foam::fvPatchField, Foam::volMesh>& of
)
{
    const auto& cells = nf.internalVector();
    return NeoN::take(cells, {0, nf.nOwned()}) == of.internalField()
        && NeoN::take(cells, {nf.nOwned(), cells.size()})
               == processorPatchValues(of.boundaryField())
        && nf.boundaryData().value() == physicalPatchValues(of.boundaryField());
}

#define VOLGEOFIELD_EQUALITY_OPERATOR(NF_TYPE, OF_TYPE)                                            \
    template bool operator== <NF_TYPE, OF_TYPE>(                                                   \
        fvcc::VolumeField<NF_TYPE> & nf,                                                           \
        const Foam::GeometricField<OF_TYPE, Foam::fvPatchField, Foam::volMesh>& of                 \
    )

VOLGEOFIELD_EQUALITY_OPERATOR(NeoN::scalar, Foam::scalar);
VOLGEOFIELD_EQUALITY_OPERATOR(NeoN::Vec3, Foam::vector);

} // namespace Foam
