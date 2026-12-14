// SPDX-License-Identifier: GPL-3.0-or-later
//
// SPDX-FileCopyrightText: 2023 NeoFOAM authors
/* This file implements comparison operator to compare OpenFOAM and corresponding NeoFOAM fields
 * TODO the comparison operator only make sense for testing purposes
 * so this should be part of the tests
 */
#pragma once

#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "NeoN/core/dictionary.hpp"
#include "NeoN/core/primitives/scalar.hpp"


namespace NeoFOAM
{

/* @brief No fvSolution entry matches a field name.
 *
 * Carries the field, the dictionary that was searched (e.g. "system/fvSolution/solvers")
 * and the keys that dictionary offers, so the message alone explains the failure —
 * replacing the bare `unordered_map::at` the NeoN dictionary raises otherwise.
 */
class FvSolutionKeyNotFound : public std::runtime_error
{
public:

    FvSolutionKeyNotFound(
        const std::string& field,
        const std::string& dictName,
        const std::vector<std::string>& availableKeys
    );

    [[nodiscard]] const std::string& field() const noexcept { return field_; }

    [[nodiscard]] const std::string& dictName() const noexcept { return dictName_; }

    [[nodiscard]] const std::vector<std::string>& availableKeys() const noexcept
    {
        return availableKeys_;
    }

private:

    std::string field_;
    std::string dictName_;
    std::vector<std::string> availableKeys_;
};

/* @brief Does the fvSolution `solvers` dictionary hold settings for `field`? */
bool hasSolverSettings(const NeoN::Dictionary& solvers, const std::string& field);

/* @brief The `solvers` sub-dictionary of `field`, under its literal name.
 *
 * NeoN holds no regex keys: the Python fill writes each field a regex key covers
 * under the field's own name.
 *
 * @throws FvSolutionKeyNotFound when there is no such key.
 */
NeoN::Dictionary& solverSettings(NeoN::Dictionary& solvers, const std::string& field);

const NeoN::Dictionary& solverSettings(const NeoN::Dictionary& solvers, const std::string& field);

/* @brief Map the `solvers` entry of `field` to NeoN/Ginkgo settings, in place.
 *
 * A no-op when the case defines no settings for `field`. Mapping an entry twice must
 * not change it (mapFvSolution is not idempotent): it relies on mapFvSolution's
 * already-mapped short circuit.
 */
void mapSolverSettings(NeoN::Dictionary& solvers, const std::string& field);

void updateSolver(NeoN::Dictionary& solverDict);

void updatePreconditioner(NeoN::Dictionary& solverDict);

/* @brief Look up the equation under-relaxation factor for a field from fvSolution.
 *
 * Parses the OpenFOAM `relaxationFactors.equations` sub-dictionary and returns the
 * scalar relaxation factor for the given field. When `finalIter` is true only the
 * `<field>Final` key counts, with no fallback to `<field>`, as in OpenFOAM. Returns
 * std::nullopt when no entry exists -> the caller does not relax (a factor of 1 would still
 * apply the dominance clamp). Relaxation is optional: unlike OpenFOAM, a `default` entry is
 * ignored.
 *
 * Keeping this parsing separate means NeoFOAM::relax only ever
 * sees a plain scalar and stays OpenFOAM-dictionary-agnostic.
 *
 * @param fvSolution  The parsed fvSolution dictionary (e.g. RunTime::fvSolutionDict).
 * @param field       The field name (e.g. "U").
 * @param finalIter   Whether the final outer iteration is active (selects the *Final key).
 */
std::optional<NeoN::scalar>
lookupEqnRelaxation(const NeoN::Dictionary& fvSolution, const std::string& field, bool finalIter);

/* @brief Look up the explicit field under-relaxation factor for a field from fvSolution.
 *
 * Parses the OpenFOAM `relaxationFactors.fields` sub-dictionary and returns the scalar
 * relaxation factor for the given field. When `finalIter` is true only the `<field>Final` key
 * counts, with no fallback to `<field>`, as in OpenFOAM. Returns std::nullopt when no entry
 * exists -> the caller uses 1.0 -> the kernel is a no-op. Relaxation is optional: unlike
 * OpenFOAM, a `default` entry is ignored.
 *
 * `relaxationFactors.equations` and `relaxationFactors.fields` are independent dicts:
 * a field present only under `equations` (e.g. momentum `U`) returns nullopt here, so
 * field-URF is a no-op on it and momentum is never double-relaxed. Shares the int-tolerant,
 * isDict-guarded lookup body with lookupEqnRelaxation.
 *
 * @param fvSolution  The parsed fvSolution dictionary (e.g. RunTime::fvSolutionDict).
 * @param field       The field name (e.g. "p").
 * @param finalIter   Whether the final outer iteration is active (selects the *Final key).
 */
std::optional<NeoN::scalar>
lookupFieldRelaxation(const NeoN::Dictionary& fvSolution, const std::string& field, bool finalIter);

/* @brief Map an OpenFOAM fvSolution sub-dictionary to NeoN/Ginkgo settings.
 *
 * The returned dictionary additionally carries a "reportName" meta key holding
 * the Ginkgo solver/preconditioner label (e.g. "Ic+Cg") used by the per-solve
 * residual report. The Ginkgo backend's config parser ignores that key.
 *
 * @param solverDict  The OpenFOAM solver sub-dictionary (e.g. solvers/p).
 */
NeoN::Dictionary mapFvSolution(const NeoN::Dictionary& solverDict);

} // namespace NeoFOAM
