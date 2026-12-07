# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Phase 4 + 5 regression tests for ``neofoam.foam.fvSchemes`` /
``fvSolution`` per-spec subclass synthesis and ``.add(...)`` decorator.

Locks in:
- ``spec.config(fvSchemes)`` returns a per-spec subclass (not the base).
- Two specs that register ``fvSchemes`` get independent subclasses —
  ``.add(...)`` on one does not affect the other.
- ``.add(div="div(phi,U)")`` injects a typed Pydantic field whose alias
  matches the OpenFOAM key; ``populate_by_name=True`` lets Python code
  use the sanitized attribute name.
- The value side is validated against the scheme unions
  (``DdtScheme``, ``DivScheme``, …) — bad values raise.
- ``fvSolution.add("U", "p")`` adds entries under the ``solvers``
  sub-dictionary.
- ``.add(...)`` is composable and idempotent (re-adding a key is a
  no-op).
"""

import shutil
from pathlib import Path
from typing import Any

import pybFoam as pyf
import pytest
from pydantic import ValidationError
from solver.incompressibleFluidNeoN._regex_case import regex_solver_keys_case

from neofoam.foam import fvSchemes, fvSolution, transportFvSolution
from neofoam.foam.schemes._variant import OPENFOAM_CONTEXT
from neofoam.framework.model import Model
from neofoam.framework.solver import Solver
from neofoam.io import write_configs
from neofoam.tooling.casebuild import empty, write

# ---------------------------------------------------------------------------
# Subclass synthesis
# ---------------------------------------------------------------------------


def test_spec_config_returns_subclass_not_base() -> None:
    spec = Model("PerSpec")
    Sub = spec.config(fvSchemes)
    assert Sub is not fvSchemes
    assert issubclass(Sub, fvSchemes)


def test_two_specs_get_independent_subclasses() -> None:
    spec_a = Model("A")
    spec_b = Model("B")
    SubA = spec_a.config(fvSchemes)
    SubB = spec_b.config(fvSchemes)
    assert SubA is not SubB


def test_subclass_inherits_io_strategy_binding() -> None:
    spec = Model("IOInherit")
    Sub = spec.config(fvSchemes)
    assert Sub.io_config is fvSchemes.io_config


def test_solver_spec_works_too() -> None:
    """spec.config(fvSchemes) is identical on a SolverSpec."""
    spec = Solver("SolverWithFvSchemes")
    Sub = spec.config(fvSchemes)
    assert issubclass(Sub, fvSchemes)
    assert Sub in spec._config_classes


# ---------------------------------------------------------------------------
# .add(...) classmethod — fvSchemes
# ---------------------------------------------------------------------------


def test_add_injects_typed_field() -> None:
    spec = Model("AddInject")
    Sub = spec.config(fvSchemes)

    @Sub.add(div="div(phi,U)")
    def _op() -> None:
        pass

    assert "divSchemes" in Sub.model_fields
    sec = Sub.model_fields["divSchemes"].annotation
    assert "div_phi_U" in sec.model_fields
    # DivScheme is Annotated[Union[...], ...]; Pydantic unwraps to the Union.
    # Confirm by validating a known-good value through the field.
    field_alias = sec.model_fields["div_phi_U"].alias
    assert field_alias == "div(phi,U)"
    inst = sec.model_validate({"div(phi,U)": "Gauss linear"})
    assert inst.div_phi_U.type == "Gauss"


def test_add_multiple_entries_in_one_call() -> None:
    spec = Model("MultiKwarg")
    Sub = spec.config(fvSchemes)

    @Sub.add(div="div(phi,U)", grad="grad(U)", laplacian="laplacian(nuEff,U)")
    def _op() -> None:
        pass

    parsed = {
        "divSchemes": {"default": "none", "div(phi,U)": "Gauss linear"},
        "gradSchemes": {"default": "Gauss linear", "grad(U)": "Gauss linear"},
        "laplacianSchemes": {
            "default": "Gauss linear corrected",
            "laplacian(nuEff,U)": "Gauss linear corrected",
        },
    }
    inst = Sub.model_validate(parsed)
    assert inst.divSchemes.div_phi_U is not None
    assert inst.gradSchemes.grad_U is not None
    assert inst.laplacianSchemes.laplacian_nuEff_U is not None


def test_add_accumulates_across_calls() -> None:
    spec = Model("Accumulate")
    Sub = spec.config(fvSchemes)

    @Sub.add(div="div(phi,U)")
    def _op1() -> None:
        pass

    @Sub.add(div="div(phi,p)", grad="grad(p)")
    def _op2() -> None:
        pass

    sec = Sub.model_fields["divSchemes"].annotation
    assert "div_phi_U" in sec.model_fields
    assert "div_phi_p" in sec.model_fields


def test_add_is_idempotent() -> None:
    spec = Model("Idempotent")
    Sub = spec.config(fvSchemes)

    @Sub.add(div="div(phi,U)")
    def _op1() -> None:
        pass

    @Sub.add(div="div(phi,U)")
    def _op2() -> None:
        pass

    sec = Sub.model_fields["divSchemes"].annotation
    assert list(sec.model_fields).count("div_phi_U") == 1


def test_add_bad_value_raises_at_validation() -> None:
    spec = Model("BadValue")
    Sub = spec.config(fvSchemes)
    Sub.add(div="div(phi,U)")

    with pytest.raises(Exception):
        Sub.model_validate({"divSchemes": {"div(phi,U)": "notARealScheme garbage"}})


def test_add_typed_value_round_trips() -> None:
    spec = Model("Round")
    Sub = spec.config(fvSchemes)
    Sub.add(div="div(phi,U)")

    inst = Sub.model_validate({"divSchemes": {"div(phi,U)": "Gauss linear"}})
    assert inst.divSchemes.div_phi_U.type == "Gauss"


def test_add_unknown_section_passes_through_as_string() -> None:
    """Short names not in the table — e.g. wallDist — get str typing."""
    spec = Model("Unknown")
    Sub = spec.config(fvSchemes)
    Sub.add(wallDist="method")

    inst = Sub.model_validate({"wallDist": {"method": "meshWave"}})
    assert inst.wallDist.method == "meshWave"


def test_two_specs_dont_share_added_entries() -> None:
    spec_a = Model("Isolated_A")
    spec_b = Model("Isolated_B")
    SubA = spec_a.config(fvSchemes)
    SubB = spec_b.config(fvSchemes)

    SubA.add(div="div(phi,U)")
    SubB.add(grad="grad(p)")

    assert "divSchemes" in SubA.model_fields
    assert "divSchemes" not in SubB.model_fields
    assert "gradSchemes" in SubB.model_fields
    assert "gradSchemes" not in SubA.model_fields


# ---------------------------------------------------------------------------
# .add(...) classmethod — fvSolution
# ---------------------------------------------------------------------------


def test_fvsolution_add_creates_solvers_section() -> None:
    """Each field declares its entry plus the <field>Final companion.

    fvMatrix::solve selects the Final settings on the final outer
    iteration (in PISO mode: on every solve), so OpenFOAM needs both.
    """
    spec = Model("FvSolution")
    Sub = spec.config(fvSolution)
    Sub.add("U", "p")

    parsed = {
        "solvers": {
            "U": {"solver": "PBiCG"},
            "UFinal": {"solver": "PBiCG", "relTol": 0},
            "p": {"solver": "PCG"},
            "pFinal": {"solver": "PCG", "relTol": 0},
        }
    }
    inst = Sub.model_validate(parsed)
    assert inst.solvers["U"] == {"solver": "PBiCG"}
    assert inst.solvers["p"] == {"solver": "PCG"}
    assert inst.solvers["UFinal"] == {"solver": "PBiCG", "relTol": 0}
    assert inst.solvers["pFinal"] == {"solver": "PCG", "relTol": 0}


def test_fvsolution_add_requires_the_final_variant() -> None:
    spec = Model("FvSolutionNoFinal")
    Sub = spec.config(fvSolution)
    Sub.add("U")

    with pytest.raises(ValidationError):
        Sub.model_validate({"solvers": {"U": {"solver": "PBiCG"}}})


def test_fvsolution_add_can_leave_the_final_variant_optional() -> None:
    """A steady (SIMPLE) slice has no final outer iteration, so no Final solver."""
    spec = Model("FvSolutionOptionalFinal")
    Sub = spec.config(fvSolution)
    Sub.add("U", final_required=False)

    inst = Sub.model_validate({"solvers": {"U": {"solver": "PBiCG"}}})

    assert inst.solvers["U"] == {"solver": "PBiCG"}
    assert "UFinal" not in inst.solvers


#: A solver block as the OpenFOAM reader hands it over: every leaf as pybFoam types it.
_BLOCK_AS_READ = {
    "solver": "smoothSolver",
    "smoother": "symGaussSeidel",
    "tolerance": 1e-13,
    "relTol": 0.1,
    "maxIter": 50,
    "nSweeps": 2,
}


def _solver_block(block: dict[str, object]) -> dict[str, object]:
    spec = Model(f"FvSolutionTyped{len(block)}")
    Sub = spec.config(fvSolution)
    Sub.add("U", final_required=False)
    return Sub.model_validate({"solvers": {"U": block}}).solvers["U"]


def test_fvsolution_solver_block_loads_its_standard_controls_as_numbers() -> None:
    """``tolerance``/``relTol``/``maxIter`` are typed; any other key stays as read."""
    block = _solver_block(_BLOCK_AS_READ)

    assert block == {
        "solver": "smoothSolver",
        "smoother": "symGaussSeidel",
        "tolerance": 1e-13,
        "relTol": 0.1,
        "maxIter": 50,
        "nSweeps": 2,
    }
    assert [type(block[key]) for key in ("tolerance", "relTol", "maxIter")] == [float, float, int]


def test_fvsolution_solver_block_keeps_the_key_order_of_the_file() -> None:
    """The block is written back in dump order, so typing must not reorder it."""
    assert list(_solver_block(_BLOCK_AS_READ)) == list(_BLOCK_AS_READ)


def test_fvsolution_solver_block_rejects_a_tolerance_that_is_no_number() -> None:
    with pytest.raises(ValidationError):
        _solver_block({"solver": "PCG", "tolerance": "tight"})


def test_fvsolution_solver_block_keeps_the_component_controls_of_a_coupled_block() -> None:
    """A coupled solver sets one control per component; the file's text is written back."""
    block = {"solver": "smoothSolver", "tolerance": "( 1e-05 1e-05 1e-05 )", "relTol": "(0 0 0)"}

    assert _solver_block(block) == block


def test_fvsolution_solver_block_rejects_a_component_that_is_no_number() -> None:
    with pytest.raises(ValidationError):
        _solver_block({"solver": "smoothSolver", "tolerance": "(1e-05 tight 1e-05)"})


def test_fvsolution_passes_through_extra_sections() -> None:
    """PIMPLE / SIMPLE / relaxationFactors etc. pass through via extra='allow'."""
    spec = Model("FvSolutionExtra")
    Sub = spec.config(fvSolution)
    Sub.add("p")

    parsed = {
        "solvers": {"p": {"solver": "PCG"}, "pFinal": {"solver": "PCG"}},
        "PIMPLE": {"nOuterCorrectors": 1, "nCorrectors": 2},
    }
    inst = Sub.model_validate(parsed)
    assert inst.solvers["p"] == {"solver": "PCG"}
    # PIMPLE captured via extra="allow"
    assert getattr(inst, "PIMPLE") == {"nOuterCorrectors": 1, "nCorrectors": 2}


#: ``p`` under its own key, ``U`` under ``"(U|k|epsilon)"``, every ``Final`` under ``".*Final"``.
@pytest.fixture(scope="module")
def pattern_keys_case(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The regex-keyed cavity, built once per module."""
    return (
        regex_solver_keys_case().build_at(tmp_path_factory.mktemp("regexSolverKeys") / "case").path
    )


def _pattern_keys_slice(name: str, *fields: str) -> Any:
    Sub = Model(name).config(fvSolution)
    Sub.add(*fields)
    return Sub


@pytest.mark.parametrize(
    ("field", "solver"),
    [("p", "PCG"), ("U", "PBiCGStab"), ("pFinal", "PCG"), ("UFinal", "PCG")],
)
def test_fvsolution_reads_a_field_from_its_own_key_or_a_pattern(
    field: str, solver: str, pattern_keys_case: Path
) -> None:
    """OpenFOAM takes the exact key, else a pattern matching the whole field name."""
    inst = _pattern_keys_slice(f"FvSolutionCovers{field}", "p", "U").load(
        case_dir=pattern_keys_case
    )

    assert inst.solvers[field]["solver"] == solver


def test_fvsolution_holds_the_literal_keys_and_the_declared_fields(pattern_keys_case: Path) -> None:
    """A pattern key is no key of the config: ``k`` and ``epsilon`` are not declared."""
    inst = _pattern_keys_slice("FvSolutionVerbatim", "p", "U").load(case_dir=pattern_keys_case)

    assert list(inst.solvers) == ["p", "pFinal", "U", "UFinal"]


def test_fvsolution_reports_an_uncovered_field_as_missing(pattern_keys_case: Path) -> None:
    """A ``missing`` error lets a caller tell an absent slice from a broken one."""
    Sub = _pattern_keys_slice("FvSolutionUncovered", "p", "T")

    with pytest.raises(ValidationError) as caught:
        Sub.load(case_dir=pattern_keys_case)

    assert [(error["type"], error["loc"]) for error in caught.value.errors()] == [
        ("missing", ("solvers", "T"))
    ]


def test_fvsolution_loads_the_relaxation_factors_as_numbers(pattern_keys_case: Path) -> None:
    Sub = _pattern_keys_slice("FvSolutionRelaxation", "p")
    Sub.relax("U", "k", "epsilon", kind="equations")
    Sub.relax("p", kind="fields")
    inst = Sub.load(case_dir=pattern_keys_case)

    assert inst.relaxationFactors.equations == {"U": 0.7, "k": 0.7, "epsilon": 0.7, "UFinal": 1.0}
    assert inst.relaxationFactors.fields == {"p": 0.3, "pFinal": 1.0}


# ---------------------------------------------------------------------------
# form_defaults — runnable starter prefill for the required-but-defaultless fields
# ---------------------------------------------------------------------------


def test_fvschemes_form_defaults_is_a_valid_runnable_scaffold() -> None:
    # G2: the scheme fields are required-but-defaultless, so the form prefill would be
    # empty; form_defaults hands back a canonical scaffold that round-trips through the
    # subclass (a save-able starter), keyed by OpenFOAM alias.
    spec = Model("SchemeDefaults")
    Sub = spec.config(fvSchemes)
    Sub.add(
        ddt="ddt(U)",
        div=["div(phi,U)", "div((nuEff*dev2(T(grad(U)))))"],
        grad="grad(U)",
        laplacian="laplacian(nuEff,U)",
        snGrad="snGrad(p)",
        interpolation="interpolate(rAU)",
    )

    scaffold = Sub.form_defaults()
    assert scaffold is not None
    # Structured, not OpenFOAM text: this scaffold is the *form* prefill, and the case
    # wizard hands it to JSONForms alongside the JSON Schema. The two must agree — a
    # bare "Gauss upwind" matches no arm of the schema's object union, so the form fell
    # back to the first arm and displayed `none`. The OpenFOAM text is now opt-in, via
    # context={"format": "openfoam"} (see neofoam.foam.schemes._variant).
    # A convection div (a flux) gets bounded upwind; the stress divergence stays linear.
    assert scaffold["divSchemes"]["div(phi,U)"] == {
        "type": "Gauss",
        "interpolation": {"type": "upwind"},
    }
    assert scaffold["ddtSchemes"]["ddt(U)"] == {"type": "Euler"}

    # and it actually validates as an instance of the config
    inst = Sub.model_validate(scaffold)

    # ...which still writes the same OpenFOAM text a case file needs.
    text = inst.model_dump(by_alias=True, context=OPENFOAM_CONTEXT)
    assert text["divSchemes"]["div(phi,U)"] == "Gauss upwind"
    assert text["divSchemes"]["div((nuEff*dev2(T(grad(U)))))"] == "Gauss linear"
    assert text["ddtSchemes"]["ddt(U)"] == "Euler"
    assert text["laplacianSchemes"]["laplacian(nuEff,U)"] == "Gauss linear corrected"


def test_fvsolution_form_defaults_blocks_by_field_kind() -> None:
    spec = Model("SolverDefaults")
    Sub = spec.config(fvSolution)
    Sub.add("U", "p")

    scaffold = Sub.form_defaults()
    assert scaffold is not None
    solvers = scaffold["solvers"]
    # pressure → symmetric PCG/DIC; velocity → smoothSolver; Final tightens relTol to 0
    assert solvers["p"]["solver"] == "PCG"
    assert solvers["U"]["solver"] == "smoothSolver"
    assert solvers["pFinal"]["relTol"] == 0.0
    assert solvers["UFinal"]["relTol"] == 0.0
    Sub.model_validate(scaffold)


def test_transport_form_defaults_hold_the_optional_final_blocks() -> None:
    # A closure does not know whether its algorithm is steady: a transient run needs kFinal.
    Sub = Model("TransportDefaults").config(transportFvSolution)
    Sub.add("k", final_required=False)

    assert list(Sub.form_defaults()["solvers"]) == ["k", "kFinal"]


def test_transport_slice_loads_a_case_without_the_final_blocks() -> None:
    Sub = Model("TransportSteady").config(transportFvSolution)
    Sub.add("k", final_required=False)

    config = Sub.model_validate({"solvers": {"k": {"solver": "smoothSolver"}}})

    assert list(config.solvers) == ["k"]


def test_transport_form_defaults_none_when_nothing_declared() -> None:
    assert Model("EmptyTransport").config(transportFvSolution).form_defaults() is None


def test_fvsolution_form_defaults_includes_runnable_control_block() -> None:
    # A declared control section (PIMPLE) gets a runnable block — correctors keyed by
    # the section name plus the closed-domain pressure reference — so the starter runs
    # (the solver reads PIMPLE at run time though the schema models it as optional).
    spec = Model("SolverControls")
    Sub = spec.config(fvSolution)
    Sub.add("U", "p")
    Sub.add_controls("PIMPLE", pRefCell=int, pRefValue=float)

    scaffold = Sub.form_defaults()
    assert scaffold is not None
    pimple = scaffold["PIMPLE"]
    assert pimple["nCorrectors"] == 2
    assert pimple["pRefCell"] == 0 and pimple["pRefValue"] == 0
    Sub.model_validate(scaffold)


def test_form_defaults_none_when_nothing_declared() -> None:
    # An empty subclass has no required scheme/solver fields → no scaffold to offer.
    assert Model("EmptySchemes").config(fvSchemes).form_defaults() is None
    assert Model("EmptySolvers").config(fvSolution).form_defaults() is None


# ---------------------------------------------------------------------------
# OpenFOAM ``default`` shorthand — expands to the required per-operator keys
# ---------------------------------------------------------------------------


def test_default_shorthand_fills_missing_required_entries() -> None:
    """A section giving only ``default`` satisfies every required operator.

    OpenFOAM applies ``gradSchemes { default Gauss linear; }`` to every operator
    not spelled out. The typed per-operator fields are required, so without
    expansion a tutorial (or a minimally-authored case) that leans on ``default``
    fails to load. The before-validator fills the missing keys from ``default``.
    """
    spec = Model("DefaultFill")
    Sub = spec.config(fvSchemes)
    Sub.add(grad=["grad(U)", "grad(p)"])

    inst = Sub.model_validate({"gradSchemes": {"default": "Gauss linear"}})
    assert inst.gradSchemes.grad_U.type == "Gauss"
    assert inst.gradSchemes.grad_p.type == "Gauss"


def test_default_shorthand_does_not_override_explicit_entries() -> None:
    """Explicitly-named operators win; ``default`` only fills the gaps."""
    spec = Model("DefaultNoOverride")
    Sub = spec.config(fvSchemes)
    Sub.add(div=["div(phi,U)", "div(phi,T)"])

    inst = Sub.model_validate(
        {
            "divSchemes": {
                "default": "Gauss upwind",
                "div(phi,U)": "Gauss linearUpwind grad(U)",
            }
        }
    )
    # explicit override kept verbatim
    assert inst.divSchemes.div_phi_U.type == "Gauss"
    # Asserted on the OpenFOAM text form, which is what makes the merge readable; it is
    # opt-in via context= since the plain dump is now the structured shape the JSON
    # Schema describes (see neofoam.foam.schemes._variant).
    dumped = inst.model_dump(by_alias=True, context=OPENFOAM_CONTEXT)["divSchemes"]
    assert dumped["div(phi,U)"] == "Gauss linearUpwind grad(U)"
    # the omitted operator is filled from the (real) default
    assert dumped["div(phi,T)"] == "Gauss upwind"


def test_default_none_sentinel_is_not_expanded() -> None:
    """``default none`` is OpenFOAM's *no-default* sentinel — it must not fabricate a
    ``none`` value for an unlisted operator; the missing required key still fails."""
    spec = Model("DefaultNoneSentinel")
    Sub = spec.config(fvSchemes)
    Sub.add(div=["div(phi,U)", "div(phi,T)"])

    with pytest.raises(ValidationError):
        # only div(phi,U) is spelled out; ``default none`` must NOT fill div(phi,T)
        Sub.model_validate({"divSchemes": {"default": "none", "div(phi,U)": "Gauss upwind"}})


def test_default_none_sentinel_leaves_a_required_default_missing() -> None:
    """A slice that needs the ``default`` itself has none under ``default none``: no bad value."""
    spec = Model("DefaultNoneRequired")
    Sub = spec.config(fvSchemes)
    Sub.add(ddt="default")

    with pytest.raises(ValidationError) as raised:
        Sub.model_validate({"ddtSchemes": {"default": "none"}})

    assert [(e["type"], e["loc"]) for e in raised.value.errors()] == [
        ("missing", ("ddtSchemes", "default"))
    ]


def test_without_default_missing_required_entry_still_raises() -> None:
    """No ``default`` ⇒ a genuinely missing required operator still fails.

    Expansion must not weaken validation: a case that omits an operator and gives
    no ``default`` is incomplete and must be rejected, so validate_case keeps
    catching real gaps.
    """
    spec = Model("DefaultAbsent")
    Sub = spec.config(fvSchemes)
    Sub.add(grad=["grad(U)", "grad(p)"])

    with pytest.raises(ValidationError):
        Sub.model_validate({"gradSchemes": {"grad(U)": "Gauss linear"}})


# ---------------------------------------------------------------------------
# Undeclared entries — a form hands them over structured, a case file as tokens
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("entry", "token"),
    [
        (
            {"type": "Gauss", "interpolation": {"type": "linearUpwind", "grad_field": "grad(k)"}},
            "Gauss linearUpwind grad(k)",
        ),
        ({"type": "none"}, "none"),
        # a token the scheme union does not model stays the raw string it was read as
        ("Gauss LUST grad(k)", "Gauss LUST grad(k)"),
    ],
)
def test_undeclared_scheme_entry_is_dumped_as_its_openfoam_token(entry: object, token: str) -> None:
    """An undeclared key skips the typed fields, so a structured value has to be
    tokenised on the way in or the writer emits it as a sub-dictionary."""
    spec = Model("UndeclaredEntry")
    Sub = spec.config(fvSchemes)
    Sub.add(div="div(phi,U)")

    inst = Sub.model_validate({"divSchemes": {"div(phi,U)": "Gauss upwind", "div(phi,k)": entry}})

    dumped = inst.model_dump(by_alias=True, context=OPENFOAM_CONTEXT)["divSchemes"]
    assert dumped["div(phi,k)"] == token


def test_undeclared_scheme_entry_with_a_half_picked_scheme_is_rejected() -> None:
    """``Gauss`` without its interpolation is not writable; fail instead of guessing."""
    spec = Model("UndeclaredHalfPicked")
    Sub = spec.config(fvSchemes)
    Sub.add(div="div(phi,U)")

    with pytest.raises(ValidationError, match="interpolation"):
        Sub.model_validate(
            {"divSchemes": {"div(phi,U)": "Gauss upwind", "div(phi,k)": {"type": "Gauss"}}}
        )


_PITZ_DAILY = Path(__file__).parents[1] / "solver" / "incompressibleFluid" / "val_pitzDaily"


def test_fvsolution_loads_a_field_from_the_pattern_key_matching_it() -> None:
    """``"(U|nuTilda)"`` / ``"(U|nuTilda)Final"`` give ``U`` / ``UFinal``; no pattern is a key."""
    slice_cls = Model("PatternResolved").config(fvSolution)
    slice_cls.add("U")

    solvers = slice_cls.load(case_dir=_PITZ_DAILY).model_dump(by_alias=True)["solvers"]

    assert sorted(solvers) == ["U", "UFinal", "p", "pFinal"]
    assert (solvers["U"]["solver"], solvers["UFinal"]["relTol"]) == ("smoothSolver", 0.0)


# ---------------------------------------------------------------------------
# relax — declared relaxation factors resolve through the file's regex keys
# (``regexSolverKeys``: ``"(U|k|epsilon)" 0.7``, ``UFinal 1``, quoted ``"p" 0.3``)
# ---------------------------------------------------------------------------


def _relaxing_slice(name: str, equations: tuple[str, ...], fields: tuple[str, ...]) -> Any:
    slice_cls = Model(name).config(fvSolution)
    slice_cls.add("p")
    slice_cls.relax(*equations, kind="equations")
    slice_cls.relax(*fields, kind="fields")
    return slice_cls


def _relaxation(case: Path) -> Any:
    return pyf.dictionary.read(str(case / "system" / "fvSolution")).subDict("relaxationFactors")


@pytest.mark.parametrize(
    ("kind", "name", "factor"),
    [("equations", "k", 0.7), ("equations", "epsilon", 0.7), ("fields", "p", 0.3)],
)
def test_declared_factor_loads_from_the_regex_key_matching_it(
    kind: str, name: str, factor: float, pattern_keys_case: Path
) -> None:
    config = _relaxing_slice(f"RelaxesFromPattern{name}", ("k", "epsilon"), ("p",)).load(
        case_dir=pattern_keys_case
    )

    assert getattr(config.relaxationFactors, kind)[name] == factor


def test_declared_factor_the_file_lacks_is_absent_not_an_error(pattern_keys_case: Path) -> None:
    """OpenFOAM leaves a field without a factor unrelaxed."""
    config = _relaxing_slice("RelaxesAbsentT", ("T",), ()).load(case_dir=pattern_keys_case)

    assert "T" not in config.relaxationFactors.equations
    assert "TFinal" not in config.relaxationFactors.equations


def test_undeclared_name_is_no_key_of_the_config(pattern_keys_case: Path) -> None:
    config = _relaxing_slice("RelaxesOnlyU", ("U",), ()).load(case_dir=pattern_keys_case)

    assert config.relaxationFactors.equations == {"UFinal": 1.0, "U": 0.7}


def test_saving_an_unedited_factor_leaves_the_file_unchanged(
    tmp_path: Path, pattern_keys_case: Path
) -> None:
    case = Path(shutil.copytree(pattern_keys_case, tmp_path / "case"))
    before = (case / "system" / "fvSolution").read_bytes()

    write_configs([_relaxing_slice("SavesUnedited", ("U", "k"), ("p",)).load(case_dir=case)], case)

    assert (case / "system" / "fvSolution").read_bytes() == before


def test_saving_an_edited_factor_writes_it_literal_beside_the_regex_entry(
    tmp_path: Path, pattern_keys_case: Path
) -> None:
    case = Path(shutil.copytree(pattern_keys_case, tmp_path / "case"))
    config = _relaxing_slice("SavesEditedU", ("U", "k"), ()).load(case_dir=case)
    config.relaxationFactors.equations["U"] = 0.5

    write_configs([config], case)

    equations = _relaxation(case).subDict("equations")
    assert [str(key) for key in equations.keys()] == ["(U|k|epsilon)", "UFinal", "U"]
    assert equations.get[float]("U") == pytest.approx(0.5)
    assert equations.get[float]("k") == pytest.approx(0.7)


# ---------------------------------------------------------------------------
# field_factor — relaxation is optional: only an explicit entry counts, and on the
# final iteration only ``<name>Final`` (no fallback to ``<name>``)
# ---------------------------------------------------------------------------

_RELAXATION_CASES = Path(__file__).parent / "cases" / "relaxationFactors"

_FIELD_FACTORS = Model("FieldFactors").config(fvSolution)
_FIELD_FACTORS.relax("p", "T", "p_rgh", "k", kind="fields")


@pytest.mark.parametrize(
    ("case", "name", "final_iter", "factor"),
    [
        ("fieldEntries", "p", False, 0.3),
        ("fieldEntries", "p", True, 0.9),
        ("fieldEntries", "T", False, 0.7),
        ("fieldEntries", "T", True, 1.0),
        ("fieldEntries", "p_rgh", False, 0.5),
        ("fieldEntries", "p_rgh", True, 0.5),
        ("fieldEntries", "k", False, 1.0),
        ("fieldEntries", "k", True, 1.0),
        ("flatLayout", "p", False, 1.0),
        ("flatLayout", "p", True, 1.0),
        ("noRelaxationFactors", "p", False, 1.0),
        ("noRelaxationFactors", "p", True, 1.0),
    ],
)
def test_field_factor_reads_only_the_explicit_entry_of_the_iteration(
    case: str, name: str, final_iter: bool, factor: float
) -> None:
    """``T`` has no ``TFinal``, ``k`` only the ``default``; ``"p_rgh.*"`` covers both names."""
    factors = _FIELD_FACTORS.load_relaxation_factors(_RELAXATION_CASES / case)

    assert factors.field_factor(name, final_iter) == factor


def test_relaxation_factors_of_a_mesh_region_come_from_its_file(tmp_path: Path) -> None:
    """The case has no ``system/fvSolution``: only ``system/fluid/fvSolution`` relaxes p."""
    case = (
        empty() | write("system/fluid/fvSolution", {"relaxationFactors": {"fields": {"p": 0.6}}})
    ).build_at(tmp_path / "meshRegion")

    factors = _FIELD_FACTORS.load_relaxation_factors(case.path, "fluid")

    assert factors.field_factor("p", False) == 0.6


def test_fvsolution_solver_fields_are_the_added_fields() -> None:
    spec = Model("FvSolutionSolverFields")
    Sub = spec.config(fvSolution)
    Sub.add("U", "p")
    Sub.add("k", final_required=False)

    assert Sub.solver_fields() == ["U", "p", "k"]


def test_fvsolution_declared_solvers_hold_every_final_companion() -> None:
    spec = Model("FvSolutionDeclaredSolvers")
    Sub = spec.config(fvSolution)
    Sub.add("U")
    Sub.add("k", final_required=False)

    assert Sub.declared_solvers() == ["U", "UFinal", "k", "kFinal"]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
