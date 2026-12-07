# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Regression tests for ``ModelSpec.instantiate`` auto-load.

After ``model.config(Cls)`` is called and the model is instantiated
*without* a manifest entry, the framework auto-loads the config via
the class's ``@IOStrategy`` binding. This mirrors the solver-side
``spec.config(Cls)`` ergonomics.

Locks in:

- Class-form registration with no callback auto-loads from disk on
  ``instantiate(case_dir=…)``.
- Manifest-driven loading (``entry`` dict) still works (back-compat).
- Multi-class registration auto-loads every class and yields a
  ``SimpleNamespace``-shaped ``runtime.config``.
- Bare ``config()`` with no class and no callback still raises.
- A config whose file or sub-dict the case lacks reads its schema defaults,
  as an empty block would (``validate=False``), so optional blocks such as
  ``porosityProperties`` need no guard.
"""

from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from _templates.fluid import MESH_REGIONS

from neofoam.framework.model import Model
from neofoam.io import OF, YAML, BaseConfig, IOStrategy
from neofoam.turbulence.config import TurbulencePropertiesConfig


@IOStrategy(YAML("a.yaml"))
class AConfig(BaseConfig):
    a: int = 1


@IOStrategy(YAML("b.yaml"))
class BConfig(BaseConfig):
    b: str = "default"


@pytest.fixture
def case_dir(tmp_path: Path) -> Path:
    (tmp_path / "a.yaml").write_text(yaml.safe_dump({"a": 7}))
    (tmp_path / "b.yaml").write_text(yaml.safe_dump({"b": "hi"}))
    return tmp_path


def test_class_form_auto_loads_without_callback(case_dir: Path) -> None:
    spec = Model("AutoLoad")
    spec.config(AConfig)
    runtime = spec.instantiate(case_dir=case_dir)
    assert isinstance(runtime.config, AConfig)
    assert runtime.config.a == 7


def test_multi_class_registration_auto_loads_to_namespace(case_dir: Path) -> None:
    spec = Model("MultiAuto")
    spec.config(AConfig)
    spec.config(BConfig)
    runtime = spec.instantiate(case_dir=case_dir)
    assert isinstance(runtime.config, SimpleNamespace)
    assert isinstance(runtime.config.a_config, AConfig)
    assert isinstance(runtime.config.b_config, BConfig)
    assert runtime.config.a_config.a == 7
    assert runtime.config.b_config.b == "hi"


def test_load_callback_still_takes_precedence(case_dir: Path) -> None:
    """If @model.load is registered, the callback wins over auto-load."""
    spec = Model("CallbackWins")
    spec.config(AConfig)

    @spec.load
    def _load(case: Path, _instance_id: str) -> AConfig:
        return AConfig(a=999)  # custom — ignores file

    runtime = spec.instantiate(case_dir=case_dir)
    assert runtime.config.a == 999


def test_no_config_no_callback_raises(case_dir: Path) -> None:
    spec = Model("Bare")
    with pytest.raises(ValueError, match="cannot instantiate"):
        spec.instantiate(case_dir=case_dir)


@IOStrategy(OF("system/fvSolution", subdict="PIMPLE"))
class _PimpleBlockConfig(BaseConfig):
    nCorrectors: int = 1


@IOStrategy(OF("constant/porosityProperties"))
class _PorositySwitchConfig(BaseConfig):
    porosityEnabled: bool = False


_NO_ALGORITHM_BLOCK = Path(__file__).parent / "cases" / "no_algorithm_block"


def test_a_missing_block_loads_the_schema_defaults() -> None:
    """The case ships a PISO block only: the PIMPLE-bound config reads its defaults."""
    spec = Model("MissingBlock")
    spec.config(_PimpleBlockConfig)

    runtime = spec.instantiate(case_dir=_NO_ALGORITHM_BLOCK)

    assert runtime.config.nCorrectors == 1


def test_a_missing_file_loads_the_schema_defaults() -> None:
    """The case has no constant/porosityProperties: the config reads its defaults."""
    spec = Model("MissingFile")
    spec.config(_PorositySwitchConfig)

    runtime = spec.instantiate(case_dir=_NO_ALGORITHM_BLOCK)

    assert runtime.config.porosityEnabled is False


def test_a_scalar_where_the_block_belongs_raises(tmp_path: Path) -> None:
    """``PIMPLE 3;`` is malformed input, not a missing block: no silent defaults."""
    (tmp_path / "system").mkdir()
    (tmp_path / "system" / "fvSolution").write_text(
        "FoamFile { version 2.0; format ascii; class dictionary; object fvSolution; }\nPIMPLE 3;\n"
    )
    spec = Model("ScalarBlock")
    spec.config(_PimpleBlockConfig)

    with pytest.raises(TypeError, match="not a sub-dictionary"):
        spec.instantiate(case_dir=tmp_path)


def test_class_form_auto_loads_the_mesh_region_s_file(tmp_path: Path) -> None:
    # MESH_REGIONS: constant/turbulenceProperties is laminar, the solid's RAS
    case = MESH_REGIONS.build_at(tmp_path / "case").path
    spec = Model("RegionAutoLoad")
    spec.config(TurbulencePropertiesConfig)

    runtime = spec.instantiate(case_dir=case, mesh_region="solid")

    assert runtime.config.simulationType == "RAS"
