# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""setAlphaField tool: initialise volume fractions from a case's ``set_alpha`` function."""

import logging
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel

from neofoam.core.case_module import CaseModuleLoader
from neofoam.framework.initialization import InitStep, InitStepExecutionError
from neofoam.framework.tools import Tool
from neofoam.preprocess.apply import IsoVolumeFractions, apply_volume_fractions

from .registry import register_tool
from .set_fields import is_restart

logger = logging.getLogger(__name__)

SCRIPT_FILE = "system/setAlphaField.py"

_LOADER = CaseModuleLoader(
    module_name="neofoam_case_set_alpha_field",
    families=("Node",),
    kind="setAlphaField",
)

_SetAlpha = Callable[[Any], Mapping[str, IsoVolumeFractions]]


class SetAlphaFieldStep(BaseModel):
    """Initialise volume fractions from the case's ``system/setAlphaField.py``.

    Use it for a sharp interface cut from a level set
    (:func:`~neofoam.preprocess.iso_volume_fractions`); use ``setFields`` for regions of
    constant values. The script's ``set_alpha(mesh)`` returns ``{field name:
    IsoVolumeFractions}``, and each field must already exist in the start time
    directory, whose boundary condition types are kept. On a restart (the case holds a
    time directory older than the one the run starts from) the step logs a warning and
    leaves the fields as they are, because the solver resolves the same
    ``system/preprocess.yaml`` again at start. Declare it after the mesh tool::

        tools:
          - tool: blockMesh
          - tool: setAlphaField
            depends_on: [blockMesh]
    """

    tool: Literal["setAlphaField"]


setAlphaFieldTool = Tool("setAlphaField", consumes_mesh=True)


def _load_set_alpha(case_dir: Path) -> _SetAlpha:
    """The case script's ``set_alpha`` function."""
    module = _LOADER.load(case_dir, SCRIPT_FILE)
    if module is None:
        raise ValueError(
            f"setAlphaField: {case_dir} has no {SCRIPT_FILE} — remove the tool from "
            f"system/preprocess.yaml or add the script"
        )
    set_alpha: Any = getattr(module, "set_alpha", None)
    if not callable(set_alpha):
        raise ValueError(f"setAlphaField: {SCRIPT_FILE} must define a function set_alpha(mesh)")
    return set_alpha  # type: ignore[no-any-return]


# The script is loaded and the mesh resolved from the live ``ctx`` at call time, for the
# same reason as in neofoam.tools.set_fields, whose restart guard this step shares.
@setAlphaFieldTool.build
def _build_set_alpha_field(cfg: SetAlphaFieldStep) -> list[InitStep]:
    def run(ctx: dict[str, Any]) -> Any:
        mesh = ctx["_prev_mesh"]
        case_dir = Path(".")
        time_name = str(mesh.time().timeName())
        if is_restart(case_dir, time_name):
            logger.warning(
                "preprocess.setAlphaField: skipped — the run starts at %s, which is not the "
                "case's earliest time directory, so this is a restart and the fields are "
                "left as they are",
                time_name,
            )
            return mesh
        fractions = _load_set_alpha(case_dir)(mesh)
        try:
            apply_volume_fractions(mesh, fractions)
        except (ValueError, TypeError):
            raise
        except Exception as exc:  # binding-level failure
            raise InitStepExecutionError("preprocess.setAlphaField", [], exc) from exc
        return mesh

    return [InitStep(name="preprocess.setAlphaField", initializer=run)]


register_tool(setAlphaFieldTool)
