"""An action type that logs each call to ``actions.log`` in the case directory."""

from pathlib import Path
from typing import Literal

from neofoam.framework.context import Context
from neofoam.postprocess import Action, TableSet

postProcess = TableSet()


@Action.register
class LogCalls(Action):
    type: Literal["logCalls"] = "logCalls"

    def execute(self, ctx: Context) -> None:
        with Path("actions.log").open("a") as log:
            log.write(f"execute {ctx.time.value:g}\n")

    def finalize(self) -> None:
        with Path("actions.log").open("a") as log:
            log.write("finalize\n")
