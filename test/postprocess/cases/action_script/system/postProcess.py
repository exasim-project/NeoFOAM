"""The example of doc/reference/postprocessing.rst ("Actions"): it only registers an action."""

from typing import Literal

from neofoam.framework.context import Context
from neofoam.postprocess import Action, TableSet

postProcess = TableSet()


@Action.register
class PrintTime(Action):
    type: Literal["printTime"] = "printTime"

    def execute(self, ctx: Context) -> None:
        print(self.name, ctx.time.value)
