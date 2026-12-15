# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The Snakefile of a study: a rule per workflow and one for the final function."""

import json
import re
import shlex
from collections.abc import Sequence
from typing import Any, Optional, Union

from neofoam.tooling.casebuild.workflow import Final, Param, Workflow, launched

Stages = Sequence[Sequence[Workflow]]

#: What a ``{...}`` placeholder of a ``run`` arg is in a ``shell:`` block.
_PLACEHOLDERS = {"{study_dir}": "{STUDY_DIR:q}", "{threads}": "{threads}"}


def snakefile(stages: Stages, final: Optional[Final], title: str, study_dir: str) -> str:
    """The Snakefile text; *study_dir* is the study's folder relative to the Snakefile's."""
    workflows = [w for stage in stages for w in stage]
    head = [
        f"# The study {title}, written by Study.export: change the study, then export again.",
        "import sys",
        "from pathlib import Path",
        "",
        "from neofoam.tooling.study.tables import checked_table, files_in, run_path, runs_table",
        "",
        f"STUDY_DIR = Path(workflow.basedir, {json.dumps(study_dir)}).resolve()",
    ]
    if final:
        module, function = final.function.split(":")
        head += ["sys.path.insert(0, str(STUDY_DIR))", f"from {module} import {function}"]
    head += ["", *(f"{_var(w)} = {_read(w)}" for w in workflows)]
    head += ["", "", "wildcard_constraints:", '    id="[^/]+",']
    rules = [_target_rule(stages[-1], final)]
    rules += [
        _workflow_rule(stages[i - 1] if i else (), w) for i, s in enumerate(stages) for w in s
    ]
    return "\n".join(head) + "\n\n\n" + "\n\n".join(rules)


def _var(w: Workflow) -> str:
    """The Snakefile variable holding a workflow's table."""
    return w.name.upper()


def _read(w: Workflow) -> str:
    return f"checked_table(STUDY_DIR / {json.dumps(w.table)}, {json.dumps(w.columns())})"


def _tables(workflows: Sequence[Workflow]) -> str:
    return "{" + ", ".join(f'"{w.name}": {_var(w)}' for w in workflows) + "}"


def _rule(name: str, sections: Sequence[tuple[str, Sequence[str]]]) -> str:
    """A Snakefile rule; each section's lines are indented under its keyword."""
    text = f"rule {name}:\n"
    for keyword, lines in sections:
        if lines:
            text += f"    {keyword}:\n" + "".join(f"        {line}\n" for line in lines)
    return text


def _paths(w: Workflow) -> list[str]:
    """What a workflow's rule writes: its declared outputs, else its runs' folders."""
    return [f"runs/{w.name}/{{id}}/{path}" for path in w.outputs()] or [f"runs/{w.name}/{{id}}/"]


def _output(path: str) -> str:
    """A rule's output; a trailing ``/`` marks a folder."""
    return f"directory({json.dumps(path[:-1])})," if path.endswith("/") else f"{json.dumps(path)},"


def _shell_word(arg: Any) -> str:
    """A ``run`` arg in a ``shell:`` block: a param from ``params``, the rest shell-quoted."""
    if isinstance(arg, Param):
        return f"{{params.{arg.name}:q}}"
    pieces = re.split("(" + "|".join(map(re.escape, _PLACEHOLDERS)) + ")", str(arg))
    if len(pieces) == 1:
        return _escaped(shlex.quote(pieces[0]))
    return "".join(
        _PLACEHOLDERS[p] if i % 2 else _escaped(shlex.quote(p)) if p else ""
        for i, p in enumerate(pieces)
    )


def _escaped(text: str) -> str:
    """*text* with its braces doubled, so Snakemake leaves them as written."""
    return text.replace("{", "{{").replace("}", "}}")


def _command(args: dict[str, Any], log: str, nps: Sequence[Union[int, Param]]) -> str:
    """A ``run`` step as a shell line, its output in *log* as when run here."""
    np = args.get("np", 1)
    words = [_shell_word(arg) for arg in launched(args["args"], np)]
    if not set(nps) <= {1, np}:  # the rule's threads are another step's np
        words = [word.replace("{threads}", _shell_word(np)) for word in words]
    return " ".join(words) + f" > {_shell_word(log)} 2>&1"


def _threads(w: Workflow) -> list[str]:
    """A rule's ``threads``: the largest ``np`` of its runs, read per row for a param."""
    constant = max([n for n in w.nps() if isinstance(n, int)], default=1)
    cells = [f'int({_var(w)}[wc.id]["{n.name}"])' for n in w.nps() if isinstance(n, Param)]
    if not cells:
        return [str(constant)] if constant > 1 else []
    terms = list(dict.fromkeys(cells)) + ([str(constant)] if constant > 1 else [])
    return [f"lambda wc: {terms[0]}" if len(terms) == 1 else f"lambda wc: max({', '.join(terms)})"]


def _python_text(line: str) -> str:
    """*line* as it must appear in a triple-quoted Python string to read as written."""
    return line.replace("\\", "\\\\").replace('"', '\\"')


def _workflow_rule(upstream: Sequence[Workflow], w: Workflow) -> str:
    """The rule of one workflow: what its setup reads as input, its setup line, its commands."""
    lookup = f"lambda wc: run_path({_var(w)}[wc.id]"
    inputs = ['"study.json",', f"files_in(STUDY_DIR / {json.dumps(w.template)}),"]
    words = [str(arg) for args in w.args("run") for arg in args["args"]]
    files = [word.removeprefix("{study_dir}/") for word in words if word.startswith("{study_dir}/")]
    inputs += [f"files_in(STUDY_DIR / {json.dumps(file)})," for file in dict.fromkeys(files)]
    inputs += [
        f"take_{i}={lookup}[{json.dumps(take['by'])}], {_tables(upstream)}, "
        f"{json.dumps(take['path'])}),"
        for i, take in enumerate(w.args("take"))
    ]
    params = [
        f'{column}=lambda wc: {_var(w)}[wc.id]["{column}"],'
        for column in w.columns(("configs", "patch", "run"))
    ]
    shell = [f"neofoam study setup study.json {w.name} {{wildcards.id:q}}"]
    commands = [_command(args, log, w.nps()) for args, log in zip(w.args("run"), w.logs())]
    shell += [f"cd runs/{w.name}/{{wildcards.id:q}}", *commands] if commands else []
    sections = [("input", inputs), ("output", [_output(p) for p in _paths(w)]), ("params", params)]
    sections += [("threads", _threads(w))]
    return _rule(w.name, [*sections, ("shell", ['"""', *map(_python_text, shell), '"""'])])


def _target_rule(last: Sequence[Workflow], final: Optional[Final]) -> str:
    """The first rule: the final function over the last stage's runs, else ``rule all``."""
    if final is None:
        paths = [(w, path.rstrip("/")) for w in last for path in _paths(w)]
        return _rule(
            "all", [("input", [f"expand({json.dumps(p)}, id={_var(w)})," for w, p in paths])]
        )
    module, function = final.function.split(":")
    inputs = [f"STUDY_DIR / {json.dumps(module + '.py')},"]
    inputs += [
        f"expand({json.dumps(f'runs/{w.name}/{{id}}/{file}')}, id={_var(w)}),"
        for file in final.runs.values()
        for w in last
    ]
    call = [
        f"{function}(",
        *(f"    {name}=runs_table({_tables(last)})," for name in final.runs),
        *(f"    {name}=Path(output.{name})," for name in final.outputs),
        ")",
    ]
    outputs = [f"{name}={json.dumps(path)}," for name, path in final.outputs.items()]
    return _rule(function, [("input", inputs), ("output", outputs), ("run", call)])
