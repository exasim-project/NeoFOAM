# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2025 NeoFOAM authors

import sys
from importlib import metadata
from pathlib import Path
from typing import Callable, Optional

import typer

from neofoam.core.entry_points import cli_entry_points, load_plugins, solver_entry_points
from neofoam.solver.icofoam import IcoFoam
from neofoam.solver.incompressibleFluid import run as run_incompressible_fluid
from neofoam.solver.incompressibleFluidNeoN import run as run_neon
from neofoam.solver.incompressibleVoF import run as run_incompressible_vof
from neofoam.solver.incompressibleVoFNeoN import run as run_incompressible_vof_neon
from neofoam.solver.neoIcoFoam import NeoIcoFoam
from neofoam.solver.neoPimpleFoam import NeoPimpleFoam
from neofoam.solver.pimplefoam import PimpleFoam
from neofoam.telemetry.report import write_chrome_trace, write_summary_plot
from neofoam.tooling.study.study import setup_run

app = typer.Typer()


@app.callback()
def _load_plugins() -> None:
    # Before any command, so plugin models are registered when a case resolves its families.
    load_plugins()


#: Kept in sync by hand with ``verification.dropin.execute.POSTPROCESS_NOT_IMPLEMENTED``
#: (not imported — ``cli`` and ``tooling.workflow`` are deliberately not coupled).
_POSTPROCESS_NOT_IMPLEMENTED = "solver -postProcess mode not implemented"


def _reject_postprocess(argv: list[str]) -> None:
    """Exit on ``-postProcess``, which no neofoam solver implements."""
    if "-postProcess" in argv:
        typer.echo(f"neofoam: {_POSTPROCESS_NOT_IMPLEMENTED}", err=True)
        raise typer.Exit(code=1)


# Solver command group
solver_app = typer.Typer()

app.add_typer(solver_app, name="solver", help="Run foam solvers.")

# MCP server command group
mcp_app = typer.Typer()

app.add_typer(mcp_app, name="mcp", help="Run the NeoFOAM MCP server.")

# Telemetry visualization command group
telemetry_app = typer.Typer()

app.add_typer(telemetry_app, name="telemetry", help="Visualize solver telemetry traces.")


@telemetry_app.command("trace")
def telemetry_trace(
    case: Path = typer.Argument(
        ..., help="Case directory (or its telemetry/ dir) holding rank*.spans.jsonl."
    ),
    output: Optional[Path] = typer.Option(
        None, "--output", "-o", help="Output file (default: <telemetry>/trace.json)."
    ),
) -> None:
    """Export the trace as a Chrome Trace-Event ``trace.json``.

    Open the file in https://ui.perfetto.dev or ``chrome://tracing`` for a
    zoomable Gantt/flame timeline (one process row per MPI rank).
    """
    written = write_chrome_trace(case, output)
    typer.echo(f"Wrote {written}")
    typer.echo("Open it in https://ui.perfetto.dev or chrome://tracing")


@telemetry_app.command("plot")
def telemetry_plot(
    case: Path = typer.Argument(
        ..., help="Case directory (or its telemetry/ dir) holding rank*.summary.json."
    ),
    output: Optional[Path] = typer.Option(
        None, "--output", "-o", help="Output image (default: <telemetry>/summary.png)."
    ),
    top: Optional[int] = typer.Option(None, "--top", help="Keep only the N slowest operations."),
    rank: Optional[int] = typer.Option(
        None, "--rank", help="Which rank's summary to plot (default: lowest)."
    ),
) -> None:
    """Render the per-operation total wall-clock as a bar-chart image (PNG)."""
    written = write_summary_plot(case, output, top=top, rank=rank)
    typer.echo(f"Wrote {written}")


@mcp_app.command("serve")
def mcp_serve(
    host: str = typer.Option("127.0.0.1", "--host", help="Bind host."),
    port: int = typer.Option(8000, "--port", help="Bind port."),
    root: Optional[str] = typer.Option(
        None,
        "--root",
        help=(
            "Confine every case path under this directory (relative paths only; "
            "escapes are rejected). Recommended when the server is reachable by an "
            "untrusted client. Omit only for trusted/local use, where absolute paths "
            "are allowed."
        ),
    ),
    reload: bool = typer.Option(
        False,
        "--reload",
        help=(
            "Restart the server when the neofoam source changes (dev only; needs an "
            "editable install). Off by default."
        ),
    ),
) -> None:
    """Start the NeoFOAM MCP server (blocking, one process).

    The server is solver-agnostic: each tool takes a ``solver`` argument
    (default ``incompressibleFluid``) resolved per call.
    """
    # noqa below: mcp.app imports fastapi unguarded, so keep this optional [mcp]
    # dep out of module-import time (CLI must import without the mcp extra).
    from neofoam.mcp.app import serve  # noqa: PLC0415

    serve(host=host, port=port, root=root, reload=reload)


@solver_app.command(context_settings={"allow_extra_args": True, "ignore_unknown_options": True})
def icofoam(ctx: typer.Context) -> None:
    """Transient solver for incompressible, laminar flow of Newtonian fluids."""
    _reject_postprocess(ctx.args)
    # Only pass the extra args (not the Typer command path)
    argv = [sys.argv[0]] + [str(arg) for arg in ctx.args]

    icoFoam = IcoFoam(argv)
    icoFoam.run()


@solver_app.command(context_settings={"allow_extra_args": True, "ignore_unknown_options": True})
def pimplefoam(ctx: typer.Context) -> None:
    """Transient solver for incompressible, turbulent flow of Newtonian fluids"""
    _reject_postprocess(ctx.args)

    # Only pass the extra args (not the Typer command path)
    argv = [sys.argv[0]] + [str(arg) for arg in ctx.args]

    pimpleFoam = PimpleFoam(argv)
    pimpleFoam.run()


@solver_app.command(context_settings={"allow_extra_args": True, "ignore_unknown_options": True})
def neoicofoam(ctx: typer.Context) -> None:
    """Transient solver for incompressible, laminar flow using NeoN bindings."""
    _reject_postprocess(ctx.args)
    argv = [sys.argv[0]] + [str(arg) for arg in ctx.args]

    solver = NeoIcoFoam(argv)
    solver.run()


@solver_app.command(context_settings={"allow_extra_args": True, "ignore_unknown_options": True})
def neopimplefoam(ctx: typer.Context) -> None:
    """Transient incompressible PIMPLE solver using NeoN bindings."""
    _reject_postprocess(ctx.args)
    argv = [sys.argv[0]] + [str(arg) for arg in ctx.args]

    solver = NeoPimpleFoam(argv)
    solver.run()


@solver_app.command(
    name="incompressiblefluid",
    context_settings={"allow_extra_args": True, "ignore_unknown_options": True},
)
def incompressiblefluid(ctx: typer.Context) -> None:
    """Transient PIMPLE solver for incompressible Newtonian flow."""
    _reject_postprocess(ctx.args)
    argv = [sys.argv[0]] + [str(arg) for arg in ctx.args]
    run_incompressible_fluid(argv)


@solver_app.command(
    name="incompressiblevof",
    context_settings={"allow_extra_args": True, "ignore_unknown_options": True},
)
def incompressiblevof(ctx: typer.Context) -> None:
    """incompressibleVoF - interFoam-style VoF solver with surface tension and gravity."""
    _reject_postprocess(ctx.args)
    argv = [sys.argv[0]] + [str(arg) for arg in ctx.args]
    run_incompressible_vof(argv)


@solver_app.command(
    name="incompressiblefluidneon",
    context_settings={"allow_extra_args": True, "ignore_unknown_options": True},
)
def incompressiblefluidneon(ctx: typer.Context) -> None:
    """Transient PIMPLE solver for incompressible flow (NeoN backend)."""
    _reject_postprocess(ctx.args)
    argv = [sys.argv[0]] + [str(arg) for arg in ctx.args]
    run_neon(argv)


@solver_app.command(
    name="incompressiblevofneon",
    context_settings={"allow_extra_args": True, "ignore_unknown_options": True},
)
def incompressiblevofneon(ctx: typer.Context) -> None:
    """incompressibleVoFNeoN - interFoam-style VoF solver (NeoN backend; laminar, sigma 0)."""
    _reject_postprocess(ctx.args)
    argv = [sys.argv[0]] + [str(arg) for arg in ctx.args]
    run_incompressible_vof_neon(argv)


def _plugin_solver_command(entry_point: metadata.EntryPoint) -> Callable[[typer.Context], None]:
    """Build the CLI command that runs a ``neofoam.solvers`` entry point."""

    def command(ctx: typer.Context) -> None:
        _reject_postprocess(ctx.args)
        argv = [sys.argv[0]] + [str(arg) for arg in ctx.args]
        try:
            run = entry_point.load()
        except Exception as exc:
            raise RuntimeError(
                f"neofoam solver {entry_point.name!r} ({entry_point.value}) failed to load: {exc}"
            ) from exc
        run(argv)

    return command


def _add_plugin_solvers(solvers: typer.Typer) -> None:
    """Add one lower-cased ``solvers`` command per ``neofoam.solvers`` entry point."""
    taken = {
        (command.name or (command.callback.__name__ if command.callback else "")).lower()
        for command in solvers.registered_commands
    }
    for entry_point in solver_entry_points():
        command_name = entry_point.name.lower()
        if command_name in taken:
            raise ValueError(
                f"plugin solver {entry_point.name!r} ({entry_point.value}) clashes with the "
                f"existing solver command {command_name!r}"
            )
        taken.add(command_name)
        solvers.command(
            name=command_name,
            help=f"Plugin solver from {entry_point.value}.",
            context_settings={"allow_extra_args": True, "ignore_unknown_options": True},
        )(_plugin_solver_command(entry_point))


_add_plugin_solvers(solver_app)


@app.command()
def preprocess(case: Path) -> None:
    """Run ONLY the mesh preprocessing pipeline for <case> and stop (no time loop).

    <case> may be any path (absolute or relative to the cwd); the pipeline runs
    from inside the case, so it need not be the working directory.
    """
    # Imported at call time so tests can monkeypatch neofoam.tools.run.run_preprocess.
    from neofoam.tools.run import run_preprocess  # noqa: PLC0415

    run_preprocess([sys.argv[0], "-case", str(case)])


# Parameter-study plumbing: only the Snakefiles that Study.export writes call it
study_app = typer.Typer()

app.add_typer(study_app, name="study", hidden=True, help="Parameter studies (Snakefile plumbing).")


@study_app.command("setup", hidden=True)
def study_setup(
    study: Path = typer.Argument(..., help="The study.json Study.export wrote."),
    workflow: str = typer.Argument(..., help="The workflow of the run."),
    run_id: str = typer.Argument(..., metavar="ID", help="The run's id: its row in the table."),
) -> None:
    """Set up one run in runs/<workflow>/<id> with every step but run (a Snakefile line).

    Run it in the folder of the exported Snakefile, as its rules do.
    """
    setup_run(study, workflow, run_id)


def _load_command_group(entry_point: metadata.EntryPoint) -> typer.Typer:
    """Load the Typer group a ``neofoam.cli`` entry point names."""
    try:
        group = entry_point.load()
    except Exception as exc:
        raise RuntimeError(
            f"neofoam command {entry_point.name!r} ({entry_point.value}) failed to load: {exc}"
        ) from exc
    if not isinstance(group, typer.Typer):
        raise TypeError(
            f"neofoam command {entry_point.name!r} ({entry_point.value}) is a "
            f"{type(group).__name__}, not a typer.Typer"
        )
    return group


def _add_plugin_commands(cli: typer.Typer) -> None:
    """Add one ``neofoam <name>`` command group per ``neofoam.cli`` entry point."""
    taken = {group.name for group in cli.registered_groups} | {
        command.name or (command.callback.__name__ if command.callback else "")
        for command in cli.registered_commands
    }
    for entry_point in cli_entry_points():
        if entry_point.name in taken:
            raise ValueError(
                f"plugin command {entry_point.name!r} ({entry_point.value}) clashes with the "
                f"existing command {entry_point.name!r}"
            )
        taken.add(entry_point.name)
        cli.add_typer(_load_command_group(entry_point), name=entry_point.name)


_add_plugin_commands(app)


if __name__ == "__main__":
    app()
