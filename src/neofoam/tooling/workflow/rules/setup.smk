# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors
#
# Per case: clone the base case, apply the case's config payloads (laid over the
# clone's when MERGE), copy the built mesh in from the case's mesh mini-case and
# run the base pipeline's tools the mesh chain (MESH_TOOL_INPUT) did not run
# (setFields ...) on it; they are recorded in preprocess.done.yaml and the clone's
# preprocess.yaml is removed, so nothing ever re-meshes it. The mesh dir
# (_mesh_dir_of) matches the mesh chain's MESH_STEM (meshes/{mesh}).
# Consumes header globals: SOLVER, BASE_CASE, _mesh_dir_of, MESH_DONE,
# MESH_TOOL_INPUT, MERGE.
rule setup:
    input:
        cfg="configs/{case}/setup.json",
        mesh=lambda wc: f"{_mesh_dir_of(wc)}/{MESH_DONE}",
    output:
        "cases/{case}/.applied.json"
    params:
        solver=lambda wc: SOLVER,
        base=lambda wc: BASE_CASE,
        mesh_dir=lambda wc: _mesh_dir_of(wc),
        mesh_tools=lambda wc: "".join(f" --mesh-tool {tool}" for tool in MESH_TOOL_INPUT),
        merge=lambda wc: " --merge" if MERGE else "",
    shell:
        "python -m neofoam.tooling.workflow.sweep_runner setup"
        " --solver {params.solver} --base '{params.base}'"
        " --case 'cases/{wildcards.case}' --config '{input.cfg}'"
        " --mesh-src '{params.mesh_dir}'{params.mesh_tools} --stamp '{output}'{params.merge}"
