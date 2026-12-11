# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors
#
# An extra rule file of the kind a benchmark includes: it consumes every case's
# done marker through the `cases` global of the generated Snakefile.
rule report:
    input:
        expand("cases/{case}/done", case=cases)
    output:
        "report.txt"
    shell:
        "ls {input} > {output}"
