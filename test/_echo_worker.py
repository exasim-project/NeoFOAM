# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Emit the worker's arguments and working directory, for ``test_helpers``."""

import os
import sys

from _worker import emit

if __name__ == "__main__":
    emit({"args": sys.argv[1:], "cwd": os.getcwd(), "FOAM_SIGFPE": os.environ["FOAM_SIGFPE"]})
