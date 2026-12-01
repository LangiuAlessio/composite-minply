"""The CalculiX binary: ONE default, in ONE place, plus its resolution on the PATH.

Every module that runs ccx takes the binary from here, so that one campaign cannot run two
different ccx binaries on a machine with several versions installed, and so that the `ccx` field
written into the JSON records names the binary actually executed.

The module is deliberately dependency-free (not even numpy): every module of the bundle must be able to
import it without dragging anything along. That is why the default does NOT live in fe/ccx_runner.py,
which imports fe/plate_model.py and therefore numpy.
"""
from __future__ import annotations
import os
import shutil

#: Default binary: the one with which the published numbers were produced (CalculiX 2.21). Override it with the environment variable CCX_BIN.
DEFAULT = "ccx_2.21"

CCX = os.environ.get("CCX_BIN", DEFAULT)


def resolved() -> str:
    """The absolute path of the binary that will actually be executed, or the name if it is not on the PATH.

    This is what must be recorded as provenance in the JSON files, not the requested name: if the name
    does not resolve, the field says so instead of implying a binary that is not there.
    """
    return shutil.which(CCX) or f"{CCX} (NOT FOUND on PATH)"
