"""The CalculiX binary: ONE default, in ONE place, plus its resolution on the PATH.

It exists to close F12 of the audit of 26/08/2026. Before that date the default lived in three
places with three different values -- `/opt/homebrew/bin/ccx` in fe/plate_model.py, `ccx_2.21` in
optimisers/constrained_search.py and fe/interlaminar.py, and a third, `ccx`, re-typed in the
experiments when writing the provenance field into the JSON files. Two consequences, both
silent: on a machine with several versions installed, shell and plate_model could run TWO
different ccx binaries in the same campaign without any log saying so; and the `ccx` field of the
JSON files might not be the binary actually executed (without CCX_BIN set, exp16 wrote
"ccx" while constrained_search had used "ccx_2.21"). It is the same pattern -- defaults that
diverge between modules -- already paid for with LOAD_SCALE 1.0/0.44.

The module is deliberately dependency-free (not even numpy): every module of the bundle must be able to
import it without dragging anything along. That is why the default does NOT live in fe/ccx_runner.py,
which imports fe/plate_model.py and therefore numpy.
"""
from __future__ import annotations
import os
import shutil

#: Historical default of the campaign modules, i.e. the one with which the published numbers were
#: produced (CalculiX 2.21). Override it with the environment variable CCX_BIN.
DEFAULT = "ccx_2.21"

CCX = os.environ.get("CCX_BIN", DEFAULT)


def resolved() -> str:
    """The absolute path of the binary that will actually be executed, or the name if it is not on the PATH.

    This is what must be recorded as provenance in the JSON files, not the requested name: if the name
    does not resolve, the field says so instead of implying a binary that is not there.
    """
    return shutil.which(CCX) or f"{CCX} (NON TROVATO sul PATH)"
