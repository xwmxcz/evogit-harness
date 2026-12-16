"""ModelScope Studio (创空间 / Agent 智能工坊) standard entrypoint (`python app.py`).

Starts the unattended EvoGit-Harness task/game dispatch service and read-only
RSI Observatory on `0.0.0.0:${PORT:-7860}`.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from evogit_harness.server.service import run_modelscope_server  # noqa: E402


if __name__ == "__main__":
    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", "7860"))
    run_modelscope_server(host=host, port=port)
