"""Zero-setup launcher for the Operational Memory demo CLI (reads `.env`)."""

from __future__ import annotations

import sys
from pathlib import Path

_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from agent_memory.operational.demo import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
