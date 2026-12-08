#!/usr/bin/env python3
"""Interactive Visual GUI & Live M4 Pro Generation Race Server entrypoint for ``mlx-gtkv``."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from mlx_gtkv.server import ALLOWED_GTKV_RACE_VARIANTS, create_app, main  # noqa: E402,F401

if __name__ == "__main__":
    raise SystemExit(main())
