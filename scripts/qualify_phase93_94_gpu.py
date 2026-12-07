#!/usr/bin/env python3
"""Invoke from the repository root with the pinned local Phase 71 snapshot."""
import os
from pathlib import Path
import sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nexus_expanse.stem_qualification import main

if __name__ == "__main__":
    raise SystemExit(main())
