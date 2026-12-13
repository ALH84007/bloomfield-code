"""Locations of frozen inputs and new reproduction outputs."""

import os
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
INPUTS = Path(os.environ.get("BLOOMFIELD_INPUT_ROOT", CODE / "inputs")).resolve()
RUNS = Path(os.environ.get("BLOOMFIELD_OUTPUT_ROOT", CODE / "runs")).resolve()
