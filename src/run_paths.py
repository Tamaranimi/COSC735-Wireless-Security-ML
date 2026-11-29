import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

def run_root():
    value = os.environ.get("AWID3_RUN_DIR")
    if not value:
        raise RuntimeError("Use python src/reproduce.py --help to create an isolated run.")
    root = Path(value).resolve()
    if root.parent != (REPO / "runs").resolve() or not root.is_dir():
        raise RuntimeError("Run directory must be an existing direct child of runs/.")
    return root
