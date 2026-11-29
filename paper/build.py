from pathlib import Path
import subprocess, sys
PAPER = Path(__file__).resolve().parent
subprocess.check_call([sys.executable, str(PAPER / "build_vectors.py")], cwd=PAPER)
