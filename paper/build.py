from pathlib import Path
import subprocess, sys
ROOT=Path(__file__).resolve().parent
subprocess.check_call([sys.executable, str(ROOT/'scripts'/'generate_figures.py')])
subprocess.check_call([sys.executable, str(ROOT/'scripts'/'generate_tables.py')])
print('Regenerated figures and LaTeX tables.')
