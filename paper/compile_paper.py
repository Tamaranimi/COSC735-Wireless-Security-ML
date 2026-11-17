from pathlib import Path
import subprocess
PAPER = Path(__file__).resolve().parent
for cmd in [
    ['pdflatex','-interaction=nonstopmode','main.tex'],
    ['biber','main'],
    ['pdflatex','-interaction=nonstopmode','main.tex'],
    ['pdflatex','-interaction=nonstopmode','main.tex'],
]:
    subprocess.check_call(cmd, cwd=PAPER)
print(PAPER / 'main.pdf')
