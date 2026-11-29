from pathlib import Path
import subprocess, shutil
PAPER = Path(__file__).resolve().parent
for cmd in [["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "main.tex"], ["biber", "main"], ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "main.tex"], ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "main.tex"]]:
    subprocess.check_call(cmd, cwd=PAPER)
shutil.copyfile(PAPER / "main.pdf", PAPER / "COSC735_Final_Paper.pdf")
print(PAPER / "COSC735_Final_Paper.pdf")
