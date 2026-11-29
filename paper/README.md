# COSC 735 manuscript — revised APA preprint

Authoritative PDF: `main.pdf` in this standalone Overleaf package; `COSC735_Final_Paper.pdf` in the implementation repository. The editable source is `main.tex`. References use biblatex APA (Biber); the manuscript retains numbered scientific preprint sections. The synchronized Word copy uses the same text, section order, APA citations, equations and high-resolution images of the vector tables and figures; Word pagination can differ. Use the PDF for fixed-layout submission.

Compile: `pdflatex -interaction=nonstopmode -halt-on-error main.tex`, `biber main`, then pdfLaTeX twice. Overleaf: pdfLaTeX and Biber. Install Python dependencies with `python -m pip install -r requirements.txt`; run `python build_vectors.py` to regenerate all 13 vector assets from archived CSV evidence and editable table definitions. No model retraining is required. `LITERATURE_AUDIT.md` records the targeted literature audit, including full-text access limitations.

The older `figures/`, `scripts/`, `results/`, and `table_*.tex` files in the existing repository are retained as historical primary-study materials; the current manuscript uses `vector/`, `evidence/`, and `build_vectors.py`. Run `python build.py` and then `python compile_paper.py` from the paper directory.
