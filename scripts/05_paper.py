"""Step 5. Compile the paper (paper/main.pdf) with latexmk.

Needs a TeX distribution (e.g. MacTeX or TeX Live) with latexmk and bibtex.
Run step 4 first: the paper reads its tables, figures and numbers from paper/tables and
paper/figures.
"""

import subprocess
from pathlib import Path

PAPER = Path(__file__).resolve().parents[1] / "paper"

if __name__ == "__main__":
    subprocess.run(
        ["latexmk", "-pdf", "-interaction=nonstopmode", "-halt-on-error", "main.tex"],
        cwd=PAPER,
        check=True,
    )
    print(f"Wrote {PAPER / 'main.pdf'}")
