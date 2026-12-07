"""Compile chaque schéma TikZ de figures/tikz/ en PNG (figures/png/) pour le notebook.

Les schémas sont les mêmes fichiers que ceux inclus dans le rapport et la présentation.
Usage (depuis rapport/) : python figures/scripts/render_tikz.py [nom ...]
"""
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TIKZ = ROOT / "figures" / "tikz"
PNG = ROOT / "figures" / "png"
TEX = Path.home() / ".claude" / "skills" / "latex-studio" / "tex"
PNG.mkdir(parents=True, exist_ok=True)

noms = sys.argv[1:] or [p.stem for p in sorted(TIKZ.glob("*.tex"))]
tmp = Path(tempfile.gettempdir()) / "cmx-tikz-png"            # chemin sans « & »
tmp.mkdir(exist_ok=True)
env = dict(os.environ, TEXINPUTS=f"{TEX.as_posix()}//{os.pathsep}")
for nom in noms:
    shutil.copy(TIKZ / f"{nom}.tex", tmp / f"{nom}-corps.tex")
    (tmp / f"{nom}.tex").write_text(
        "\\documentclass[border=3mm]{standalone}\n\\usepackage{codematrix-setup}\n"
        "\\usepackage{codematrix-tikz}\n\\makeatletter\\cmx@loadfonts\\makeatother\n\\begin{document}\n"
        f"\\input{{{nom}-corps}}\n\\end{{document}}\n", encoding="utf-8")
    r = subprocess.run(["lualatex", "-interaction=nonstopmode", "-halt-on-error", f"{nom}.tex"],
                       cwd=tmp, env=env, capture_output=True, text=True, errors="replace")
    if r.returncode:
        print(nom, "ÉCHEC\n", "\n".join(l for l in r.stdout.splitlines() if l.startswith("!") or ".tex:" in l)[:2000])
        continue
    subprocess.run(["pdftoppm", "-png", "-r", "200", "-singlefile", f"{nom}.pdf", str(PNG / nom)], cwd=tmp, check=True)
    print(nom, "ok")
