# -*- coding: utf-8 -*-
"""Render each equation with xelatex at 9 pt, display style, exact natural size."""
import json, os, re, subprocess, shutil
from PIL import Image

PT, DPI = 9.0, 600
WORK = "texwork"
shutil.rmtree(WORK, ignore_errors=True); os.makedirs(WORK)
os.makedirs("png", exist_ok=True)

DOC = r"""\documentclass[border=0.4pt,varwidth=460pt]{standalone}
\usepackage{unicode-math}
\setmainfont{Latin Modern Roman}
\setmathfont{Latin Modern Math}
\begin{document}
{\fontsize{%0.1f}{%0.1f}\selectfont $\displaystyle %s$}
\end{document}
""" % (PT, PT * 1.2, "%s")

def to_latex(t):
    """mathtext dialect -> LaTeX: upright words via \text, bare digits."""
    t = re.sub(r"\\mathrm\s*\{(\d+)\}", r"\1", t)          # digits upright already
    t = re.sub(r"\\mathrm\s*\{([^{}]*)\}", r"\\text{\1}", t)
    t = t.replace("{,}", "{,}")
    return t

meta = []
for i, raw in enumerate(json.load(open("tex.json"))):
    t = to_latex(raw)
    base = os.path.join(WORK, "eq%02d" % i)
    with open(base + ".tex", "w", encoding="utf-8") as f:
        f.write(DOC % t)
    r = subprocess.run(["xelatex", "-interaction=nonstopmode", "-halt-on-error",
                        "eq%02d.tex" % i], cwd=WORK, capture_output=True, text=True)
    if not os.path.exists(base + ".pdf"):
        print("FAIL", i, t); print(r.stdout[-1200:]); raise SystemExit(1)
    out = "png/eq%02d.png" % i
    subprocess.run(["pdftocairo", "-png", "-transp", "-r", str(DPI),
                    "-singlefile", base + ".pdf", out[:-4]], check=True)
    w_px, h_px = Image.open(out).size
    meta.append({"i": i, "file": out, "w_pt": w_px / DPI * 72.0, "h_pt": h_px / DPI * 72.0})
    print("%2d  %6.1f x %5.1f pt   %s" % (i, meta[-1]["w_pt"], meta[-1]["h_pt"], t[:48]))
json.dump(meta, open("meta.json", "w"))
