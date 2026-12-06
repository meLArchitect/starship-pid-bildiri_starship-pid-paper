# -*- coding: utf-8 -*-
"""OMML (Office Math) -> LaTeX, for the element subset used in this paper."""
import re
from lxml import etree

M = "http://schemas.openxmlformats.org/officeDocument/2006/math"
W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
def q(ns, t): return "{%s}%s" % (ns, t)

GREEK = {
 "α":r"\alpha","β":r"\beta","γ":r"\gamma","δ":r"\delta","ε":r"\varepsilon","ζ":r"\zeta",
 "η":r"\eta","θ":r"\theta","ι":r"\iota","κ":r"\kappa","λ":r"\lambda","μ":r"\mu","ν":r"\nu",
 "ξ":r"\xi","π":r"\pi","ρ":r"\rho","σ":r"\sigma","τ":r"\tau","υ":r"\upsilon","φ":r"\varphi",
 "χ":r"\chi","ψ":r"\psi","ω":r"\omega","Γ":r"\Gamma","Δ":r"\Delta","Θ":r"\Theta",
 "Λ":r"\Lambda","Ξ":r"\Xi","Π":r"\Pi","Σ":r"\Sigma","Φ":r"\Phi","Ψ":r"\Psi","Ω":r"\Omega",
}
SYM = {
 "∫":r"\int","∑":r"\sum","≤":r"\leq","≥":r"\geq","≠":r"\neq","±":r"\pm","×":r"\times",
 "→":r"\rightarrow","←":r"\leftarrow","∞":r"\infty","·":r"\cdot","−":"-","–":"-","—":"-",
 "⋅":r"\cdot","≈":r"\approx","∂":r"\partial","√":r"\sqrt",
}
UPRIGHT_WORDS = {"sin","cos","tan","max","min","exp","log","ln","sat","e"}

def esc(ch):
    if ch in GREEK: return GREEK[ch]
    if ch in SYM:   return SYM[ch]
    if ch in "{}$%&#_": return "\\" + ch
    if ch == "^": return r"\hat{\ }"
    if ch == "~": return r"\sim"
    if ch in ("\u2009", "\u200a"): return r"\,"
    if ch in ("\u2005", "\u2004", "\u2002"): return r"\;"
    if ch in ("\u2003", "\u00a0"): return r"\ "
    if ch == " ": return r"\ "
    if ch == ",": return "{,}"
    return ch


FUNCS = {"sin":r"\sin","cos":r"\cos","tan":r"\tan","max":r"\max","min":r"\min",
         "exp":r"\exp","log":r"\log","ln":r"\ln"}

IN_SUB = [0]

def render_word(w, upright):
    """One latin token -> LaTeX."""
    if w in FUNCS and not IN_SUB[0]: return FUNCS[w]
    # differentials: dv, dt, dh, dm, dT -> italic d x
    if len(w) == 2 and w[0] == "d" and w[1].isalpha(): return w
    # mixed case (wV) -> separate italic letters
    if len(w) > 1 and any(c.isupper() for c in w[1:]) and not w.isupper():
        return "".join(w)
    if upright or len(w) > 1: return r"\mathrm{%s}" % w
    return w

def _sp(x):
    """A control word needs a terminator before the next letter."""
    return x + " " if x.startswith("\\") and x[-1].isalpha() else x

def conv_text(s, upright):
    """Turn a run's text into LaTeX. Multi-letter latin tokens stay upright."""
    out, i = [], 0
    while i < len(s):
        m = re.match(r"[A-Za-zçğıöşüÇĞİÖŞÜ]+", s[i:])
        if m:
            w = m.group(0)
            out.append(_sp(render_word(w, upright)))
            i += len(w); continue
        m = re.match(r"[0-9]+", s[i:])
        if m:
            out.append(r"\mathrm{%s}" % m.group(0)); i += len(m.group(0)); continue
        out.append(_sp(esc(s[i]))); i += 1
    return "".join(out)

def is_upright(node):
    rpr = node.find(q(M, "rPr"))
    if rpr is None: return False
    sty = rpr.find(q(M, "sty"))
    if sty is not None and sty.get(q(M, "val")) == "p": return True
    return rpr.find(q(M, "nor")) is not None

def conv(node):
    tag = etree.QName(node).localname
    if tag == "r":
        up = is_upright(node)
        return "".join(conv_text(t.text or "", up) for t in node.findall(q(M, "t")))
    if tag == "f":
        n = conv_children(node.find(q(M, "num")))
        d = conv_children(node.find(q(M, "den")))
        return r"\frac{%s}{%s}" % (n or " ", d or " ")
    if tag == "sSub":
        b = conv_children(node.find(q(M, "e")))
        IN_SUB[0] += 1; s = conv_children(node.find(q(M, "sub"))); IN_SUB[0] -= 1
        return "{%s}_{%s}" % (b or " ", s or " ")
    if tag == "sSup":
        b = conv_children(node.find(q(M, "e")))
        IN_SUB[0] += 1; s = conv_children(node.find(q(M, "sup"))); IN_SUB[0] -= 1
        return "{%s}^{%s}" % (b or " ", s or " ")
    if tag == "d":
        pr = node.find(q(M, "dPr")); beg, end = "(", ")"
        if pr is not None:
            bc = pr.find(q(M, "begChr")); ec = pr.find(q(M, "endChr"))
            if bc is not None: beg = bc.get(q(M, "val")) or ""
            if ec is not None: end = ec.get(q(M, "val")) or ""
        mp = {"(": "(", ")": ")", "[": "[", "]": "]", "|": "|", "{": r"\{", "}": r"\}",
              "⟨": r"\langle", "⟩": r"\rangle", "": "."}
        inner = " , ".join(conv_children(e) for e in node.findall(q(M, "e")))
        return r"\left%s %s \right%s" % (mp.get(beg, "."), inner, mp.get(end, "."))
    if tag == "acc":
        pr = node.find(q(M, "accPr")); ch = "̂"
        if pr is not None:
            c = pr.find(q(M, "chr"))
            if c is not None: ch = c.get(q(M, "val")) or ch
        base = conv_children(node.find(q(M, "e")))
        cmd = {"̂": r"\hat", "̄": r"\bar", "̃": r"\tilde",
               "̇": r"\dot", "⃗": r"\vec"}.get(ch, r"\hat")
        return r"%s{%s}" % (cmd, base or " ")
    if tag in ("e", "num", "den", "sub", "sup", "oMath"):
        return conv_children(node)
    if tag in ("rPr", "fPr", "sSubPr", "sSupPr", "dPr", "accPr", "ctrlPr", "sty", "nor",
               "chr", "begChr", "endChr", "t"):
        return ""
    return conv_children(node)

def conv_children(node):
    if node is None: return ""
    return "".join(conv(c) for c in node)

def omml_to_tex(xml_bytes):
    root = etree.fromstring(xml_bytes)
    t = conv(root)
    # a control word must be separated from a following letter
    t = re.sub(r"(\\[A-Za-z]+)", r"\1 ", t)
    return t
