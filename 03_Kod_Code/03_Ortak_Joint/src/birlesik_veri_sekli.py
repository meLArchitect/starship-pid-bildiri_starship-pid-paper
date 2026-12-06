"""
Şekil 2'yi üretir: kalkış (a,b) ve iniş (c,d) veri panellerini tek görsele birleştirir.
Builds Figure 2: stacks the ascent (a,b) and landing (c,d) data panels into one image.

Önce problem_sekilleri.py çalıştırılmış olmalı (veri_kalkis.png ve veri_inis.png üretir).
Kullanım / Usage:  python birlesik_veri_sekli.py [tr|en]
"""
import os
import sys

from PIL import Image

DIL = sys.argv[1] if len(sys.argv) > 1 else "tr"
SRC = os.path.dirname(os.path.abspath(__file__))
PROJE = os.path.dirname(os.path.dirname(os.path.dirname(SRC)))
OUT = os.path.join(PROJE, "05_Sekiller_Figures", DIL)

ust = Image.open(os.path.join(OUT, "veri_kalkis.png"))
alt = Image.open(os.path.join(OUT, "veri_inis.png"))

# genişlikleri eşitle (yükseklik oranı korunarak)
if ust.width != alt.width:
    yeni = min(ust.width, alt.width)
    ust = ust.resize((yeni, round(ust.height * yeni / ust.width)), Image.LANCZOS)
    alt = alt.resize((yeni, round(alt.height * yeni / alt.width)), Image.LANCZOS)

bosluk = 14
tuval = Image.new("RGB", (ust.width, ust.height + bosluk + alt.height), "white")
tuval.paste(ust, (0, 0))
tuval.paste(alt, (0, ust.height + bosluk))
tuval.save(os.path.join(OUT, "veri.png"), dpi=(300, 300))
print(f"veri.png  ({tuval.width} x {tuval.height})  ->  {OUT}")
