# -*- coding: utf-8 -*-
"""
ortak_deney.py  —  Altı yöntem + rastgele arama, iki problemde (kalkış / iniş).
ortak_deney.py  —  Six methods + random search, on both problems (ascent / landing).

Kullanım / Usage:
    python ortak_deney.py kalkis        (veya / or)     python ortak_deney.py inis

Yazarların kendi model/config/optimizasyon dosyaları DEĞİŞTİRİLMEDEN kullanılır:
aynı eğitim senaryoları, aynı tohumlar (1..10), aynı bütçe (pop*iters), aynı test senaryoları.

Bu betik yalnızca HAM koşu çıktılarını üretir:
    tum_kosular.csv      her yöntem-tohum çiftinin J değeri ve bulunan kazançlar
    yakinsama.json       yakınsama eğrileri
    test_sonuclari.csv   her yöntemin en iyi koşusunun kazançları (metrikler 2. adımda)
Bütün istatistikler ve tablolar ikinci adımda, analiz_tablolar.py tarafından üretilir.
Böylece makale ile sonuç dosyaları arasında tek bir doğruluk kaynağı kalır.
"""
import os
import sys
import time

import numpy as np
import pandas as pd

PROB = sys.argv[1] if len(sys.argv) > 1 else "kalkis"
if PROB not in ("kalkis", "inis"):
    raise SystemExit("Kullanım: python ortak_deney.py [kalkis|inis]")

SRC_ORTAK = os.path.dirname(os.path.abspath(__file__))              # .../03_Ortak_Joint/src
KOD = os.path.dirname(os.path.dirname(SRC_ORTAK))                   # .../03_Kod_Code
KOK = os.path.dirname(KOD)                                          # proje kökü / project root
ALT = {"kalkis": "01_Kalkis_Ascent", "inis": "02_Inis_Landing"}[PROB]

sys.path.insert(0, os.path.join(KOD, ALT, "src"))
sys.path.insert(0, SRC_ORTAK)
import config as C            # noqa: E402
import deneyler as Dn         # noqa: E402
import algoritmalar as A      # noqa: E402

OUT = os.path.join(KOK, "04_Sonuclar_Results", ALT)
os.makedirs(OUT, exist_ok=True)

izgara = np.arange(C.POP, C.POP * C.ITER + 1, C.POP)
satir, egriler = [], {}
for ad, alg in A.ALGORITMALAR.items():
    egriler[ad] = []
    for s in range(1, C.N_RUNS + 1):
        f = Dn.KayitliAmac()
        t0 = time.time()
        x, J, _ = alg(f, C.LOWER, C.UPPER, C.POP, C.ITER, seed=s)
        assert f.n_eval == C.POP * C.ITER, (ad, f.n_eval)       # eşit bütçe güvencesi
        ev, best = np.array(f.gecmis).T
        egriler[ad].append(np.interp(izgara, ev, best).tolist())
        satir.append(dict(yontem=ad, kosu=s, J_egitim=float(J), sure_s=time.time() - t0,
                          **dict(zip(C.PARAM_ADLARI, map(float, x)))))
        print(f"{PROB}  {ad:<16s} koşu {s:2d}   J = {float(J):.6f}", flush=True)

df = pd.DataFrame(satir)
df.to_csv(os.path.join(OUT, "tum_kosular.csv"), index=False)

import json                                                          # noqa: E402
json.dump(dict(izgara=izgara.tolist(), egriler=egriler),
          open(os.path.join(OUT, "yakinsama.json"), "w"), ensure_ascii=False)

# her yöntemin en iyi koşusu + elle ayarlanmış PID -> kazanç listesi
test = [dict(yontem="Manuel PID", **dict(zip(C.PARAM_ADLARI, map(float, Dn.MANUEL))))]
for ad in A.ALGORITMALAR:
    x = df[df.yontem == ad].sort_values("J_egitim").iloc[0][C.PARAM_ADLARI].values.astype(float)
    test.append(dict(yontem=ad, **dict(zip(C.PARAM_ADLARI, x))))
pd.DataFrame(test).to_csv(os.path.join(OUT, "test_sonuclari.csv"), index=False)

print(f"\nHam çıktılar yazıldı -> {OUT}")
print("Şimdi tabloları üretin:  python analiz_tablolar.py")
