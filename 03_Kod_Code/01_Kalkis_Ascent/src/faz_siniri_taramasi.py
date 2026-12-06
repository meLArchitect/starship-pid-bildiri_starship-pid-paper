"""
Faz sınırı duyarlılık taraması (kalkış).
Phase-boundary sensitivity scan (ascent).

İnişteki faz sınırı (6 s) veriden okunan motor geçişine karşılık gelir; kalkıştaki 75 s ise
bir tasarım tercihidir. Bu betik, sınırın sonuca ne kadar etki ettiğini ölçer: beş farklı
sınır değeri için iki fazlı denetleyici ACO_R ile yeniden optimize edilir ve tek fazlı
(3 parametre) denetleyici ile karşılaştırılır.

Çalıştırma: python faz_siniri_taramasi.py
Çıktı     : 04_Sonuclar_Results/01_Kalkis_Ascent/faz_siniri_taramasi.csv
"""
import importlib
import os
import sys

import numpy as np
import pandas as pd

import config as C
import optimizasyon as O

SINIRLAR = (50, 75, 100, 110, 125)      # s
N_KOSU = 10                              # tohum 1..10


def kosturr(ts=None, tek_faz=False):
    """Verilen faz sınırı için modeli yeniden kurar ve N_KOSU bağımsız ACO_R koşusu yapar."""
    if ts is not None:
        C.T_SWITCH = ts
    sys.modules.pop("model", None)
    import model as M
    importlib.reload(M)
    f = M.AmacFonksiyonu(C.N_SCEN, seed=0)          # eğitimdeki ile AYNI senaryolar
    if tek_faz:
        hedef = lambda X: f(np.hstack([np.atleast_2d(X)] * 2))
        lb, ub = np.array(C.LOWER[:3]), np.array(C.UPPER[:3])
    else:
        hedef, lb, ub = f, C.LOWER, C.UPPER
    r = [O.aco(hedef, lb, ub, pop=C.POP, iters=C.ITER, seed=s) for s in range(1, N_KOSU + 1)]
    J = np.array([x[1] for x in r])
    return J, min(r, key=lambda x: x[1])[0]


if __name__ == "__main__":
    satir = []
    J1, x1 = kosturr(ts=75, tek_faz=True)
    satir.append(dict(yapi="Tek faz (3 par.)", faz_siniri_s="-", J_ort=J1.mean(),
                      J_std=J1.std(ddof=1), J_min=J1.min(), Kp1=x1[0], Kp2=x1[0]))
    print(f"Tek faz          J_ort = {J1.mean():.6f}", flush=True)

    for ts in SINIRLAR:
        J, x = kosturr(ts=ts)
        satir.append(dict(yapi="İki faz (6 par.)", faz_siniri_s=ts, J_ort=J.mean(),
                          J_std=J.std(ddof=1), J_min=J.min(), Kp1=x[0], Kp2=x[3]))
        print(f"Faz sınırı {ts:3d} s  J_ort = {J.mean():.6f}  "
              f"tek faza göre kazanç = %{100*(J1.mean()-J.mean())/J1.mean():.2f}", flush=True)

    df = pd.DataFrame(satir)
    df["tek_faza_gore_kazanc_%"] = 100 * (J1.mean() - df.J_ort) / J1.mean()
    os.makedirs(C.SONUC_KLASORU, exist_ok=True)
    df.to_csv(os.path.join(C.SONUC_KLASORU, "faz_siniri_taramasi.csv"), index=False)
    print("\n" + df.round(6).to_string(index=False))
    print("\nEn iyi sınır:", df[df.yapi.str.startswith("İki")].sort_values("J_ort").iloc[0].faz_siniri_s, "s")
    print("Bütün sınırlarda kazanç < %1:",
          bool((df[df.yapi.str.startswith("İki")]["tek_faza_gore_kazanc_%"] < 1.0).all()))
