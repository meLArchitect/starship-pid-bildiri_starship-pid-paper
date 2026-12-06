"""
Ablasyon çalışması (iniş): kazanç programlamanın (iki faz) katkısı.
Ablation study (landing): the contribution of gain scheduling (two phases).

Tek faz : bütün iniş boyunca aynı [Kp, Ki, Kd]        (3 parametre)
İki faz : faz-1 (13 motor) -> G1, faz-2 (3 motor) -> G2  (6 parametre, ana çalışma)

Yöntem  : GWO, aynı 8 eğitim senaryosu (seed=0), 10 bağımsız koşu (tohum 1..10),
          aynı bütçe (POP*ITER = 1800 değerlendirme).
Çalıştırma: python ablasyon.py  ->  04_Sonuclar_Results/02_Inis_Landing/ablasyon.csv
"""
import os

import numpy as np
import pandas as pd

import config as C
import model as M
import optimizasyon as O
from deneyler import test_metrikleri

# Ana çalışmadaki iki fazlı GWO çözümü (04_Sonuclar_Results/02_Inis_Landing/test_sonuclari.csv)
IKI_FAZ_GWO = np.array([2.484043349237316, 1.4204456379461732, 0.3449250641516229,
                        0.9066468639710478, 0.7030561353798328, 0.0])

N_KOSU = 10

if __name__ == "__main__":
    f = M.AmacFonksiyonu(C.N_SCEN, seed=0)                  # eğitimdeki ile AYNI senaryolar
    f3 = lambda X: f(np.hstack([np.atleast_2d(X)] * 2))     # aynı 3 kazanç iki fazda da kullanılır
    lb, ub = np.array(C.LOWER[:3]), np.array(C.UPPER[:3])

    kosular = [O.gwo(f3, lb, ub, pop=C.POP, iters=C.ITER, seed=s) for s in range(1, N_KOSU + 1)]
    Jler = np.array([r[1] for r in kosular])
    x3 = min(kosular, key=lambda r: r[1])[0]
    tek = np.hstack([x3, x3])
    print(f"Tek faz, {N_KOSU} koşu:  J ortalama = {Jler.mean():.4f}   "
          f"std = {Jler.std(ddof=1):.2e}   en iyi = {Jler.min():.4f}")
    print(f"Tek faz kazançları: Kp = {x3[0]:.3f}, Ki = {x3[1]:.3f}, Kd = {x3[2]:.3f}")

    satirlar = []
    for ad, g, n in (("Tek faz", tek, 3), ("İki faz", IKI_FAZ_GWO, 6)):
        r = test_metrikleri(g)
        satirlar.append(dict(yapi=ad, parametre=n,
                             Kp1=g[0], Ki1=g[1], Kd1=g[2], Kp2=g[3], Ki2=g[4], Kd2=g[5],
                             J_egitim=float(f(g[None])[0]), **r))
    df = pd.DataFrame(satirlar)
    os.makedirs(C.SONUC_KLASORU, exist_ok=True)
    df.to_csv(os.path.join(C.SONUC_KLASORU, "ablasyon.csv"), index=False)

    t, i = df.iloc[0], df.iloc[1]
    print(df[["yapi", "parametre", "Kp1", "Kp2", "J_egitim", "J_test",
              "IAE_ort", "v_temas_ort", "TV_ort"]].round(4).to_string(index=False))
    print(f"\nİki fazın kazanımı:  eğitimde %{100*(t.J_egitim-i.J_egitim)/t.J_egitim:.1f}   "
          f"testte %{100*(t.J_test-i.J_test)/t.J_test:.1f}")
