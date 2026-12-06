# -*- coding: utf-8 -*-
"""
analiz_tablolar.py  —  Makaledeki bütün tabloları ve istatistikleri tek kaynaktan üretir.
analiz_tablolar.py  —  Builds every table and statistic reported in the paper, from one source.

Girdi / Input   : 04_Sonuclar_Results/<problem>/tum_kosular.csv , yakinsama.json
Çıktı / Output  : 04_Sonuclar_Results/<problem>/ozet_egitim.csv
                  04_Sonuclar_Results/<problem>/test_sonuclari.csv   (TV kolonu dâhil)
                  04_Sonuclar_Results/03_Tablolar_Tables/Tablo2_Egitim_Training.csv
                  04_Sonuclar_Results/03_Tablolar_Tables/Tablo3_Test.csv
                  04_Sonuclar_Results/03_Tablolar_Tables/Tablo4_Maliyet_Terimleri_Cost_Terms.csv
                  04_Sonuclar_Results/03_Tablolar_Tables/istatistik_ozeti_statistics.txt

Neden ayrı bir dosya? / Why a separate file?
  Optimizasyon koşuları (ortak_deney.py) pahalıdır ve J değerleri sabit tohumlarla
  üretildiği için değişmez. İstatistikler ve tablolar ise türetilmiş büyüklüklerdir.
  Bunları tek bir yerde toplamak, makale ile sonuç dosyalarının çelişmesini engeller.

Kullanım / Usage:
    python analiz_tablolar.py
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, mannwhitneyu

# ----------------------------------------------------------------- yollar / paths
SRC = os.path.dirname(os.path.abspath(__file__))                 # .../03_Ortak_Joint/src
KOD = os.path.dirname(os.path.dirname(SRC))                      # .../03_Kod_Code
KOK = os.path.dirname(KOD)                                       # proje kökü / project root
SONUC = os.path.join(KOK, "04_Sonuclar_Results")
TABLO = os.path.join(SONUC, "03_Tablolar_Tables")
os.makedirs(TABLO, exist_ok=True)

PROBLEM = {                       # etiket: (sonuç klasörü, kod klasörü, görünen ad)
    "kalkis": ("01_Kalkis_Ascent", "01_Kalkis_Ascent", "Kalkış / Ascent"),
    "inis":   ("02_Inis_Landing",  "02_Inis_Landing",  "İniş / Landing"),
}
PARAM = ["Kp1", "Ki1", "Kd1", "Kp2", "Ki2", "Kd2"]
TABAN = "Rastgele Arama"          # taban çizgi / baseline
N_TEST, TEST_SEED = 200, 12345
BUTCE = 1800                      # pop * iters


# ----------------------------------------------------------------- yardımcılar / helpers
def holm(pler):
    """Holm-Bonferroni düzeltmesi. Girdi: {ad: p}. Çıktı: {ad: düzeltilmiş p}."""
    sirali = sorted(pler.items(), key=lambda kv: kv[1])
    m, onceki, cikti = len(sirali), 0.0, {}
    for i, (ad, p) in enumerate(sirali):
        duz = min(1.0, max(onceki, (m - i) * p))
        cikti[ad] = duz
        onceki = duz
    return cikti


def model_yukle(etiket):
    """İlgili problemin model.py'ını yalıtılmış biçimde içe aktarır."""
    kod = os.path.join(KOD, PROBLEM[etiket][1], "src")
    for ad in ("config", "model", "referans"):
        sys.modules.pop(ad, None)
    sys.path = [kod] + [p for p in sys.path if not p.endswith("src")]
    import model as M
    return M


def ert(ort_deger, basari, n_kosu=10, butce=BUTCE):
    """Beklenen koşu süresi (expected running time), COCO tanımı [40]:
    ERT = (başarılı koşuların toplam değerlendirmesi + başarısızların tam bütçesi) / başarı sayısı"""
    if basari == 0 or not np.isfinite(ort_deger):
        return np.nan
    return (basari * ort_deger + (n_kosu - basari) * butce) / basari


# ----------------------------------------------------------------- 1) eğitim istatistikleri
def egitim_ozeti(etiket):
    klas = os.path.join(SONUC, PROBLEM[etiket][0])
    df = pd.read_csv(os.path.join(klas, "tum_kosular.csv"))
    yak = json.load(open(os.path.join(klas, "yakinsama.json"), encoding="utf-8"))
    izgara, egriler = np.array(yak["izgara"]), yak["egriler"]
    n_kosu = df.kosu.nunique()

    oz = df.groupby("yontem", sort=False).J_egitim.agg(["min", "mean", "std", "max"])
    for esik in (300, 900):
        k = list(izgara).index(esik)
        oz[f"J_ort_{esik}"] = [np.mean([e[k] for e in egriler[a]]) for a in oz.index]

    # %1 toleransına ulaşma + ERT
    Jstar = df.J_egitim.min()
    ort1, bas1, ertl = [], [], []
    for a in oz.index:
        n = [izgara[np.argmax(np.array(e) <= Jstar * 1.01)] for e in egriler[a] if min(e) <= Jstar * 1.01]
        s = len(n)
        ort1.append(np.mean(n) if n else np.nan)
        bas1.append(f"{s}/{n_kosu}")
        ertl.append(ert(np.mean(n) if n else np.nan, s, n_kosu))
    oz["eval_%1_ort"], oz["basari_%1"], oz["ERT"] = ort1, bas1, ertl
    oz["sure_ort_s"] = df.groupby("yontem", sort=False).sure_s.mean()

    # Friedman (taban çizgi hariç) + Kendall W
    pv = df[df.yontem != TABAN].pivot(index="kosu", columns="yontem", values="J_egitim")
    fr = friedmanchisquare(*[pv[c] for c in pv.columns])
    k_yontem = pv.shape[1]
    W = fr.statistic / (n_kosu * (k_yontem - 1))
    oz["ort_sira"] = pv.rank(axis=1).mean().reindex(oz.index)

    # Mann-Whitney: ortalaması en iyi yönteme karşı, TAM (exact) dağılım + Holm
    eniyi = oz.drop(TABAN)["mean"].idxmin()
    ref = df[df.yontem == eniyi].J_egitim.values
    ham = {}
    for a in oz.index:
        if a == eniyi:
            continue
        x = df[df.yontem == a].J_egitim.values
        ham[a] = mannwhitneyu(ref, x, alternative="two-sided", method="exact").pvalue
    aile = {a: p for a, p in ham.items() if a != TABAN}      # düzeltme ailesi: 5 ikili karşılaştırma
    duz = holm(aile)
    oz["p_exact"] = [np.nan if a == eniyi else ham[a] for a in oz.index]
    oz["p_Holm"] = [np.nan if a == eniyi else duz.get(a, np.nan) for a in oz.index]

    oz.to_csv(os.path.join(klas, "ozet_egitim.csv"))
    return oz, dict(eniyi=eniyi, chi2=float(fr.statistic), p=float(fr.pvalue), W=float(W),
                    n_kosu=n_kosu, k=k_yontem, Jstar=float(Jstar))


# ----------------------------------------------------------------- 2) test + terim ayrıştırma
def test_ve_terimler(etiket):
    klas = os.path.join(SONUC, PROBLEM[etiket][0])
    M = model_yukle(etiket)
    sc = M.senaryolar(N_TEST, TEST_SEED)
    eski = pd.read_csv(os.path.join(klas, "test_sonuclari.csv"))

    satir, terim = [], []
    for _, r in eski.iterrows():
        x = r[PARAM].values.astype(float)
        o = M.simule(x[None], sc)
        d = dict(yontem=r["yontem"], **{p: float(r[p]) for p in PARAM})
        if etiket == "kalkis":
            t = dict(
                IAE=float((o["iae"] / 300.0).mean()),
                son_durum=float((((o["v_son"] - o["v_son_ref"]) / 10.0) ** 2).mean()),
                maxQ=float((20.0 * np.maximum(0.0, o["qmax"] / o["q_lim"] - 1.0)).mean()),
                yakit=float((0.5 * o["yakit"] / 2700e3).mean()),
                TV=float((0.003 * o["tv"]).mean()),
            )
            d.update(J_test=sum(t.values()), IAE_ort=float(o["iae"].mean()),
                     v_son_hata_ort=float(np.abs(o["v_son"] - o["v_son_ref"]).mean()),
                     maxQ_ort_kPa=float(o["qmax"].mean() / 1e3),
                     maxQ_ihlal=int((o["qmax"] > o["q_lim"]).sum()),
                     yakit_ort_ton=float(o["yakit"].mean() / 1e3),
                     TV_ort=float(o["tv"].mean()))
        else:
            vtd = np.nan_to_num(o["v_td"], nan=0.0)
            t = dict(
                IAE=float((o["iae"] / 50.0).mean()),
                son_durum=float((((vtd - 1.0) / 2.0) ** 2).mean()),
                maxQ=np.nan,                      # iniş probleminde max-Q kısıtı yoktur
                yakit=float((0.5 * o["yakit"] / 70e3).mean()),
                TV=float((0.02 * o["tv"]).mean()),
            )
            ceza = float((np.where(o["inmedi"], 100.0 + o["h_son"] / 10.0, 0.0)
                          + np.where(o["yakit_bitti"], 50.0, 0.0)).mean())
            d.update(J_test=np.nansum(list(t.values())) + ceza, IAE_ort=float(o["iae"].mean()),
                     v_temas_ort=float(np.nanmean(o["v_td"])),
                     v_temas_maks=float(np.nanmax(o["v_td"])),
                     yakit_ort_ton=float(o["yakit"].mean() / 1e3),
                     TV_ort=float(o["tv"].mean()),
                     inemedi=int(o["inmedi"].sum()))
            t["ceza"] = ceza
        satir.append(d)
        terim.append(dict(yontem=r["yontem"], **t, toplam=d["J_test"],  # noqa
                          yakit_haric=d["J_test"] - t["yakit"]))

    dt = pd.DataFrame(satir)
    dt.to_csv(os.path.join(klas, "test_sonuclari.csv"), index=False)
    return dt, pd.DataFrame(terim)


# ----------------------------------------------------------------- 3) tabloları yaz
def main():
    rapor = []
    ozetler, testler, terimler = {}, {}, {}
    for etiket in PROBLEM:
        oz, st = egitim_ozeti(etiket)
        dt, tr = test_ve_terimler(etiket)
        ozetler[etiket], testler[etiket], terimler[etiket] = oz, dt, tr
        rapor.append(
            f"[{PROBLEM[etiket][2]}]\n"
            f"  Friedman: chi2 = {st['chi2']:.1f}, p = {st['p']:.3g}, "
            f"Kendall W = {st['W']:.3f}  (N = {st['n_kosu']}, k = {st['k']})\n"
            f"  En iyi ortalama: {st['eniyi']}   J* = {st['Jstar']:.6f}\n"
            f"  Mann-Whitney (exact, iki yönlü) + Holm düzeltmesi:\n"
            + "".join(f"    {a:<16s} p_exact = {oz.loc[a, 'p_exact']:.3g}"
                      f"   p_Holm = {oz.loc[a, 'p_Holm']:.3g}\n"
                      for a in oz.index if not np.isnan(oz.loc[a, "p_exact"]))
            + "  ERT (beklenen koşu süresi, değerlendirme):\n"
            + "".join(f"    {a:<16s} {oz.loc[a, 'ERT']:.0f}\n"
                      for a in oz.index if np.isfinite(oz.loc[a, "ERT"]))
        )

    # --- Tablo 2 ---
    t2 = []
    for a in ozetler["kalkis"].index:
        s = {"Yöntem / Method": a}
        for et, on in (("kalkis", "Kalkış"), ("inis", "İniş")):
            o = ozetler[et].loc[a]
            s[f"{on} Ort. J"] = round(o["mean"], 6)
            s[f"{on} Std"] = f"{o['std']:.1e}"
            s[f"{on} %1 değ."] = ("–" if np.isnan(o["eval_%1_ort"]) else f"{o['eval_%1_ort']:.0f}") + f" ({o['basari_%1']})"
            s[f"{on} ERT"] = "–" if not np.isfinite(o["ERT"]) else f"{o['ERT']:.0f}"
            s[f"{on} Sıra"] = "–" if np.isnan(o["ort_sira"]) else round(o["ort_sira"], 1)
            pv_ = o["p_Holm"] if not np.isnan(o["p_Holm"]) else o["p_exact"]
            s[f"{on} p (Holm)"] = "–" if np.isnan(pv_) else ("<0,001" if pv_ < 1e-3 else f"{pv_:.3f}")
        t2.append(s)
    pd.DataFrame(t2).to_csv(os.path.join(TABLO, "Tablo2_Egitim_Training.csv"), index=False)

    # --- Tablo 3 ---
    k, i = testler["kalkis"], testler["inis"]
    t3 = pd.DataFrame({
        "Denetleyici / Controller": k.yontem,
        "Kalkış J": k.J_test.round(4), "Kalkış IAE [m]": k.IAE_ort.round(1),
        "Kalkış TV(u)": k.TV_ort.round(1), "Kalkış max-Q ihlali": k.maxQ_ihlal.astype(str) + "/200",
        "İniş J": i.J_test.round(4), "İniş IAE [m]": i.IAE_ort.round(1),
        "İniş Ort. v_t [m/s]": i.v_temas_ort.round(2), "İniş Maks. v_t [m/s]": i.v_temas_maks.round(2),
        "İniş Yakıt [t]": i.yakit_ort_ton.round(1), "İniş TV(u)": i.TV_ort.round(1),
    })
    t3.to_csv(os.path.join(TABLO, "Tablo3_Test.csv"), index=False)

    # --- Tablo 4 (elle ayarlı PID ve her problemin temsilci yöntemi) ---
    TEMSILCI = {"kalkis": "GA-ACO_R", "inis": "PSO-GWO"}
    ad = {"IAE": "Takip hatası (IAE) / Tracking error",
          "son_durum": "Son durum terimi / Terminal term",
          "maxQ": "max-Q cezası / penalty",
          "yakit": "Yakıt / Propellant",
          "TV": "Gaz kolu salınımı TV(u) / Throttle activity",
          "toplam": "Toplam J / Total J",
          "yakit_haric": "Yakıt terimi hariç / Excluding propellant"}
    sut = {}
    for et, on in (("kalkis", "Kalkış"), ("inis", "İniş")):
        tr = terimler[et].set_index("yontem")
        sut[f"{on}: elle ayarlı"] = tr.loc["Manuel PID"]
        sut[f"{on}: optimize ({TEMSILCI[et]})"] = tr.loc[TEMSILCI[et]]
    t4 = pd.DataFrame({k2: [("–" if (a not in v or pd.isna(v[a])) else round(v[a], 4)) for a in ad]
                       for k2, v in sut.items()},
                      index=[ad[a] for a in ad])
    t4.index.name = "Terim / Term"
    t4.to_csv(os.path.join(TABLO, "Tablo4_Maliyet_Terimleri_Cost_Terms.csv"))

    metin = ("MAKALEDEKI ISTATISTIKLER / STATISTICS REPORTED IN THE PAPER\n"
             "analiz_tablolar.py tarafindan uretildi / generated by analiz_tablolar.py\n"
             + "=" * 72 + "\n\n" + "\n".join(rapor))
    open(os.path.join(TABLO, "istatistik_ozeti_statistics.txt"), "w", encoding="utf-8").write(metin)
    print(metin)
    print("Tablolar yazildi ->", TABLO)


if __name__ == "__main__":
    main()
