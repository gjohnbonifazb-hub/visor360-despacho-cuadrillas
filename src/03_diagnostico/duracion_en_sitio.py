"""duracion_en_sitio.py - Comprueba si la duración en sitio es predecible con la información disponible al abrir el caso.
Parte del proyecto Visor 360 de despacho (TFM, UNIR 2026).
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / '02_capa_de_datos'))
import capa_datos as D  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "analysis" / "outputs" / "duracion_en_sitio"
if OUT.exists():
    sys.exit(f"ABORTADO: {OUT} ya existe.")
OUT.mkdir(parents=True)
H = pd.Timedelta(hours=1)
MIN = pd.read_csv(ROOT / "analysis" / "outputs" / "tiempos_de_viaje" / "minutos_entre_cantones.csv", sep=";", decimal=",",
                  index_col=0, encoding="utf-8-sig")


def fix(s):
    try:
        return s.encode("latin-1").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return s


filas = []
for anio in (2023, 2024, 2025, 2026):
    c = D.casos(anio)
    c = c[c.ap <= "2026-10-31 23:59:59"]
    ex = D.extracto(anio)
    ex = ex[ex.TIPO == "TECNICO"].sort_values("FE_APERTURA").drop_duplicates("NUMERO_CASO").set_index("NUMERO_CASO")
    c = c.assign(hip=c.caso.map(ex.TITULO_INI_HIP).fillna("-").map(fix).str.strip())
    x = c.dropna(subset=["cuadrilla", "f_fin"]).sort_values(["cuadrilla", "f_fin"]).copy()
    x["dia_f"] = x.f_fin.dt.normalize()
    x["gap_h"] = x.groupby(["cuadrilla", "dia_f"]).f_fin.diff() / H
    x["prev"] = x.groupby(["cuadrilla", "dia_f"]).canton.shift(1)
    x = x[x.gap_h.notna() & (x.gap_h > 0) & (x.gap_h < 6)].copy()
    x["viaje_h"] = [MIN.loc[p, k] / 60 if p in MIN.index and k in MIN.columns else np.nan for p, k in zip(x.prev, x.canton)]
    x["duracion_h"] = (x.gap_h - x.viaje_h).clip(lower=0.1)
    x["franja"] = pd.cut(x.ap.dt.hour, [-1, 7, 11, 15, 19, 24], labels=["00-08", "08-12", "12-16", "16-20", "20-24"]).astype(str)
    filas.append(x[["anio", "hip", "zona", "franja", "tipo_cuadrilla", "duracion_h"]].dropna(subset=["duracion_h"]))
d = pd.concat(filas)
tr, te = d[d.anio < 2026], d[d.anio == 2026].copy()
print(f"Casos con duración medida: entrenamiento {len(tr)}, prueba 2026 {len(te)}")

hip_tab = tr.groupby("hip").duracion_h.agg(["size", "median", "mean"]).sort_values("size", ascending=False)
hip_tab.round(3).to_csv(OUT / "duracion_por_hipotesis_2023_2025.csv", sep=";", decimal=",", encoding="utf-8-sig")
print("\nDuración en sitio por hipótesis inicial (2023-2025):")
print(hip_tab.round(2).to_string())

m0 = tr.duracion_h.median()
m1 = tr.groupby("hip").duracion_h.median()
cnt = tr.groupby(["hip", "zona"]).size()
m2 = tr.groupby(["hip", "zona"]).duracion_h.median()[cnt >= 30]
te["p0"] = m0
te["p1"] = te.hip.map(m1).fillna(m0)
te["p2"] = [m2.get((h, z), np.nan) for h, z in zip(te.hip, te.zona)]
te["p2"] = te.p2.fillna(te.p1)
res = []
for k, nombre in [("p0", "M0 mediana global"), ("p1", "M1 por hipótesis inicial"), ("p2", "M2 por hipótesis y zona")]:
    mae = (te.duracion_h - te[k]).abs().mean()
    q = te[k].rank(pct=True, method="first") > 0.75
    largos = (te.duracion_h > 2).mean() * 100
    largos_top = (te[q].duracion_h > 2).mean() * 100
    res.append({"modelo": nombre, "MAE_h": mae, "mejora_vs_M0_pct": None, "pct_largos_global": largos,
                "pct_largos_en_cuartil_superior_predicho": largos_top})
R = pd.DataFrame(res)
R["mejora_vs_M0_pct"] = (1 - R.MAE_h / R.MAE_h.iloc[0]) * 100
R.round(3).to_csv(OUT / "evaluacion_2026.csv", index=False, sep=";", decimal=",", encoding="utf-8-sig")
pd.DataFrame({"hip": m1.index, "mediana_h": m1.values}).to_csv(OUT / "estimador_por_hipotesis.csv", index=False, sep=";",
                                                               decimal=",", encoding="utf-8-sig")
print("\nEvaluación en 2026:")
print(R.round(3).to_string(index=False))
print("Duración mediana por tipo de cuadrilla (2026):", te.groupby("tipo_cuadrilla").duracion_h.median().round(2).to_dict())
