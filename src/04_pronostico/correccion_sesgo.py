"""correccion_sesgo.py - Evalúa una corrección multiplicativa del sesgo del pronóstico y su efecto en la alerta de demanda alta.
Parte del proyecto Visor 360 de despacho (TFM, UNIR 2026).
"""
import sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUTS = ROOT / "analysis" / "outputs"
OUT = OUTS / "correccion_sesgo"
if OUT.exists():
    sys.exit(f"ABORTADO: {OUT} ya existe.")
OUT.mkdir(parents=True)
P = pd.read_csv(OUTS / "pronostico_demanda" / "predicciones_diarias.csv", sep=";", decimal=",", encoding="utf-8-sig", parse_dates=["dia"])
P = P[P.modelo == "TFM TimesFM 2.5"].sort_values("dia")
filas = []
for z, g in P.groupby("serie"):
    g = g.set_index("dia").copy()
    f = (g.real.shift(1).rolling(28, min_periods=14).sum() / g.pred.shift(1).rolling(28, min_periods=14).sum()).clip(0.7, 1.5).fillna(1)
    g["pred_c"], g["q90_c"], g["factor"] = g.pred * f, g.q90_cal * f, f
    g["serie"] = z
    filas.append(g.reset_index())
A = pd.concat(filas)
T = A[(A.dia >= "2026-08-01") & (A.dia <= "2026-10-31")]
res = []
for z, g in T.groupby("serie"):
    res.append({"serie": z, "real_dia": g.real.mean(), "MAE_original": (g.real - g.pred).abs().mean(),
                "MAE_corregido": (g.real - g.pred_c).abs().mean(), "sesgo_original": (g.pred - g.real).mean(),
                "sesgo_corregido": (g.pred_c - g.real).mean(), "cobertura_q90_original": (g.real <= g.q90_cal).mean() * 100,
                "cobertura_q90_corregido": (g.real <= g.q90_c).mean() * 100, "factor_medio": g.factor.mean()})
R = pd.DataFrame(res)
R["mejora_MAE_pct"] = (1 - R.MAE_corregido / R.MAE_original) * 100
ZQ = ["Quevedo", "Buena Fe", "El Empalme", "Resto subregión Quevedo"]
ZB = ["Babahoyo", "Resto subregión Babahoyo"]
al = []
for sub, zs in (("Subregión Quevedo", ZQ), ("Subregión Babahoyo", ZB)):
    s = A[A.serie.isin(zs)].groupby("dia")[["real", "q90_cal", "q90_c"]].sum().sort_index()
    alta = lambda x: x > x.shift(1).rolling(28, min_periods=14).quantile(0.75)  # noqa: E731
    r, o, cc = alta(s.real), alta(s.q90_cal), alta(s.q90_c)
    m = (s.index >= "2026-08-01") & (s.index <= "2026-10-31")
    for nom, a in (("original", o), ("corregido", cc)):
        a, b = a[m], r[m]
        al.append({"subregion": sub, "pronostico": nom, "aciertos": int((a & b).sum()), "falsas_alarmas": int((a & ~b).sum()),
                   "no_detectados": int((~a & b).sum()), "precision_pct": (a & b).sum() / max(1, a.sum()) * 100,
                   "deteccion_pct": (a & b).sum() / max(1, b.sum()) * 100})
AL = pd.DataFrame(al)
R.round(3).to_csv(OUT / "error_por_zona.csv", index=False, sep=";", decimal=",", encoding="utf-8-sig")
AL.round(2).to_csv(OUT / "alerta_demanda_alta.csv", index=False, sep=";", decimal=",", encoding="utf-8-sig")
pd.set_option("display.width", 220)
print(R.round(2).to_string(index=False))
print("Total: MAE original", round(R.MAE_original.mean(), 2), "| corregido", round(R.MAE_corregido.mean(), 2))
print(AL.round(1).to_string(index=False))
