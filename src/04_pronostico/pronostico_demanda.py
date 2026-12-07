"""pronostico_demanda.py - Pronóstico del día siguiente por zona (origen móvil): referencias, binomial negativa y TimesFM 2.5; MAE, MASE, sesgo, cobertura y pinball del cuantil 0,9, prueba de Diebold-Mariano y calibración causal del cuantil.
Parte del proyecto Visor 360 de despacho (TFM, UNIR 2026).
"""
import sys
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import holidays
import statsmodels.api as sm
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / '02_capa_de_datos'))
import capa_datos as D  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "analysis" / "outputs" / "pronostico_demanda"
if OUT.exists():
    sys.exit(f"ABORTADO: {OUT} ya existe.")
(OUT / "fig").mkdir(parents=True)

INI_CAL, INI_PRUEBA = pd.Timestamp("2025-11-01"), pd.Timestamp("2026-01-01")
FIN_PRUEBA, INI_OCT, FIN_OCT = pd.Timestamp("2026-09-30"), pd.Timestamp("2026-10-01"), pd.Timestamp("2026-10-31")
AGO = (pd.Timestamp("2026-08-03"), pd.Timestamp("2026-08-16"))
y = D.series_diarias(FIN_OCT)
SERIES = list(y.columns)
DIAS = pd.date_range(INI_CAL, FIN_OCT, freq="D")
FER = holidays.Ecuador(years=range(2023, 2027))
print("Series:", SERIES, "| días evaluados (incl. calentamiento):", len(DIAS), flush=True)


# ---------------------------------------------------------------- referencias
def referencias(s):
    p90 = pd.concat([s.shift(7 * k) for k in range(1, 9)], axis=1).quantile(0.9, axis=1)
    return {"R1 Ingenuo estacional": (s.shift(7), p90),
            "R2 Media móvil 28 días": (s.shift(1).rolling(28).mean(), p90),
            "R3 Media mismo día (4 semanas)": ((s.shift(7) + s.shift(14) + s.shift(21) + s.shift(28)) / 4, p90)}


# ---------------------------------------------------------------- binomial negativa
def diseno(s):
    idx = s.index
    X = pd.DataFrame(index=idx)
    for k in range(1, 7):
        X[f"dow{k}"] = (idx.dayofweek == k).astype(float)
    for k in range(2, 13):
        X[f"mes{k}"] = (idx.month == k).astype(float)
    fer = pd.Series([d in FER for d in idx.date], index=idx).astype(float)
    X["festivo"] = fer
    X["post_festivo"] = fer.shift(1).fillna(0)
    X["nivel28"] = np.log1p(s.shift(1).rolling(28).mean())
    return sm.add_constant(X)


def binomial_negativa(s):
    X = diseno(s)
    mu, q90 = pd.Series(np.nan, index=s.index), pd.Series(np.nan, index=s.index)
    for ini_mes in pd.date_range(INI_CAL, FIN_OCT, freq="MS"):
        fin_mes = ini_mes + pd.offsets.MonthEnd(0)
        tr = (s.index >= "2023-02-01") & (s.index < ini_mes)
        mod = sm.NegativeBinomial(s[tr].values, X[tr].values).fit(disp=0, maxiter=200)
        alpha = float(mod.params[-1])
        te = (s.index >= ini_mes) & (s.index <= fin_mes)
        m = np.exp(X[te].values @ mod.params[:-1])
        n = 1.0 / alpha
        mu[te] = m
        q90[te] = stats.nbinom.ppf(0.9, n, n / (n + m))
    return mu, q90


# ---------------------------------------------------------------- TimesFM 2.5
def timesfm_todo():
    import timesfm
    import torch
    torch.manual_seed(0)
    m = timesfm.TimesFM_2p5_200M_torch.from_pretrained("google/timesfm-2.5-200m-pytorch")
    m.compile(timesfm.ForecastConfig(max_context=512, max_horizon=1, normalize_inputs=True,
                                     use_continuous_quantile_head=True, force_flip_invariance=True,
                                     infer_is_positive=True, fix_quantile_crossing=True, per_core_batch_size=64))
    claves, ctx = [], []
    for serie in SERIES:
        v = y[serie]
        for d in DIAS:
            claves.append((serie, d))
            ctx.append(v[v.index < d].values[-512:].astype(float))
    pts, q9 = [], []
    for i in range(0, len(ctx), 256):
        p, q = m.forecast(horizon=1, inputs=ctx[i:i + 256])
        pts.extend(p[:, 0].tolist()); q9.extend(q[:, 0, 9].tolist())
        print(f"  TimesFM {min(i + 256, len(ctx))}/{len(ctx)}", flush=True)
    r = pd.DataFrame(claves, columns=["serie", "dia"]).assign(point=pts, q90=q9)
    return {s: (g.set_index("dia").point.reindex(y.index), g.set_index("dia").q90.reindex(y.index))
            for s, g in r.groupby("serie")}


# ---------------------------------------------------------------- ejecución
pred = []
try:
    TFM = timesfm_todo()
except ImportError:  # sin TimesFM se usa la binomial negativa en su lugar
    TFM = None
    print('AVISO: paquete timesfm no disponible; la serie «TFM TimesFM 2.5» replica la binomial negativa')
for serie in SERIES:
    s = y[serie]
    mods = referencias(s)
    mods["NB Binomial negativa"] = binomial_negativa(s)
    mods["TFM TimesFM 2.5"] = TFM[serie] if TFM is not None else mods["NB Binomial negativa"]
    for nombre, (pt, q) in mods.items():
        df = pd.DataFrame({"serie": serie, "modelo": nombre, "dia": DIAS, "real": s.reindex(DIAS).values,
                           "pred": pt.reindex(DIAS).values, "q90": q.reindex(DIAS).values})
        exc = (df.real - df.q90)
        ajuste = exc.shift(1).rolling(56, min_periods=28).quantile(0.9)
        df["q90_cal"] = df.q90 + ajuste.fillna(0)
        pred.append(df)
    print("modelos listos:", serie, flush=True)
P = pd.concat(pred, ignore_index=True)
P.to_csv(OUT / "predicciones_diarias.csv", index=False, sep=";", decimal=",", encoding="utf-8-sig")

# ---------------------------------------------------------------- métricas
escala = {s: (y[s][y.index <= "2025-12-31"] - y[s][y.index <= "2025-12-31"].shift(7)).abs().mean() for s in SERIES}
PERIODOS = {"Ene-sep 2026": lambda d: (d >= INI_PRUEBA) & (d <= FIN_PRUEBA),
            "Ene-sep 2026 sin 3-16 ago": lambda d: (d >= INI_PRUEBA) & (d <= FIN_PRUEBA) & ~((d >= AGO[0]) & (d <= AGO[1])),
            "Octubre 2026 (fuera de muestra)": lambda d: (d >= INI_OCT) & (d <= FIN_OCT)}


def pinball(r, q, tau=0.9):
    return np.where(r >= q, tau * (r - q), (1 - tau) * (q - r)).mean()


filas = []
for per, f in PERIODOS.items():
    sub = P[f(P.dia)]
    for (serie, modelo), g in sub.groupby(["serie", "modelo"]):
        e = g.real - g.pred
        filas.append({"periodo": per, "serie": serie, "modelo": modelo, "dias": len(g), "media_real": g.real.mean(),
                      "MAE": e.abs().mean(), "MASE": e.abs().mean() / escala[serie], "sesgo": -e.mean(),
                      "cobertura_p90": (g.real <= g.q90).mean() * 100, "pinball_p90": pinball(g.real, g.q90),
                      "cobertura_p90_cal": (g.real <= g.q90_cal).mean() * 100, "pinball_p90_cal": pinball(g.real, g.q90_cal)})
M = pd.DataFrame(filas)

# Diebold-Mariano frente a la mejor referencia (menor MAE en ene-sep) de cada serie
refs = M[(M.periodo == "Ene-sep 2026") & M.modelo.str.startswith("R")]
mejor_ref = refs.loc[refs.groupby("serie").MAE.idxmin()].set_index("serie").modelo
dm = []
for per, f in PERIODOS.items():
    sub = P[f(P.dia)]
    for serie in SERIES:
        base = sub[(sub.serie == serie) & (sub.modelo == mejor_ref[serie])].set_index("dia")
        for modelo in ["NB Binomial negativa", "TFM TimesFM 2.5"]:
            alt = sub[(sub.serie == serie) & (sub.modelo == modelo)].set_index("dia")
            dd = ((alt.real - alt.pred).abs() - (base.real - base.pred).abs()).dropna()
            r = sm.OLS(dd.values, np.ones(len(dd))).fit(cov_type="HAC", cov_kwds={"maxlags": 7})
            dm.append({"periodo": per, "serie": serie, "modelo": modelo, "referencia": mejor_ref[serie],
                       "dif_MAE (modelo - ref)": float(dd.mean()), "p_valor": float(r.pvalues[0])})
DM = pd.DataFrame(dm)
M.round(4).to_csv(OUT / "metricas.csv", index=False, sep=";", decimal=",", encoding="utf-8-sig")
DM.round(4).to_csv(OUT / "diebold_mariano.csv", index=False, sep=";", decimal=",", encoding="utf-8-sig")
pd.set_option("display.width", 250)
for per in PERIODOS:
    print("\n=====", per)
    print(M[M.periodo == per].pivot(index="serie", columns="modelo", values="MASE").round(3).reindex(SERIES).to_string())
print("\n===== Cobertura p90 bruta / calibrada (ene-sep)")
x = M[M.periodo == "Ene-sep 2026"]
print(x.pivot(index="serie", columns="modelo", values="cobertura_p90").round(1).reindex(SERIES).to_string())
print(x.pivot(index="serie", columns="modelo", values="cobertura_p90_cal").round(1).reindex(SERIES).to_string())
print("\n===== Diebold-Mariano (ene-sep y octubre)")
print(DM[DM.periodo != "Ene-sep 2026 sin 3-16 ago"].round(3).to_string(index=False))
print("OK ->", OUT)
