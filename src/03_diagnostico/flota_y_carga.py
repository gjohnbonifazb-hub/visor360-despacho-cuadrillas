"""flota_y_carga.py - Cuadrillas de soporte activas por mes, casos por cuadrilla y regresión de la carga sobre el cumplimiento del SLA.
Parte del proyecto Visor 360 de despacho (TFM, UNIR 2026).
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / '02_capa_de_datos'))
import capa_datos as D  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "analysis" / "outputs" / "flota_y_carga"
if OUT.exists():
    sys.exit(f"ABORTADO: {OUT} ya existe.")
OUT.mkdir(parents=True)

c = D.todos_los_casos()
c = c[c.ap <= "2026-10-31 23:59:59"].copy()
c["mes"] = c.ap.dt.to_period("M")
g = c.groupby("mes").agg(casos=("caso", "size"), cumplimiento=("cumple", "mean"))
g["cumplimiento"] *= 100
f = c.dropna(subset=["cuadrilla", "f_fin"]).copy()
f["mes_f"] = f.f_fin.dt.to_period("M")
f["grupo"] = np.select([f.tipo_cuadrilla.isin(["SNL", "STN"]), f.tipo_cuadrilla.eq("INT")], ["soporte", "INT"], "otras")
act = f.groupby(["mes_f", "grupo"]).cuadrilla.nunique().unstack(fill_value=0)
for k in ("soporte", "INT", "otras"):
    g[f"cuadrillas_{k}"] = act.get(k, pd.Series(dtype=float)).reindex(g.index).fillna(0)
g["cuadrillas_total"] = g[["cuadrillas_soporte", "cuadrillas_INT", "cuadrillas_otras"]].sum(axis=1)
g["casos_por_cuadrilla_soporte"] = g.casos / g.cuadrillas_soporte
g["casos_por_cuadrilla_total"] = g.casos / g.cuadrillas_total
cas = f.groupby(["mes_f", "grupo"]).size().unstack(fill_value=0)
g["pct_casos_por_soporte"] = (cas.get("soporte") / cas.sum(axis=1) * 100).reindex(g.index)
g = g.loc[pd.Period("2023-01", "M"):]
g.round(2).to_csv(OUT / "flota_mensual.csv", sep=";", decimal=",", encoding="utf-8-sig")

# Detalle de octubre de 2026 por subregión y tipo
o = f[f.mes_f == pd.Period("2026-10", "M")].copy()
o["subregion"] = o.base.map({"QVD": "QUEVEDO", "BNF": "BUENA FE", "BBY": "BABAHOYO", "VNC": "VINCES", "PAL": "PALESTINA",
                             "LMN": "LA MANA", "PCH": "PICHINCHA", "VNT": "VENTANAS", "VTN": "VENTANAS",
                             "EMP": "EL EMPALME", "LCT": "EL CARMEN"}).map(D.SUBREGION)
oct_ = o.groupby(["subregion", "tipo_cuadrilla"]).agg(cuadrillas=("cuadrilla", "nunique"), casos=("caso", "size"))
oct_.to_csv(OUT / "flota_octubre_2026.csv", sep=";", encoding="utf-8-sig")
print(oct_.to_string())

# Relación carga por cuadrilla de soporte - cumplimiento
gr = g.replace([np.inf, -np.inf], np.nan).dropna(subset=["casos_por_cuadrilla_soporte", "cumplimiento"])
X = sm.add_constant(gr[["casos_por_cuadrilla_soporte"]].astype(float))
m = sm.OLS(gr.cumplimiento.astype(float), X).fit()
pend, p, r2 = m.params.iloc[1], m.pvalues.iloc[1], m.rsquared
rho = gr[["casos_por_cuadrilla_soporte", "cumplimiento"]].corr(method="spearman").iloc[0, 1]
pd.Series({"pendiente_pp_por_caso_cuadrilla": pend, "p_valor": p, "R2": r2, "rho_spearman": rho,
           "meses": len(gr)}).to_csv(OUT / "regresion_carga_cumplimiento.csv", sep=";", encoding="utf-8-sig")
print(f"Cada caso adicional por cuadrilla de soporte y mes: {pend:+.3f} pp de cumplimiento (p={p:.4f}, R2={r2:.2f}, rho={rho:.2f})")

# Figura: línea de tiempo
plt.rcParams.update({"font.family": "Calibri", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
x = g.index.to_timestamp()
fig, axs = plt.subplots(3, 1, figsize=(7.5, 7.2), sharex=True)
axs[0].plot(x, g.cuadrillas_soporte, color="#0B5394", lw=2, label="Soporte (SNL + STN)")
axs[0].plot(x, g.cuadrillas_INT, color="#C9A227", lw=1.6, label="Interurbanas (INT)")
axs[0].plot(x, g.cuadrillas_otras, color="#9AA5B1", lw=1.4, label="Otras")
axs[0].set_ylabel("Cuadrillas activas\n(al menos un caso)"); axs[0].legend(frameon=False, fontsize=8, ncol=3, loc="upper left")
axs[1].bar(x, g.casos, width=20, color="#D5DBE1", label="Casos técnicos")
ax1b = axs[1].twinx()
ax1b.plot(x, g.casos_por_cuadrilla_soporte, color="#C0392B", lw=1.8, label="Casos por cuadrilla de soporte")
ax1b.spines["top"].set_visible(False)
axs[1].set_ylabel("Casos técnicos/mes"); ax1b.set_ylabel("Casos por cuadrilla\nde soporte", color="#C0392B")
axs[2].plot(x, g.cumplimiento, color="#0B5394", lw=2, marker="o", ms=3)
axs[2].axhline(80, color="#C0392B", ls="--", lw=1)
axs[2].set_ylabel("Cumplimiento SLA (%)")
axs[2].xaxis.set_major_formatter(mdates.DateFormatter("%m-%Y"))
for ax in list(axs) + [ax1b]:
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",")))
fig.tight_layout()
fig.savefig(OUT / "F_flota_demanda_cumplimiento.png", dpi=200, bbox_inches="tight")
fig2, ax = plt.subplots(figsize=(7.5, 3.4))
ax.scatter(g.casos_por_cuadrilla_soporte, g.cumplimiento, c=[d.year for d in x], cmap="Blues", edgecolor="#333", s=36)
xs = np.linspace(g.casos_por_cuadrilla_soporte.min(), g.casos_por_cuadrilla_soporte.max(), 50)
ax.plot(xs, m.params.iloc[0] + pend * xs, color="#C0392B", lw=1.5)
for d, xv, yv in zip(x, g.casos_por_cuadrilla_soporte, g.cumplimiento):
    if d.year == 2026:
        ax.annotate(d.strftime("%m-%y"), (xv, yv), fontsize=7, xytext=(3, 3), textcoords="offset points")
ax.set_xlabel("Casos técnicos por cuadrilla de soporte y mes"); ax.set_ylabel("Cumplimiento SLA (%)")
fig2.tight_layout()
fig2.savefig(OUT / "F_carga_cuadrilla_vs_cumplimiento.png", dpi=200, bbox_inches="tight")
pd.set_option("display.width", 200)
print(g[["casos", "cumplimiento", "cuadrillas_soporte", "cuadrillas_INT", "cuadrillas_otras", "casos_por_cuadrilla_soporte",
         "pct_casos_por_soporte"]].round(1).to_string())
