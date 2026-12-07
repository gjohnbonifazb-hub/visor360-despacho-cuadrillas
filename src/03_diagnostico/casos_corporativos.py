"""casos_corporativos.py - Horas de casos corporativos por cuadrilla y su relación con los casos HOME y el cumplimiento (regresión mensual).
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

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "analysis" / "outputs" / "casos_corporativos"
if OUT.exists():
    sys.exit(f"ABORTADO: {OUT} ya existe.")
OUT.mkdir(parents=True)
JORNADA_H = 9.5


def horas(s):
    t = pd.to_timedelta(s.str.extract(r"(\d{1,2}:\d{2}:\d{2})", expand=False), errors="coerce")
    return t.dt.total_seconds() / 3600


k = pd.read_csv(ROOT / "data" / "anon" / "CORPORATIVOS_2025_2026_anon_v03.csv", sep=";", dtype=str, encoding="utf-8-sig",
                keep_default_na=False)
k["ap"] = D.fechas(k.FE_APERTURA)
k = k[(k.ap >= "2025-01-01") & (k.ap <= "2026-10-31 23:59:59")].copy()
k["mes"] = k.ap.dt.to_period("M")
k["t_empresa_h"] = horas(k["PROM. T.EMPRESA"])
k["t_incid_h"] = horas(k["PROM. T.INCIDENCIA"])
k["t_cuadrilla_h"] = np.where(k.t_incid_h > 0, k.t_incid_h, k.t_empresa_h)
k["subregion"] = k.CANTON.map(D.SUBREGION).fillna("Sin identificar / fuera")
k["t_caso_h"] = pd.to_numeric(k["T. CASO(HH)"].str.replace(",", "."), errors="coerce")
con_cuad = k.CUADRILLAS != "-"
pasa_ts = k.RECORRIDO.str.contains("Tecnica Sucursal", case=False)
k["clase"] = np.select([con_cuad, pasa_ts], ["A Atendido por cuadrilla", "B Jefatura sin cuadrilla"], "C Fuera de la sucursal")
res_clase = k.groupby("clase").agg(casos=("NUMERO_CASO", "size"), t_empresa_mediana_h=("t_empresa_h", "median"),
                                   t_incid_mediana_h=("t_incid_h", "median"), t_cuadrilla_mediana_h=("t_cuadrilla_h", "median"),
                                   ceros_incid_pct=("t_incid_h", lambda s: (s.fillna(0) == 0).mean() * 100),
                                   ceros_ambos_pct=("t_cuadrilla_h", lambda s: (s.fillna(0) == 0).mean() * 100),
                                   t_empresa_p75_h=("t_empresa_h", lambda s: s.quantile(.75)),
                                   t_caso_mediana_h=("t_caso_h", "median"))
res_clase["pct"] = res_clase.casos / res_clase.casos.sum() * 100
res_clase.round(2).to_csv(OUT / "clases_corporativos.csv", sep=";", decimal=",", encoding="utf-8-sig")
print(res_clase.round(2).to_string())

# Horas corporativas por cuadrilla (casos clase A)
a = k[k.clase.str.startswith("A")].assign(cuadrilla=lambda d: d.CUADRILLAS.str.split("|"))
a["n_cuad"] = a.cuadrilla.str.len()
a = a.explode("cuadrilla")
a["horas"] = a.t_cuadrilla_h.clip(upper=JORNADA_H) / a.n_cuad
MINV = pd.read_csv(ROOT / "analysis" / "outputs" / "tiempos_de_viaje" / "minutos_entre_cantones.csv", sep=";", decimal=",",
                   index_col=0, encoding="utf-8-sig")
BASEC = {"QVD": "QUEVEDO", "BNF": "BUENA FE", "BBY": "BABAHOYO", "VNC": "VINCES", "PAL": "PALESTINA", "LMN": "LA MANA",
         "PCH": "PICHINCHA", "VNT": "VENTANAS", "VTN": "VENTANAS", "EMP": "EL EMPALME", "LCT": "EL CARMEN"}
a["base_c"] = a.cuadrilla.str.extract(r"SUC (\w{3}) ", expand=False).map(BASEC)
_lu = a.CIUDAD == "La Unión"
a.loc[_lu, "CANTON"] = np.where(a.loc[_lu, "base_c"].map(D.SUBREGION) == "Subregión Quevedo", "LA UNION (QUEVEDO)", "BABAHOYO")
MINV.loc["LA UNION (QUEVEDO)"] = (MINV.loc["VALENCIA"] + MINV.loc["LA MANA"]) / 2
MINV["LA UNION (QUEVEDO)"] = MINV.loc["LA UNION (QUEVEDO)"]
MINV.loc["LA UNION (QUEVEDO)", "LA UNION (QUEVEDO)"] = 10.0
a["subregion"] = np.where(a.CANTON == "LA UNION (QUEVEDO)", "Subregión Quevedo", a.subregion)
print("La Unión reasignada según la cuadrilla:", a.loc[_lu, "CANTON"].value_counts().to_dict())
a["viaje_ida_h"] = [MINV.loc[b, c] / 60 if b in MINV.index and c in MINV.columns else np.nan
                    for b, c in zip(a.base_c, a.CANTON)]
vj = a[a.ap >= "2026-01-01"].groupby("subregion").agg(casos=("NUMERO_CASO", "size"),
                                                     viaje_ida_mediana_h=("viaje_ida_h", "median"),
                                                     t_cuadrilla_mediana_h=("t_cuadrilla_h", "median"),
                                                     horas_total=("horas", "sum"))
vj["pct_tiempo_en_viaje_ida_y_vuelta"] = (2 * vj.viaje_ida_mediana_h / vj.t_cuadrilla_mediana_h * 100).round(1)
vj.round(2).to_csv(OUT / "corporativos_por_subregion_2026.csv", sep=";", decimal=",", encoding="utf-8-sig")
print("\nCorporativos atendidos por cuadrilla en 2026, por subregión del cliente:")
print(vj.round(2).to_string())
print("cantón del cliente identificado:", round((k.CANTON != "-").mean() * 100, 1), "%")
a["tipo"] = a.cuadrilla.str.extract(r"SUC \w{3} (\w{3})", expand=False)
a["dia"] = a.ap.dt.normalize()

h = pd.concat([D.casos(2025), D.casos(2026)])
h = h[(h.ap >= "2025-01-01") & (h.ap <= "2026-10-31 23:59:59")]
h["mes"] = h.ap.dt.to_period("M")
hf = h.dropna(subset=["cuadrilla", "f_fin"])
hf = hf[hf.f_fin <= "2026-10-31 23:59:59"].copy()
hf["mes_f"] = hf.f_fin.dt.to_period("M")
hf["dia"] = hf.f_fin.dt.normalize()
SOP = ["SNL", "STN"]
cuads = hf[hf.tipo_cuadrilla.isin(SOP)].groupby("mes_f").cuadrilla.unique()
filas = []
for mes, lista in cuads.items():
    dias = pd.date_range(mes.start_time, mes.end_time.normalize())
    for q in lista:
        tipo = q.split()[2]
        disp = (len(dias) if tipo == "SNL" else int((dias.dayofweek < 5).sum())) * JORNADA_H
        hc = a[(a.cuadrilla == q) & (a.mes == mes)].horas.sum()
        nh = int(((hf.cuadrilla == q) & (hf.mes_f == mes)).sum())
        filas.append({"mes": mes, "cuadrilla": q, "tipo": tipo, "horas_disponibles": disp, "horas_corp": hc,
                      "casos_home": nh, "casos_corp": int(((a.cuadrilla == q) & (a.mes == mes)).sum())})
cm = pd.DataFrame(filas)
cm["pct_jornada_corp"] = cm.horas_corp / cm.horas_disponibles * 100
mens = cm.groupby("mes").agg(cuadrillas_soporte=("cuadrilla", "nunique"), horas_corp=("horas_corp", "sum"),
                             horas_disp=("horas_disponibles", "sum"), casos_corp=("casos_corp", "sum"),
                             casos_home=("casos_home", "sum"))
mens["pct_jornada_corp"] = mens.horas_corp / mens.horas_disp * 100
mens["horas_corp_por_cuadrilla"] = mens.horas_corp / mens.cuadrillas_soporte
mens["home_cumplimiento"] = h.groupby("mes").cumple.mean().reindex(mens.index) * 100
mens["home_casos_mes"] = h.groupby("mes").size().reindex(mens.index)
mens["home_por_cuadrilla"] = mens.home_casos_mes / mens.cuadrillas_soporte
mens.round(2).to_csv(OUT / "horas_corporativas_mensual.csv", sep=";", decimal=",", encoding="utf-8-sig")
anual = mens.groupby(mens.index.year).agg(horas_corp_por_cuadrilla_mes=("horas_corp_por_cuadrilla", "mean"),
                                           pct_jornada_corp=("pct_jornada_corp", "mean"),
                                           cuadrillas=("cuadrillas_soporte", "mean"), cumplimiento=("home_cumplimiento", "mean"))
anual.round(2).to_csv(OUT / "horas_corporativas_anual.csv", sep=";", decimal=",", encoding="utf-8-sig")
print("\n", anual.round(2).to_string())

# Cuadrilla-día 2026: casos HOME según horas corporativas del día
a26 = a[a.dia >= "2026-01-01"].groupby(["cuadrilla", "dia"]).horas.sum()
hd = hf[(hf.tipo_cuadrilla.isin(SOP)) & (hf.dia >= "2026-01-01")].groupby(["cuadrilla", "dia"]).size()
idx = hd.index.union(a26.index)
cd = pd.DataFrame({"home": hd.reindex(idx, fill_value=0), "h_corp": a26.reindex(idx, fill_value=0)})
cd = cd[cd.index.get_level_values(0).isin(set(hd.index.get_level_values(0)))]
cd["tramo"] = pd.cut(cd.h_corp, [-0.01, 0, 1, 2, 4, 24], labels=["0 h", "0-1 h", "1-2 h", "2-4 h", "> 4 h"])
tr = cd.groupby("tramo", observed=True).agg(cuadrilla_dias=("home", "size"), home_medio=("home", "mean"))
tr.round(2).to_csv(OUT / "home_segun_horas_corp_2026.csv", sep=";", decimal=",", encoding="utf-8-sig")
print("\nCasos HOME por cuadrilla-día de soporte según horas corporativas ese día (2026):")
print(tr.round(2).to_string())
r = sm.OLS(cd.home.astype(float), sm.add_constant(cd[["h_corp"]].astype(float))).fit(cov_type="HC1")
print(f"Cada hora corporativa resta {r.params['h_corp']:.3f} casos HOME a la cuadrilla ese día (p = {r.pvalues['h_corp']:.2g})")

# Regresión mensual con horas corporativas por cuadrilla
x = mens.dropna()
reg = sm.OLS(x.home_cumplimiento.astype(float),
             sm.add_constant(x[["home_por_cuadrilla", "horas_corp_por_cuadrilla"]].astype(float))).fit(cov_type="HC1")
print("\n", reg.summary().tables[1], f"\nR2 = {reg.rsquared:.3f} | meses = {len(x)}")
pd.DataFrame({"coef": reg.params, "p_valor": reg.pvalues}).assign(R2=reg.rsquared, meses=len(x)).round(4).to_csv(
    OUT / "regresion_mensual_horas.csv", sep=";", decimal=",", encoding="utf-8-sig")
pd.Series({"horas_corp_por_hora_home_dia": r.params["h_corp"], "p": r.pvalues["h_corp"]}).to_csv(
    OUT / "resumen_cuadrilla_dia.csv", sep=";", encoding="utf-8-sig")

# Figura
plt.rcParams.update({"font.family": "Calibri", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
xs = mens.index.to_timestamp()
fig, ax = plt.subplots(figsize=(7.5, 3.4))
ax.bar(xs, mens.pct_jornada_corp, width=20, color="#D5DBE1", label="Jornada de soporte dedicada a corporativos (%)")
ax.set_ylabel("% de la jornada de las\ncuadrillas de soporte")
ax2 = ax.twinx()
ax2.plot(xs, mens.home_cumplimiento, color="#0B5394", lw=2, marker="o", ms=3, label="Cumplimiento SLA HOME (%)")
ax2.axhline(80, color="#C0392B", ls="--", lw=1)
ax2.set_ylabel("Cumplimiento SLA HOME (%)", color="#0B5394")
ax2.spines["top"].set_visible(False)
ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%Y"))
for z in (ax, ax2):
    z.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",")))
fig.legend(frameon=False, fontsize=8, loc="upper center", ncol=2)
fig.tight_layout()
fig.savefig(OUT / "F_jornada_corporativa_vs_sla_home.png", dpi=200, bbox_inches="tight")
pd.set_option("display.width", 220)
print(mens[["cuadrillas_soporte", "casos_corp", "horas_corp_por_cuadrilla", "pct_jornada_corp", "home_por_cuadrilla",
            "home_cumplimiento"]].round(1).to_string())
