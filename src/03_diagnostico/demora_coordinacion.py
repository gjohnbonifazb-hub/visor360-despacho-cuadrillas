"""demora_coordinacion.py - Demora de asignación con la cuadrilla ya libre (horario hábil), por año, franja y subregión.
Parte del proyecto Visor 360 de despacho (TFM, UNIR 2026).
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / '02_capa_de_datos'))
import capa_datos as D  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "analysis" / "outputs" / "demora_coordinacion"
if OUT.exists():
    sys.exit(f"ABORTADO: {OUT} ya existe.")
OUT.mkdir(parents=True)
H = pd.Timedelta(hours=1)
filas = []
for anio in (2023, 2024, 2025, 2026):
    c = D.casos(anio)
    c = c[c.ap <= "2026-10-31 23:59:59"].dropna(subset=["cuadrilla", "f_fin", "f_tarea", "f_asig"]).copy()
    c = c.sort_values(["cuadrilla", "f_fin"])
    c["dia_f"] = c.f_fin.dt.normalize()
    c["fin_anterior"] = c.groupby(["cuadrilla", "dia_f"]).f_fin.shift(1)
    # cuadrilla libre: ya había terminado su caso anterior del día cuando se creó la tarea (o no tenía otro ese día)
    c["libre_al_crear"] = c.fin_anterior.isna() | (c.fin_anterior <= c.f_tarea)
    c["coord_min"] = (c.f_asig - c.f_tarea) / pd.Timedelta(minutes=1)
    h = c.f_tarea.dt.hour
    c["habil"] = (h >= 8) & (h < 20)
    c["franja"] = pd.cut(h, [-1, 7, 11, 15, 19, 24], labels=["00-08", "08-12", "12-16", "16-20", "20-24"]).astype(str)
    filas.append(c[["anio", "subregion", "franja", "habil", "libre_al_crear", "coord_min"]])
d = pd.concat(filas)
d = d[(d.coord_min >= 0) & (d.coord_min < 24 * 60)]
sel = d[d.libre_al_crear & d.habil]
q = lambda s, p: s.quantile(p)  # noqa: E731
anual = sel.groupby("anio").coord_min.agg(casos="size", mediana="median", p25=lambda s: q(s, .25), p75=lambda s: q(s, .75))
anual["todos_mediana"] = d[d.habil].groupby("anio").coord_min.median()
anual.round(1).to_csv(OUT / "coordinacion_por_anio.csv", sep=";", decimal=",", encoding="utf-8-sig")
print("Demora de coordinación (min) con la cuadrilla libre al crearse la tarea, horario hábil:")
print(anual.round(1).to_string())
s26 = sel[sel.anio == 2026]
fr = s26.groupby("franja").coord_min.agg(casos="size", mediana="median", p75=lambda s: q(s, .75))
sr = s26.groupby("subregion").coord_min.agg(casos="size", mediana="median", p75=lambda s: q(s, .75))
fr.round(1).to_csv(OUT / "coordinacion_2026_por_franja.csv", sep=";", decimal=",", encoding="utf-8-sig")
sr.round(1).to_csv(OUT / "coordinacion_2026_por_subregion.csv", sep=";", decimal=",", encoding="utf-8-sig")
print("\n2026 por franja:\n", fr.round(1).to_string(), "\n\n2026 por subregión:\n", sr.round(1).to_string())
pd.Series({"mediana_2026_min": s26.coord_min.median(), "p25_2026_min": q(s26.coord_min, .25),
           "p75_2026_min": q(s26.coord_min, .75), "casos_2026": len(s26)}).to_csv(OUT / "resumen.csv", sep=";", encoding="utf-8-sig")
