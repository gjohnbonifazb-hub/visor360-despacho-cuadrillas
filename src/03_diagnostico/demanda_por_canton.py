"""demanda_por_canton.py - Demanda por cantón, cuadrilla más cercana y ahorro de desplazamiento de una base nueva en cada cantón.
Parte del proyecto Visor 360 de despacho (TFM, UNIR 2026).
"""
import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / '02_capa_de_datos'))
import capa_datos as D  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUTS = ROOT / "analysis" / "outputs"
OUT = OUTS / "demanda_por_canton"
if OUT.exists():
    sys.exit(f"ABORTADO: {OUT} ya existe.")
OUT.mkdir(parents=True)
MIN = pd.read_csv(OUTS / "tiempos_de_viaje" / "minutos_entre_cantones.csv", sep=";", decimal=",", index_col=0, encoding="utf-8-sig")
BASE = {"QVD": "QUEVEDO", "BNF": "BUENA FE", "BBY": "BABAHOYO", "VNC": "VINCES", "PAL": "PALESTINA", "LMN": "LA MANA",
        "PCH": "PICHINCHA", "VNT": "VENTANAS", "VTN": "VENTANAS", "EMP": "EL EMPALME", "LCT": "EL CARMEN"}
c = D.casos(2026)
c = c[c.ap <= "2026-10-31 23:59:59"].copy()
oct_ = c[(c.f_fin >= "2026-10-01") & c.cuadrilla.notna()]
oct_ = oct_[oct_.tipo_cuadrilla.isin(["SNL", "STN", "INT"])]
bases_act = sorted({BASE.get(q.split()[1]) for q in oct_.cuadrilla.unique() if BASE.get(q.split()[1])})
print("Bases con cuadrilla de soporte o INT en octubre de 2026:", bases_act)
print("Subregión de cantones clave:", {k: D.SUBREGION.get(k) for k in ["BALZAR", "PALESTINA", "COLIMES", "VINCES", "VENTANAS", "EL EMPALME"]})
t = c.groupby("canton").agg(casos=("caso", "size"), sla=("cumple", "mean"))
t["pct"] = t.casos / t.casos.sum() * 100
t["sla"] = t.sla * 100
t["subregion"] = t.index.map(D.SUBREGION)


def mas_cercana(k, bases):
    v = {b: MIN.loc[b, k] for b in bases if b in MIN.index and k in MIN.columns}
    b = min(v, key=v.get)
    return b, v[b]


t[["base_cercana", "min_viaje"]] = [mas_cercana(k, bases_act) for k in t.index]
t["min_caso"] = t.casos * t.min_viaje
t = t.sort_values("casos", ascending=False)
t.round(2).to_csv(OUT / "demanda_por_canton_2026.csv", sep=";", decimal=",", encoding="utf-8-sig")
pd.set_option("display.width", 220)
print(t.round(1).head(26).to_string())
tot = t.min_caso.sum()
cand = [k for k in t.index if k in MIN.index]
filas = []
for k in cand:
    nuevo = sum(r.casos * min(r.min_viaje, MIN.loc[k, i]) for i, r in t.iterrows() if i in MIN.columns)
    cub = t[[MIN.loc[k, i] < r.min_viaje for i, r in t.iterrows()]]
    filas.append({"base_candidata": k, "subregion": D.SUBREGION.get(k), "ahorro_min_caso": tot - nuevo,
                  "ahorro_pct": (tot - nuevo) / tot * 100, "casos_que_acerca": int(cub.casos.sum()),
                  "cantones_que_acerca": ", ".join(cub.index[:8])})
A = pd.DataFrame(filas).sort_values("ahorro_min_caso", ascending=False)
A.round(2).to_csv(OUT / "ahorro_por_base_candidata.csv", index=False, sep=";", decimal=",", encoding="utf-8-sig")
print("\nAhorro de desplazamiento si se añade una cuadrilla con base en ...")
print(A.round(1).head(12).to_string(index=False))
# Cerrados sin visita y 24 h
sv = c[c.f_fin.isna()].copy()
sv["horas"] = (sv.ci - sv.ap) / pd.Timedelta(hours=1)
print("\nCerrados sin visita:", len(sv), f"({len(sv) / len(c) * 100:.1f} %)",
      "| mediana de horas hasta el cierre:", round(sv.horas.median(), 1),
      "| % cerrados entre 20 y 30 h:", round(sv.horas.between(20, 30).mean() * 100, 1),
      "| % cumple SLA:", round(sv.cumple.mean() * 100, 1))
print("Atendidos en campo al día siguiente de su apertura:",
      round(((c.f_fin.dt.normalize() - c.ap.dt.normalize()).dt.days == 1).mean() * 100, 1), "% de los casos")
