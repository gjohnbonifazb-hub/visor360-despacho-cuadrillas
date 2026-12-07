"""tiempos_de_viaje.py - Modelo de tiempos de viaje: distancia entre centroides por factor de carretera, calibrado con rutas medidas.
Parte del proyecto Visor 360 de despacho (TFM, UNIR 2026).
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / '02_capa_de_datos'))
import capa_datos as D  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "analysis" / "outputs" / "tiempos_de_viaje"
if OUT.exists():
    sys.exit(f"ABORTADO: {OUT} ya existe.")
OUT.mkdir(parents=True)

# Rutas medidas (punto medio de los rangos de la nota)
MEDIDAS = [("QUEVEDO", "VALENCIA", 16.7, 22.5), ("QUEVEDO", "BUENA FE", 18.5, 26.0), ("QUEVEDO", "MOCACHE", 22.5, 26.5),
           ("QUEVEDO", "EL EMPALME", 25.0, 33.5), ("QUEVEDO", "LA MANA", 30.5, 35.0), ("QUEVEDO", "VENTANAS", 58.0, 57.5),
           ("QUEVEDO", "VINCES", 102.0, 101.5), ("QUEVEDO", "BABAHOYO", 107.0, 109.0), ("VINCES", "BABAHOYO", 56.5, 57.0),
           ("BABAHOYO", "VENTANAS", 51.5, 52.5), ("PICHINCHA", "EL EMPALME", 30.0, 37.0), ("EL CARMEN", "QUEVEDO", 122.0, 110.0)]

ex = D.extracto(2026)
t = ex[(ex.TIPO == "TECNICO") & ex.CANTON.isin(D.SUCURSAL)].drop_duplicates("NUMERO_CASO")
lat = pd.to_numeric(t.LATITUD, errors="coerce")
lon = pd.to_numeric(t.LONGITUD, errors="coerce")
ok = lat.between(-3.5, 1.5) & lon.between(-81.5, -77.5)
g = pd.DataFrame({"canton": t.CANTON[ok], "lat": lat[ok], "lon": lon[ok]})
cen = g.groupby("canton").agg(lat=("lat", "median"), lon=("lon", "median"), n=("lat", "size"))


def hav(a1, o1, a2, o2):
    p1, p2 = np.radians(a1), np.radians(a2)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(o2 - o1) / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(a))


g = g.join(cen[["lat", "lon"]], on="canton", rsuffix="_c")
cen["dispersion_km"] = g.assign(d=hav(g.lat, g.lon, g.lat_c, g.lon_c)).groupby("canton").d.median()
C = list(cen.index)
recta = pd.DataFrame([[hav(cen.lat[a], cen.lon[a], cen.lat[b], cen.lon[b]) for b in C] for a in C], index=C, columns=C)

r = pd.DataFrame(MEDIDAS, columns=["origen", "destino", "km_carretera", "min_medidos"])
r["km_recta_centroides"] = [recta.loc[a, b] for a, b in zip(r.origen, r.destino)]
factor = float((r.km_recta_centroides * r.km_carretera).sum() / (r.km_recta_centroides ** 2).sum())
min_por_km = float((r.km_recta_centroides * r.min_medidos).sum() / (r.km_recta_centroides ** 2).sum())
r["km_estimados"] = r.km_recta_centroides * factor
r["min_estimados"] = r.km_recta_centroides * min_por_km
r["error_min"] = r.min_estimados - r.min_medidos
r["error_pct"] = r.error_min / r.min_medidos * 100
r.round(2).to_csv(OUT / "contraste_rutas_medidas.csv", index=False, sep=";", decimal=",", encoding="utf-8-sig")

minutos = recta * min_por_km
for c in C:  # dentro del cantón: dispersión mediana al mismo ritmo, mínimo 10 minutos
    minutos.loc[c, c] = max(10.0, cen.dispersion_km[c] * factor * (min_por_km / factor))
minutos.round(1).to_csv(OUT / "minutos_entre_cantones.csv", sep=";", decimal=",", encoding="utf-8-sig")
cen.round(3).to_csv(OUT / "centroides_cantones.csv", sep=";", decimal=",", encoding="utf-8-sig")
resumen = {"factor_carretera": round(factor, 3), "min_por_km_recto": round(min_por_km, 3),
           "error_abs_medio_min": round(r.error_min.abs().mean(), 1), "error_abs_medio_pct": round(r.error_pct.abs().mean(), 1),
           "error_max_pct": round(r.error_pct.abs().max(), 1), "rutas": len(r)}
pd.Series(resumen).to_csv(OUT / "resumen_modelo_viaje.csv", sep=";", encoding="utf-8-sig")
print(resumen)
print(r.round(1).to_string(index=False))
