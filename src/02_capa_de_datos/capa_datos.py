"""capa_datos.py - Capa de datos: une los extractos anonimizados, cuenta una sola vez los casos backbone, define el universo de casos técnicos de la sucursal y aplica la regla de horas hábiles (08:00-20:00, lunes a domingo, 4 h).
Parte del proyecto Visor 360 de despacho (TFM, UNIR 2026).
"""
import re
import unicodedata
from functools import lru_cache
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
ANON = ROOT / "data" / "anon"
FLAG = "%CASOS 4 Hlab (Lunes a Domingo)"
THL = "T. CASO Hlab (Lunes a Domingo)"

SUB_QUEVEDO = ["QUEVEDO", "BUENA FE", "EL EMPALME", "VALENCIA", "LA MANA", "MOCACHE", "PICHINCHA", "QUINSALOMA",
               "GUARANDA", "LAS NAVES", "PANGUA", "MANGA DEL CURA", "EL CARMEN"]
SUB_BABAHOYO = ["BABAHOYO", "VINCES", "VENTANAS", "BALZAR", "PUEBLOVIEJO", "URDANETA", "ALFREDO BAQUERIZO MORENO (JUJAN)",
                "PALENQUE", "BABA", "PALESTINA", "CALUMA", "COLIMES", "MONTALVO", "ECHEANDIA"]
SUCURSAL = SUB_QUEVEDO + SUB_BABAHOYO
SUBREGION = {c: "Subregión Quevedo" for c in SUB_QUEVEDO} | {c: "Subregión Babahoyo" for c in SUB_BABAHOYO}
ZONA_PROPIA = {"QUEVEDO": "Quevedo", "BUENA FE": "Buena Fe", "EL EMPALME": "El Empalme", "BABAHOYO": "Babahoyo"}
ZONAS = ["Quevedo", "Buena Fe", "El Empalme", "Resto subregión Quevedo", "Babahoyo", "Resto subregión Babahoyo"]
CORTE_PRUEBA, FIN_OCT = pd.Timestamp("2026-09-30"), pd.Timestamp("2026-10-31")


def zona_de(c):
    if c in ZONA_PROPIA:
        return ZONA_PROPIA[c]
    return "Resto subregión Quevedo" if c in SUB_QUEVEDO else "Resto subregión Babahoyo"


def norm_canton(s):
    s = str(s)
    try:
        s = s.encode("latin-1").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        pass
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().upper().strip()
    return re.sub(r"\s+", " ", s)


def fechas(s):
    s = s.astype(str).str.strip().replace({"-": np.nan, "nan": np.nan, "": np.nan})
    iso = pd.to_datetime(s, format="%Y-%m-%d %H:%M:%S", errors="coerce")
    dmy = pd.to_datetime(s, format="%d/%m/%Y %H:%M:%S", errors="coerce")
    return iso.fillna(dmy)


def _leer(nombre):
    df = pd.read_csv(ANON / nombre, sep=";", dtype=str, encoding="utf-8-sig", keep_default_na=False)
    df = df[df.NUMERO_CASO.str.match(r"^\d")]
    t = df.TIPO_CASO.astype(str)
    df["TIPO"] = np.select([t.str.contains("BACKBONE"), t.str.contains("CNICO")], ["BACKBONE", "TECNICO"], "OTRO")
    mapa = {c: norm_canton(c) for c in df.PUNTO_CANTON.unique()}
    df["CANTON"] = df.PUNTO_CANTON.map(mapa)
    return df


@lru_cache(maxsize=None)
def extracto(anio):
    """Filas de un año (2026 unificado hasta el 31-oct). Devuelve todas las filas, sin filtrar universo."""
    if anio < 2026:
        return _leer(f"HOME{anio}_anon.csv")
    h, d, o = _leer("HOME2026_anon.csv"), _leer("DETALLE_2026_ago_sep_anon.csv"), _leer("DETALLE_2026_oct_anon.csv")
    nuevos = set(d.NUMERO_CASO) | set(o.NUMERO_CASO)
    df = pd.concat([h[~h.NUMERO_CASO.isin(nuevos)], d[~d.NUMERO_CASO.isin(set(o.NUMERO_CASO))], o], ignore_index=True)
    return df[fechas(df.FE_APERTURA) <= FIN_OCT + pd.Timedelta(hours=23, minutes=59, seconds=59)]


@lru_cache(maxsize=None)
def casos(anio):
    """Una fila por caso técnico de la sucursal con indicador oficial informado."""
    df = extracto(anio)
    t = df[(df.TIPO == "TECNICO") & df.CANTON.isin(SUCURSAL)].sort_values("FE_APERTURA").drop_duplicates("NUMERO_CASO")
    t = t[t[FLAG].str.strip().isin(["0", "1"])]
    nom = t.ULT_ASIGNADO_NOMBRE.astype(str).str.strip()
    c = pd.DataFrame({
        "caso": t.NUMERO_CASO.values, "canton": t.CANTON.values,
        "zona": t.CANTON.map(zona_de).values, "subregion": t.CANTON.map(SUBREGION).values,
        "ap": fechas(t.FE_APERTURA).values, "ci": fechas(t.FE_CIERRE).values,
        "f_tarea": fechas(t.FECHA_TAREA).values, "f_asig": fechas(t.FE_CREACION_ULT_ASIGNADA_TAREA).values,
        "f_fin": fechas(t.FECHA_FINALIZADA).values, "cumple": (t[FLAG].str.strip() == "1").values,
        "h_oficial": pd.to_numeric(t[THL].str.replace(",", "."), errors="coerce").values,
        "cuadrilla": nom.where(nom.str.startswith("SUC")).values,
        "motivo": t.MOTIVO_FINALIZATAREA.astype(str).values, "estado": t.ESTADO_CASO.values,
    })
    c["base"] = c.cuadrilla.str.extract(r"SUC (\w{3}) ", expand=False)
    c["tipo_cuadrilla"] = c.cuadrilla.str.extract(r"SUC \w{3} (\w{3})", expand=False)
    c["anio"] = anio
    return c


def todos_los_casos():
    return pd.concat([casos(a) for a in (2023, 2024, 2025, 2026)], ignore_index=True)


def series_diarias(hasta=FIN_OCT):
    """Casos técnicos por día de apertura y zona, más el total de la sucursal."""
    c = todos_los_casos()
    rango = pd.date_range("2023-01-01", hasta, freq="D")
    y = c.groupby([c.ap.dt.normalize(), "zona"]).size().unstack(fill_value=0).reindex(rango, fill_value=0)[ZONAS]
    y["Sucursal"] = y.sum(axis=1)
    return y
