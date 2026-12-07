"""anonimizar_extractos.py - Anonimiza los extractos originales de casos: elimina nombres, textos libres, empleados e infraestructura; seudonimiza el punto de servicio con HMAC-SHA256 (clave local, nunca versionada) y redondea coordenadas a 2 decimales.
Parte del proyecto Visor 360 de despacho (TFM, UNIR 2026).
"""
import hashlib
import hmac
import re
import secrets
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW, ANON = ROOT / "data" / "raw", ROOT / "data" / "anon"
ANON.mkdir(parents=True, exist_ok=True)
CLAVE = ANON / "_CLAVE_SEUDONIMO_NO_COMPARTIR.txt"
if not CLAVE.exists():
    CLAVE.write_text(secrets.token_hex(32), encoding="utf-8")
K = CLAVE.read_text(encoding="utf-8").strip().encode()

ELIMINAR = ["NOMBRE_CLI_AFECTADO", "VERSION_INI", "VERSION_FIN", "OBS_ULT_DET_HIS", "ULT_REF_ASIGNADO_NOMBRE",
            "NOMBRES_USUARIO_CIERRE_CASO", "CAJA", "SPLITTER", "OLT"]
FUENTES = [("HOME2023.csv", "csv"), ("HOME2024.csv", "csv"), ("HOME2025.csv", "csv"), ("HOME2026.csv", "csv"),
           ("DETALLE_CASOS_ago_sep_2026.xlsx", "xlsx"), ("DETALLE_CASOS_oct_2026.xlsx", "xlsx")]
SALIDA = {"DETALLE_CASOS_ago_sep_2026.xlsx": "DETALLE_2026_ago_sep_anon.csv",
          "DETALLE_CASOS_oct_2026.xlsx": "DETALLE_2026_oct_anon.csv"}
TEL = re.compile(r"(?<!\d)(?:\+?593|0)\s?9\d[\s-]?\d{3}[\s-]?\d{4}(?!\d)")
MAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")


def a_texto(v):
    if v is None or v is pd.NaT or (isinstance(v, float) and np.isnan(v)):
        return "-"
    if hasattr(v, "strftime"):
        return v.strftime("%Y-%m-%d %H:%M:%S")
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    return str(v)


def seudonimo(x):
    if x in ("-", "", "nan"):
        return "-"
    return "P_" + hmac.new(K, x.encode("utf-8"), hashlib.sha256).hexdigest()[:16]


resumen = []
for nombre, tipo in FUENTES:
    origen = RAW / nombre
    destino = ANON / SALIDA.get(nombre, nombre.replace(".csv", "_anon.csv"))
    if destino.exists():
        sys.exit(f"ABORTADO: {destino.name} ya existe.")
    if tipo == "csv":
        df = pd.read_csv(origen, sep=";", dtype=str, encoding="latin-1", keep_default_na=False)
        df.columns = [c.replace("ï»¿", "").strip() for c in df.columns]
    else:
        df = pd.read_excel(origen, engine="calamine")
        df.columns = [str(c).strip() for c in df.columns]
        df = df.map(a_texto)
    n0 = len(df)
    faltan = [c for c in ELIMINAR + ["LOGIN_PUNTO", "LATITUD", "LONGITUD", "ULT_ASIGNADO_NOMBRE"] if c not in df.columns]
    assert not faltan, f"{nombre}: faltan columnas {faltan}"
    df = df.drop(columns=ELIMINAR)
    df["LOGIN_PUNTO"] = df["LOGIN_PUNTO"].astype(str).map(seudonimo)
    for c in ("LATITUD", "LONGITUD"):
        v = pd.to_numeric(df[c].astype(str).str.replace(",", "."), errors="coerce")
        df[c] = v.round(2).map(lambda x: "-" if pd.isna(x) else f"{x:.2f}")
    asig = df["ULT_ASIGNADO_NOMBRE"].astype(str).str.strip()
    ok = asig.str.startswith("SUC") | asig.isin(["Tecnica Sucursal", "-", ""])
    sustituidos = int((~ok).sum())
    df.loc[~ok, "ULT_ASIGNADO_NOMBRE"] = "ASIGNADO_NO_CUADRILLA"
    # Comprobaciones
    assert len(df) == n0 and not (set(ELIMINAR) & set(df.columns))
    # LOGIN_PUNTO ya es un seudónimo hexadecimal generado aquí; se excluye para evitar falsos positivos del patrón
    texto = df.drop(columns=["LOGIN_PUNTO"]).astype(str)
    tel = int(texto.apply(lambda s: s.str.contains(TEL)).to_numpy().sum())
    mail = int(texto.apply(lambda s: s.str.contains(MAIL)).to_numpy().sum())
    assert tel == 0 and mail == 0, f"{nombre}: quedan {tel} teléfonos y {mail} correos"
    df.to_csv(destino, sep=";", index=False, encoding="utf-8-sig")
    resumen.append({"origen": nombre, "salida": destino.name, "filas": n0, "columnas": df.shape[1],
                    "asignados_no_cuadrilla_sustituidos": sustituidos})
    print(resumen[-1], flush=True)
pd.DataFrame(resumen).to_csv(ANON / "_resumen_anonimizacion.csv", sep=";", index=False, encoding="utf-8-sig")
print("OK: columnas eliminadas", ELIMINAR, "| LOGIN seudonimizado | coordenadas a 2 decimales | sin teléfonos ni correos")
