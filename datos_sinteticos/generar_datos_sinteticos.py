"""
generar_datos_sinteticos.py - Genera extractos SINTÉTICOS con la misma estructura (columnas y formatos) que los extractos
anonimizados usados en el trabajo, para poder ejecutar todos los guiones sin datos reales.

Ningún registro procede de datos reales: las llegadas son un proceso de Poisson con perfiles diario y horario
genéricos; tiempos de asignación, desplazamiento y reparación se sortean de distribuciones simples; los cantones y sus
coordenadas son los públicos de la zona (cabeceras cantonales, redondeadas a 2 decimales). Las cifras que se obtengan
con estos datos NO reproducen las de la memoria.

Uso:  python datos_sinteticos/generar_datos_sinteticos.py [--semilla 7]
Salida: data/anon/*.csv (HOME2023-2026, DETALLE ago-sep y oct 2026, CORPORATIVOS 2025-2026).
"""
import argparse
import secrets
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "anon"
ap = argparse.ArgumentParser()
ap.add_argument("--semilla", type=int, default=7)
rng = np.random.default_rng(ap.parse_args().semilla)
OUT.mkdir(parents=True, exist_ok=True)

# Cantones (cabeceras, coordenadas públicas aproximadas) y peso relativo genérico de la demanda
CANT = {  # cantón: (lat, lon, peso, base de la cuadrilla que lo atiende)
    "QUEVEDO": (-1.03, -79.46, 30, "QVD"), "BUENA FE": (-0.89, -79.49, 10, "BNF"), "EL EMPALME": (-1.04, -79.64, 7, "QVD"),
    "VALENCIA": (-0.95, -79.35, 4, "LMN"), "LA MANA": (-0.94, -79.23, 3, "LMN"), "MOCACHE": (-1.18, -79.50, 2, "QVD"),
    "PICHINCHA": (-1.04, -79.82, 1, "PCH"), "QUINSALOMA": (-1.21, -79.31, 1, "QVD"), "GUARANDA": (-1.59, -79.00, 1, "QVD"),
    "LAS NAVES": (-1.28, -79.31, 1, "QVD"), "PANGUA": (-1.12, -79.17, 1, "LMN"), "MANGA DEL CURA": (-0.83, -79.77, 1, "LCT"),
    "EL CARMEN": (-0.27, -79.46, 2, "LCT"), "BABAHOYO": (-1.80, -79.53, 24, "BBY"), "VINCES": (-1.55, -79.75, 3, "VNC"),
    "VENTANAS": (-1.45, -79.46, 3, "VNC"), "BALZAR": (-1.36, -79.90, 2, "VNC"), "PUEBLOVIEJO": (-1.53, -79.53, 1, "BBY"),
    "URDANETA": (-1.58, -79.40, 1, "BBY"), "ALFREDO BAQUERIZO MORENO (JUJAN)": (-1.92, -79.53, 1, "BBY"),
    "PALENQUE": (-1.43, -79.76, 1, "PAL"), "BABA": (-1.78, -79.67, 1, "BBY"), "PALESTINA": (-1.63, -79.98, 1, "PAL"),
    "CALUMA": (-1.62, -79.26, 1, "BBY"), "COLIMES": (-1.55, -80.01, 1, "PAL"), "MONTALVO": (-1.79, -79.29, 1, "BBY"),
    "ECHEANDIA": (-1.43, -79.28, 1, "BBY")}
CUAD = {"QVD": ["SUC QVD SNL 01", "SUC QVD SNL 02", "SUC QVD SNL 03", "SUC QVD INT 01"],
        "BNF": ["SUC BNF STN 01"], "LMN": ["SUC LMN INT 01"], "PCH": ["SUC PCH INT 01"], "LCT": ["SUC LCT INT 01"],
        "BBY": ["SUC BBY SNL 01", "SUC BBY SNL 02", "SUC BBY INT 01"], "VNC": ["SUC VNC SNL 01"],
        "PAL": ["SUC PAL INT 01"]}
HIP = ["Sin salida a Internet", "Intermitencia en el servicio", "Atenuación de fibra del lado del cliente", "Cambio de ONT en campo",
       "Daño de módulo preconectorizado", "Lentitud en la navegación"]
COLS = ["PUNTO_JURISDICCION", "PUNTO_CANTON", "NUMERO_CASO", "TIPO_CASO", "DIA_LABORABLE_APERTURA_QS", "FE_APERTURA", "FE_CIERRE",
        "TITULO_INI_HIP", "TITULO_FIN_HIP", "LOGIN_PUNTO", "LATITUD", "LONGITUD", "TIPO_MEDIO", "NOMBRE_TAREA", "MOTIVO_FINALIZATAREA",
        "ESTADO_ULT_DET_HIS", "FE_CREACION_ULT_ASIGNADA_TAREA", "ULT_ASIGNADO_NOMBRE", "ESTADO_CASO", "#CASOS", "T. CASO(HH)",
        "%CASOS.24H", "T. CASO Hlab (Lunes a Viernes)", "%CASOS 4 Hlab (Lunes a Viernes)", "T. CASO Hlab (Lunes a Domingo)",
        "%CASOS 4 Hlab (Lunes a Domingo)", "TAREA", "T. TAREA Hlab (Lunes a Viernes)", "%TAREAS 4 Hlab (Lunes a Viernes)",
        "T. TAREA Hlab. ( Lunes a Domingo)", "%TAREAS 4 Hlab (Lunes a Domingo)", "FECHA_TAREA", "FECHA_FINALIZADA",
        "ULT. ESTADO TAREA", "Tiempo IPCCL1", "ES_SOLUCION", "DEPARTAMENTO_CIERRE_CASO"]
PERFIL_H = np.array([.3, .1, .1, .1, .1, .2, .8, 3, 8, 11, 11, 10, 9, 9, 9, 9, 8.5, 7.5, 6, 4.5, 3, 2.5, 1.5, .8])
PERFIL_H = PERFIL_H / PERFIL_H.sum()
nombres, pesos = list(CANT), np.array([v[2] for v in CANT.values()], float)
pesos = pesos / pesos.sum()


def horas_habiles(a, b):
    """Horas entre a y b contando solo 08:00-20:00 de lunes a domingo."""
    if pd.isna(b) or b <= a:
        return 0.0
    t, h = a, 0.0
    while t.normalize() <= b.normalize():
        ini, fin = t.normalize() + pd.Timedelta(hours=8), t.normalize() + pd.Timedelta(hours=20)
        h += max(0.0, (min(fin, b) - max(ini, a)).total_seconds() / 3600)
        t = t.normalize() + pd.Timedelta(days=1)
    return h


def dmy(t):
    return "-" if pd.isna(t) else t.strftime("%d/%m/%Y %H:%M:%S")


def iso(t):
    return "-" if pd.isna(t) else t.strftime("%Y-%m-%d %H:%M:%S")


def generar(desde, hasta, n_dia, sufijo_caso="B", formato_asig=dmy):
    filas = []
    for dia in pd.date_range(desde, hasta, freq="D"):
        lam = n_dia * (1.1 if dia.dayofweek == 0 else 0.85 if dia.dayofweek == 6 else 1.0)
        n = rng.poisson(lam)
        horas = rng.choice(24, size=n, p=PERFIL_H)
        cants = rng.choice(len(nombres), size=n, p=pesos)
        for k in range(n):
            c = nombres[cants[k]]
            lat, lon, _, base = CANT[c]
            apt = dia + pd.Timedelta(hours=int(horas[k]), minutes=int(rng.integers(0, 60)), seconds=int(rng.integers(0, 60)))
            tarea = apt + pd.Timedelta(minutes=float(rng.exponential(4)))
            asig = tarea + pd.Timedelta(minutes=float(rng.exponential(35)))
            if asig.hour < 8:
                asig = asig.normalize() + pd.Timedelta(hours=7, minutes=30 + int(rng.integers(0, 60)))
            sin_visita = rng.random() < 0.12
            cuad = rng.choice(CUAD[base]) if not sin_visita or rng.random() < 0.5 else "Tecnica Sucursal"
            if sin_visita:
                fin = pd.NaT
                cierre = asig + pd.Timedelta(hours=float(rng.gamma(1.5, 1.5)))
            else:
                fin = asig + pd.Timedelta(hours=float(rng.lognormal(np.log(1.2), 0.5)) + float(rng.uniform(0.1, 0.8)))
                if fin.hour >= 21:
                    fin = fin.normalize() + pd.Timedelta(days=1, hours=9, minutes=int(rng.integers(0, 120)))
                cierre = fin + pd.Timedelta(minutes=float(rng.exponential(8)))
            hh = horas_habiles(apt, cierre)
            num = f"{dia:%Y%m%d}-{k + 1:04d}{sufijo_caso}"
            f = dict.fromkeys(COLS, "-")
            f.update({"PUNTO_JURISDICCION": f"AG{c}", "PUNTO_CANTON": c, "NUMERO_CASO": num, "TIPO_CASO": "CASO TÉCNICO",
                      "DIA_LABORABLE_APERTURA_QS": "1" if apt.dayofweek < 5 else "0", "FE_APERTURA": iso(apt), "FE_CIERRE": iso(cierre),
                      "TITULO_INI_HIP": str(rng.choice(HIP)), "TITULO_FIN_HIP": "CANCELACIÓN DE VISITA" if sin_visita else str(rng.choice(HIP)),
                      "LOGIN_PUNTO": "P_" + secrets.token_hex(8), "LATITUD": f"{lat + rng.normal(0, .015):.2f}",
                      "LONGITUD": f"{lon + rng.normal(0, .015):.2f}", "TIPO_MEDIO": "Fibra Optica", "NOMBRE_TAREA": "Revisión de servicio",
                      "MOTIVO_FINALIZATAREA": ("Asignar recurso" if rng.random() < .65 else "Sin Motivo") if sin_visita else "Daño ONT",
                      "ESTADO_ULT_DET_HIS": "Cancelada" if sin_visita else "Finalizada", "FE_CREACION_ULT_ASIGNADA_TAREA": formato_asig(asig),
                      "ULT_ASIGNADO_NOMBRE": cuad, "ESTADO_CASO": "Cerrado", "#CASOS": "1", "T. CASO(HH)": f"{(cierre - apt).total_seconds() / 3600:.6f}",
                      "T. CASO Hlab (Lunes a Domingo)": f"{hh:.6f}", "%CASOS 4 Hlab (Lunes a Domingo)": "1" if hh <= 4 else "0",
                      "TAREA": str(int(rng.integers(1e8, 2e8))), "FECHA_TAREA": iso(tarea), "FECHA_FINALIZADA": formato_asig(fin),
                      "ULT. ESTADO TAREA": "Cancelada" if sin_visita else "Finalizada", "ES_SOLUCION": "N" if sin_visita else "S",
                      "DEPARTAMENTO_CIERRE_CASO": "TECNICA SUCURSAL"})
            filas.append(f)
        if rng.random() < 0.15:  # caso backbone: una fila por cliente afectado
            c = nombres[rng.choice(len(nombres), p=pesos)]
            apt = dia + pd.Timedelta(hours=int(rng.integers(0, 24)))
            num = f"{dia:%Y%m%d}-9{int(rng.integers(0, 999)):03d}{sufijo_caso}"
            for _ in range(int(rng.integers(5, 60))):
                f = dict.fromkeys(COLS, "-")
                f.update({"PUNTO_JURISDICCION": f"AG{c}", "PUNTO_CANTON": c, "NUMERO_CASO": num, "TIPO_CASO": "CASO BACKBONE",
                          "FE_APERTURA": iso(apt), "FE_CIERRE": iso(apt + pd.Timedelta(hours=6)), "LOGIN_PUNTO": "P_" + secrets.token_hex(8),
                          "ESTADO_CASO": "Cerrado", "ULT_ASIGNADO_NOMBRE": "SUC QVD INT 01", "#CASOS": "0"})
                filas.append(f)
    return pd.DataFrame(filas, columns=COLS)


def guardar(df, nombre):
    df.to_csv(OUT / nombre, sep=";", index=False, encoding="utf-8-sig")
    print(nombre, len(df), "filas")


guardar(generar("2023-01-01", "2023-12-31", 42), "HOME2023_anon.csv")
guardar(generar("2024-01-01", "2024-12-31", 40), "HOME2024_anon.csv")
guardar(generar("2025-01-01", "2025-12-31", 33), "HOME2025_anon.csv")
guardar(generar("2026-01-01", "2026-08-18", 36), "HOME2026_anon.csv")
guardar(generar("2026-08-01", "2026-09-30", 37, "C", iso), "DETALLE_2026_ago_sep_anon.csv")
guardar(generar("2026-10-01", "2026-10-31", 45, "D", iso), "DETALLE_2026_oct_anon.csv")

# Casos corporativos sintéticos (solo estructura y campos que usa el análisis)
filas = []
for dia in pd.date_range("2025-01-01", "2026-10-31", freq="D"):
    for k in range(rng.poisson(4)):
        c = nombres[rng.choice(len(nombres), p=pesos)]
        apt = dia + pd.Timedelta(hours=int(rng.integers(7, 20)), minutes=int(rng.integers(0, 60)))
        dur = float(rng.gamma(2, 1.4))
        cuad = rng.choice(CUAD[CANT[c][3]])
        filas.append({"NUMERO_CASO": f"{dia:%Y%m%d}-{k + 1:04d}", "ASIGNADO CASO": "IPCCL1", "ESTADO_CASO": "Cerrado", "TIPO_CASO": "CASO TÉCNICO",
                      "FE_APERTURA": iso(apt), "FE_CIERRE": iso(apt + pd.Timedelta(hours=dur)), "TIPO_NOTIFICACION": "Interno",
                      "TIPO_AFECTACION": "CAIDA", "TITULO_INI_HIP": "Indisponibilidad del servicio", "TITULO_FIN_HIP": "Problema Fisico",
                      "DEPARTAMENTO_CREA_CASO": "IPCCL1", "DEPARTAMENTO_CIERRE_CASO": "Tecnica Sucursal", "NOMBRE_TIPO_MEDIO": "Fibra Optica",
                      "T. CASO(HH)": f"{dur:.6f}", "PROM.T.CASO": "-", "PROM. T.INCIDENCIA": "-", "PROM. T.CLIENTE": "-", "PROM. T.EMPRESA": "-",
                      "ES_ECUCERT": "NO_ECUCERT", "DEPARTAMENTOS ASIGNADOS  CASO": "IPCCL1", "#CASOS.ALL": "1", "CUADRILLAS": cuad,
                      "RECORRIDO": f"IPCCL1 | Tecnica Sucursal | {cuad}", "CIUDAD": c.title(), "CANTON": c})
guardar(pd.DataFrame(filas), "CORPORATIVOS_2025_2026_anon_v03.csv")
