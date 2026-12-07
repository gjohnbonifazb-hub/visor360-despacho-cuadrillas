"""calibracion_despacho.py - Calibra en enero-julio la regla de despacho actual alternativa «cola por cuadrilla con redistribución» frente al SLA mensual real (mismo motor que el simulador).
Parte del proyecto Visor 360 de despacho (TFM, UNIR 2026).
"""
import heapq
import math
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / '02_capa_de_datos'))
import capa_datos as D  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUTS = ROOT / "analysis" / "outputs"
OUT = OUTS / "calibracion_despacho"
if OUT.exists():
    sys.exit(f"ABORTADO: {OUT} ya existe.")
(OUT / "fig").mkdir(parents=True)

BASE_CANTON = {"QVD": "QUEVEDO", "BNF": "BUENA FE", "BBY": "BABAHOYO", "VNC": "VINCES", "PAL": "PALESTINA",
               "LMN": "LA MANA", "PCH": "PICHINCHA", "VNT": "VENTANAS", "VTN": "VENTANAS", "EMP": "EL EMPALME",
               "LCT": "EL CARMEN"}
SOPORTE = {"SNL", "STN"}
CADUCA = pd.Timedelta(hours=24)
INI, FIN = pd.Timestamp("2026-01-01"), pd.Timestamp("2026-10-31 23:59:59")
H = pd.Timedelta(hours=1)

# ---------------------------------------------------------------- datos
MIN = pd.read_csv(OUTS / "tiempos_de_viaje" / "minutos_entre_cantones.csv", sep=";", decimal=",", index_col=0, encoding="utf-8-sig")
c = D.casos(2026)
c = c[(c.ap >= INI) & (c.ap <= FIN)].copy().reset_index(drop=True)
c["base_canton"] = c.base.map(BASE_CANTON)
_ex = D.extracto(2026)
_ex = _ex[_ex.TIPO == "TECNICO"].sort_values("FE_APERTURA").drop_duplicates("NUMERO_CASO").set_index("NUMERO_CASO")


def _fix(s):
    try:
        return s.encode("latin-1").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return s


c["hip_final"] = c.caso.map(_ex.TITULO_FIN_HIP).fillna("").map(_fix)
NO_CONTROLABLE = r"(?i)no contactado|no desea la vt|no diferido|solicita traslado|duplicado|mal aperturado|operativo sin intervenci|operativo confirmado|falta de pago|visita solicitada"
c["no_controlable"] = c.hip_final.str.contains(NO_CONTROLABLE)
c["despachado"] = c.cuadrilla.notna() & c.f_fin.notna() & c.base_canton.notna() & ~c.no_controlable
c["sub_sim"] = c.base_canton.map(D.SUBREGION)


def viaje_h(a, b):
    if a in MIN.index and b in MIN.columns:
        return float(MIN.loc[a, b]) / 60.0
    return 1.0


def limite_sla(ap):
    """Instante en que se agotan 4 h hábiles (08:00-20:00, todos los días) desde la apertura."""
    d = ap.normalize()
    t = max(ap, d + 8 * H)
    if t >= d + 20 * H:
        t = d + pd.Timedelta(days=1) + 8 * H
    resto = 4.0
    while True:
        fin_dia = t.normalize() + 20 * H
        disp = (fin_dia - t) / H
        if resto <= disp:
            return t + resto * H
        resto -= disp
        t = t.normalize() + pd.Timedelta(days=1) + 8 * H


c["limite"] = [limite_sla(a) for a in c.ap]

# Tiempo en sitio por tipo de cuadrilla y demora de cierre (distribuciones empíricas)
x = c.dropna(subset=["f_fin", "cuadrilla"]).copy()
x["dia_f"] = x.f_fin.dt.normalize()
x = x.sort_values(["cuadrilla", "f_fin"])
x["gap_h"] = x.groupby(["cuadrilla", "dia_f"]).f_fin.diff() / H
x["prev"] = x.groupby(["cuadrilla", "dia_f"]).canton.shift(1)
x = x[x.gap_h.notna() & (x.gap_h > 0) & (x.gap_h < 6)].copy()
x["sitio_h"] = [max(0.1, g - viaje_h(p, k)) for g, p, k in zip(x.gap_h, x.prev, x.canton)]
x["tipo_g"] = np.where(x.tipo_cuadrilla.isin(["SNL", "STN", "INT"]), x.tipo_cuadrilla, "OTRO")
SITIO = {t: g.sitio_h.values for t, g in x.groupby("tipo_g")}
DUR_TIPICA = float(np.median(SITIO["SNL"]))


def _coordinacion(anio):
    """Minutos entre creación de la tarea y asignación, con la cuadrilla ya libre y en horario hábil (igual que
    demora_coordinacion)."""
    k = D.casos(anio)
    k = k[k.ap <= "2026-10-31 23:59:59"].dropna(subset=["cuadrilla", "f_fin", "f_tarea", "f_asig"]).sort_values(["cuadrilla", "f_fin"])
    ant = k.groupby(["cuadrilla", k.f_fin.dt.normalize()]).f_fin.shift(1)
    libre = ant.isna() | (ant <= k.f_tarea)
    hora = k.f_tarea.dt.hour
    m = (k.f_asig - k.f_tarea) / pd.Timedelta(minutes=1)
    m = m[libre & (hora >= 8) & (hora < 20) & (m >= 0) & (m < 24 * 60)]
    return m.to_numpy()


COORD = {2025: _coordinacion(2025), 2026: _coordinacion(2026)}
print("Demora de coordinación medida (min): mediana 2025", round(float(np.median(COORD[2025])), 1), "| 2026",
      round(float(np.median(COORD[2026])), 1), flush=True)
y_ = c.dropna(subset=["f_fin", "ci"])
CIERRE = ((y_.ci - y_.f_fin) / H).clip(lower=0, upper=24).values

# Plantilla diaria observada
r = c.dropna(subset=["f_fin", "cuadrilla", "base_canton"]).copy()
r["dia"] = r.f_fin.dt.normalize()
pl = r.groupby(["dia", "cuadrilla"]).agg(tipo=("tipo_cuadrilla", "first"), base=("base_canton", "first"),
                                         primera=("f_fin", "min"), atendidos=("caso", "size")).reset_index()
ult = r.groupby(["dia", "cuadrilla"]).f_fin.max().reset_index(name="ultima")
pl = pl.merge(ult, on=["dia", "cuadrilla"])
pl["subregion"] = pl.base.map(D.SUBREGION)
pl["h_ult"] = pl.ultima.dt.hour + pl.ultima.dt.minute / 60
pl["turno"] = "M"
CUPO_TARDE = {"Subregión Quevedo": 2, "Subregión Babahoyo": 1}
_tarde = []
for (_d, _s), _g in pl[pl.tipo == "SNL"].sort_values("h_ult", ascending=False).groupby(["dia", "subregion"]):
    _tarde += list(_g.index[: CUPO_TARDE.get(_s, 0)])
pl.loc[_tarde, "turno"] = "T"
pl["subregion"] = pl.base.map(D.SUBREGION)
PLANTILLA = {d: g.to_dict("records") for d, g in pl.groupby("dia")}
print(f"Casos: {len(c)} | cuadrilla-día: {len(pl)} | tipos en sitio: { {k: len(v) for k, v in SITIO.items()} }", flush=True)

# ---------------------------------------------------------------- insumos de la regla de capacidad
P = pd.read_csv(OUTS / "pronostico_demanda" / "predicciones_diarias.csv", sep=";", decimal=",", encoding="utf-8-sig",
                parse_dates=["dia"])
FUENTE_PRON = {"P1": ("R3 Media mismo día (4 semanas)", "pred"), "P2": ("TFM TimesFM 2.5", "pred"),
               "P3": ("TFM TimesFM 2.5", "q90_cal"), "PO": ("TFM TimesFM 2.5", "real")}
PRON = {}
for pol, (mod, col) in FUENTE_PRON.items():
    q = P[P.modelo == mod].pivot(index="dia", columns="serie", values=col)
    PRON[pol] = q
hist = pd.concat([D.casos(a) for a in (2023, 2024, 2025)])
hist["h"] = hist.ap.dt.hour + hist.ap.dt.minute / 60
hist["dow"] = hist.ap.dt.dayofweek


def cuota(h0, h1):
    """Fracción histórica (2023-2025) de las llegadas diarias que entran entre h0 y h1, por zona y día de la semana."""
    tot = hist.groupby(["zona", "dow"]).size()
    ven = hist[(hist.h >= h0) & (hist.h < h1)].groupby(["zona", "dow"]).size()
    return (ven / tot).fillna(0).to_dict()


CUOTA = {"M": cuota(7.5, 12.0), "T": cuota(11.0, 15.5)}
REPRESENTANTE = {z: hist[hist.zona == z].canton.value_counts().index[0] for z in D.ZONAS}
MU = 4.5 / (float(np.mean(SITIO["SNL"])) + 0.35)  # casos que una cuadrilla de soporte resuelve en 4,5 h
print("Representantes:", REPRESENTANTE, "| mu (casos/cuadrilla en 4,5 h):", round(MU, 2), flush=True)


# ---------------------------------------------------------------- motor
def simular(sub, politica, lat_h=0.5, esc_sitio=1.0, esc_viaje=1.0, semilla=1, edd=None, ventana=(INI, FIN), arranque_h=0.0, extra=None, adicionales=None, refuerzos=None, quitar_snl=0, quitar=None, despacho="fifo", flota=None, coord=None, pres_adicionales=1.0, lote_min=None):
    """Devuelve un DataFrame por caso con fin, cierre y cumplimiento simulados, y el número de traslados."""
    rng = np.random.default_rng(semilla)
    extra = extra or {}
    usa_edd = (politica != "P0") if edd is None else edd
    cs = c[c.despachado & (c.sub_sim == sub) & (c.ap >= ventana[0]) & (c.ap <= ventana[1])].sort_values("ap")
    info = {i: (ap, cn, zn, lim) for i, ap, cn, zn, lim in zip(cs.index, cs.ap, cs.canton, cs.zona, cs.limite)}
    _dem = rng.choice(coord, size=len(cs)) if coord is not None else np.zeros(len(cs))
    visible = {i: ap + pd.Timedelta(minutes=float(m)) for i, ap, m in zip(cs.index, cs.ap, _dem)}
    _vis = pd.Series(visible).reindex(cs.index)
    por_dia = {d: list(g.index) for d, g in cs.groupby(_vis.dt.normalize())}
    cola, res, traslados = [], {}, 0
    zonas_sub = [z for z in D.ZONAS if (D.SUB_QUEVEDO if sub == "Subregión Quevedo" else D.SUB_BABAHOYO).count(REPRESENTANTE[z])]
    for d in pd.date_range(ventana[0].normalize(), ventana[1].normalize()):
        ev, cid = [], 0
        for i in por_dia.get(d, []):
            heapq.heappush(ev, (visible[i], 1, "llegada", i))
        cuads = []
        _dia = [k for k in PLANTILLA.get(d, []) if k["subregion"] == sub]
        if flota is not None:
            _rng_d = np.random.default_rng([semilla, d.dayofyear, 7])
            _pres = [k for k in flota.get(sub, []) if (k["tipo"] in ("SNL", "INT") or d.dayofweek < 5) and _rng_d.random() < k["presencia"]]
            _snl = sorted([k for k in _pres if k["tipo"] == "SNL" and not k.get("fijo")], key=lambda k: k["cuadrilla"])
            _cupo = CUPO_TARDE.get(sub, 0)
            _rot = (_snl[d.dayofyear % len(_snl):] + _snl[: d.dayofyear % len(_snl)]) if _snl else []
            _t = {k["cuadrilla"] for k in _rot[:_cupo]}
            _dia = [k for k in _dia if k["tipo"] not in SOPORTE] + \
                   [k if k.get("fijo") else dict(k, turno=("T" if k["cuadrilla"] in _t else "M")) for k in _pres]
        if quitar_snl:
            _snl = sorted([k for k in _dia if k["tipo"] == "SNL"], key=lambda k: k["atendidos"])[:quitar_snl]
            _dia = [k for k in _dia if k not in _snl]
        if quitar:
            _rq = np.random.default_rng([semilla, d.dayofyear, 13, 1 if sub == "Subregión Quevedo" else 2])
            for _tq, _nq in quitar.items():
                _cand = sorted([k for k in _dia if (k["tipo"] in SOPORTE if _tq == "SOP" else k["tipo"] == _tq)], key=lambda k: k["cuadrilla"])
                if _cand:
                    _sel = set(_rq.choice(len(_cand), size=min(_nq, len(_cand)), replace=False).tolist())
                    _fuera = [k["cuadrilla"] for i_, k in enumerate(_cand) if i_ in _sel]
                    _perd = sum(k["atendidos"] for k in _dia if k["cuadrilla"] in _fuera)
                    _dia = [dict(k) for k in _dia if k["cuadrilla"] not in _fuera]
                    _rec = [k for k in _dia if k["tipo"] in SOPORTE] or _dia
                    for _u in range(int(_perd)):
                        if _rec:
                            _rec[_u % len(_rec)]["atendidos"] += 1
        for k in _dia:
            ini = d + (7.5 * H if k["turno"] == "M" else 11 * H) + arranque_h * H
            fin = d + (17 * H if k["turno"] == "M" else 22 * H)
            cuads.append({"j": len(cuads), "loc": k["base"], "ini": ini, "fin": fin, "turno": k["turno"], "n": 0, "libre": False, "nombre": k["cuadrilla"], "cola": [],
                          "cap": k["atendidos"] + extra.get(k["tipo"], 0),
                          "tipo": k["tipo"] if k["tipo"] in ("SNL", "STN", "INT") else "OTRO"})
        _rng_a = np.random.default_rng([semilla, d.dayofyear, 11])
        for _a in (adicionales or []) + (refuerzos or {}).get(d, []):
            s_a, tipo_a, base_a, cap_a = _a[:4]
            turno_a = _a[4] if len(_a) > 4 else "M"
            if s_a == sub and (len(_a) <= 4 or _rng_a.random() < pres_adicionales) and not (tipo_a == "STN" and d.dayofweek >= 5):
                ini_a = d + ((7.5 if turno_a == "M" else 11.0) + arranque_h) * H
                cuads.append({"j": len(cuads), "loc": base_a, "ini": ini_a, "fin": d + (17 if turno_a == "M" else 22) * H, "turno": turno_a, "n": 0,
                              "libre": False, "cap": cap_a, "tipo": tipo_a, "cola": [],
                              "nombre": _a[5] if len(_a) > 5 else f"APOYO {tipo_a} {base_a}"})
        for turno, hora in (("M", 7.5), ("T", 11.0)):
            heapq.heappush(ev, (d + (hora + arranque_h) * H, 0, "decision", turno))
        if lote_min:
            for _k in range(int((22.0 - 7.5) * 60 // lote_min) + 1):
                heapq.heappush(ev, (d + 7.5 * H + pd.Timedelta(minutes=_k * lote_min), 3, "revision", None))

        def iniciar(q, i, ahora):
            inicio = ahora + (lat_h + viaje_h(q["loc"], info[i][1]) * esc_viaje) * H
            fin_c = inicio + float(rng.choice(SITIO[q["tipo"]])) * esc_sitio * H
            res[i] = (inicio, fin_c, fin_c + float(rng.choice(CIERRE)) * H, q["nombre"])
            q.update(loc=info[i][1], libre=False, n=q["n"] + 1)
            heapq.heappush(ev, (fin_c, 2, "libre", q["j"]))

        def asignar_cola(ahora):
            """Cola por cuadrilla: el caso se carga a la cuadrilla en turno más cercana con cupo, aunque esté ocupada."""
            for q in cuads:
                q["cola"] = [j for j in q["cola"] if ahora - info[j][0] <= CADUCA]
                if q["cola"] and ahora >= q["fin"]:
                    cola.extend(q["cola"])
                    q["cola"] = []
            act = [q for q in cuads if q["ini"] <= ahora < q["fin"]]
            for i in sorted(cola, key=lambda j: info[j][0]):
                cand = [q for q in act if q["n"] + len(q["cola"]) < q["cap"]]
                if not cand:
                    break
                q = min(cand, key=lambda w: viaje_h(w["loc"], info[i][1]))
                q["cola"].append(i)
                cola.remove(i)
            if despacho == "cola_robo":
                for q in act:
                    if q["libre"] and not q["cola"] and q["n"] < q["cap"]:
                        otros = [(w, j) for w in act if w is not q for j in w["cola"]]
                        if otros:
                            w, j = min(otros, key=lambda p: (viaje_h(q["loc"], info[p[1]][1]), info[p[1]][0]))
                            w["cola"].remove(j)
                            q["cola"].append(j)
            for q in act:
                if q["libre"] and q["cola"]:
                    iniciar(q, q["cola"].pop(0), ahora)

        def asignar(ahora):
            for _j in [j for j in cola if ahora - info[j][0] > CADUCA]:
                cola.remove(_j)
            if despacho in ("cola_cuadrilla", "cola_robo"):
                return asignar_cola(ahora)
            while cola:
                libres = [q for q in cuads if q["libre"] and q["n"] < q["cap"] and q["ini"] <= ahora < q["fin"]]
                if not libres:
                    return
                if despacho == "salvable":
                    def _clave(j):
                        qq = min(libres, key=lambda w: viaje_h(w["loc"], info[j][1]))
                        vj = viaje_h(qq["loc"], info[j][1]) * esc_viaje
                        lat_esp = lat_h
                        holg = (info[j][3] - (ahora + (lat_esp + vj + DUR_TIPICA * esc_sitio) * H)) / H
                        return (0, holg) if holg >= 0 else (1, vj)
                    i = min(cola, key=_clave)
                    q = min(libres, key=lambda w: viaje_h(w["loc"], info[i][1]))
                elif despacho == "cercano":
                    q = libres[0]
                    urg = [j for j in cola if (info[j][3] - ahora) < H]
                    i = min(urg, key=lambda j: info[j][3]) if urg else \
                        min(cola, key=lambda j: (viaje_h(q["loc"], info[j][1]), info[j][0]))
                    q = min(libres, key=lambda w: viaje_h(w["loc"], info[i][1]))
                elif despacho == "zona":
                    cnt = {}
                    for j in cola:
                        cnt[info[j][2]] = cnt.get(info[j][2], 0) + 1
                    zmax = max(cnt, key=cnt.get)
                    i = min((j for j in cola if info[j][2] == zmax), key=lambda j: info[j][0])
                    q = min(libres, key=lambda w: viaje_h(w["loc"], info[i][1]))
                else:
                    i = min(cola, key=lambda j: info[j][3]) if usa_edd else cola[0]
                    q = min(libres, key=lambda w: viaje_h(w["loc"], info[i][1]))
                cola.remove(i)
                lat_i = lat_h
                inicio = ahora + (lat_i + viaje_h(q["loc"], info[i][1]) * esc_viaje) * H
                fin_c = inicio + float(rng.choice(SITIO[q["tipo"]])) * esc_sitio * H
                res[i] = (inicio, fin_c, fin_c + float(rng.choice(CIERRE)) * H, q["nombre"])
                q.update(loc=info[i][1], libre=False, n=q["n"] + 1)
                heapq.heappush(ev, (fin_c, 2, "libre", q["j"]))

        while ev:
            ahora, _, tipo, x_ = heapq.heappop(ev)
            if tipo == "llegada":
                cola.append(x_)
            elif tipo == "libre":
                cuads[x_]["libre"] = True
            elif tipo == "decision":
                del_turno = [j for j, q in enumerate(cuads) if q["turno"] == x_]
                movidas = set()
                if politica in FUENTE_PRON and del_turno:
                    soporte = [j for j in del_turno if cuads[j]["tipo"] in SOPORTE]
                    carga = {}
                    for z in zonas_sub:
                        pend = sum(1.5 if (info[i][3] - ahora) < 2 * H else 1.0 for i in cola if info[i][2] == z)
                        f = PRON[politica].at[d, z] if d in PRON[politica].index else 0.0
                        carga[z] = pend + float(f) * CUOTA[x_].get((z, d.dayofweek), 0.0)
                    nec = {z: math.ceil(carga[z] / MU) for z in zonas_sub}
                    pos = {j: D.zona_de(cuads[j]["loc"]) for j in soporte}
                    while True:
                        cnt = {z: sum(1 for j in soporte if pos[j] == z) for z in zonas_sub}
                        deficit = {z: nec[z] - cnt[z] for z in zonas_sub if nec[z] - cnt[z] > 0}
                        sobra = [j for j in soporte if cnt.get(pos[j], 0) > nec.get(pos[j], 0) and j not in movidas]
                        if not deficit or not sobra:
                            break
                        z = max(deficit, key=deficit.get)
                        j = min(sobra, key=lambda w: viaje_h(cuads[w]["loc"], REPRESENTANTE[z]))
                        t_v = viaje_h(cuads[j]["loc"], REPRESENTANTE[z]) * esc_viaje
                        cuads[j].update(loc=REPRESENTANTE[z])
                        pos[j] = z
                        movidas.add(j)
                        heapq.heappush(ev, (ahora + t_v * H, 2, "libre", j))
                        traslados += 1
                for j in del_turno:
                    if j not in movidas:
                        cuads[j]["libre"] = True
            if not lote_min or tipo in ("revision", "decision"):
                asignar(ahora)
    out = cs[["ap", "zona", "limite", "cumple"]].copy()
    out["inicio"] = [res[i][0] if i in res else pd.NaT for i in out.index]
    out["cierre_sim"] = [res[i][2] if i in res else pd.NaT for i in out.index]
    out["cuadrilla_sim"] = [res[i][3] if i in res else None for i in out.index]
    out["cumple_sim"] = out.cierre_sim.notna() & (out.cierre_sim <= out.limite)
    out["espera_h"] = (out.inicio - out.ap) / H
    return out, traslados


# ---------------------------------------------------------------- ejecución
SUBS = ["Subregión Quevedo", "Subregión Babahoyo"]
CAL = (pd.Timestamp("2026-01-01"), pd.Timestamp("2026-06-30 23:59:59"))


def correr(politica, semilla=1, **kw):
    partes, tras = [], 0
    for s in SUBS:
        o, t = simular(s, politica, semilla=semilla, **kw)
        partes.append(o)
        tras += t
    o = pd.concat(partes)
    v = kw.get("ventana", (INI, FIN))
    nd = c[~c.despachado & (c.ap >= v[0]) & (c.ap <= v[1])][["ap", "zona", "limite", "cumple"]].copy()
    nd["inicio"], nd["cierre_sim"], nd["cumple_sim"], nd["espera_h"], nd["cuadrilla_sim"] = pd.NaT, pd.NaT, nd.cumple, np.nan, None
    o = pd.concat([o.assign(despachado=True), nd.assign(despachado=False)])
    o["subregion"] = c.loc[o.index, "subregion"]
    return o, tras


def mensual(o):
    m = o.groupby(o.ap.dt.to_period("M")).agg(real=("cumple", "mean"), sim=("cumple_sim", "mean"))
    return m * 100


# 1. Parámetros congelados al 31-jul (una versión anterior) y regla causal de cuadrilla de apoyo (igual que v15-v17)
PC = pd.read_csv(ROOT / "config" / "parametros_congelados.csv", sep=";", index_col=0, encoding="utf-8-sig").iloc[:, 0]
EXTRA = {"SNL": int(float(PC["margen"])), "STN": int(float(PC["margen"]))}
BASE = dict(lat_h=0.0, esc_sitio=float(PC["esc_sitio"]), arranque_h=float(PC["arranque_h"]), extra=EXTRA)
CAP_NUEVA = int(float(PC["cap_cuadrilla_nueva"]))
PRES = float(PC["presencia_nueva"])
PRUEBA = (pd.Timestamp("2026-08-01"), pd.Timestamp("2026-10-31 23:59:59"))
PZ = PRON["P3"]
ZQ = [z for z in D.ZONAS if REPRESENTANTE[z] in D.SUB_QUEVEDO]
ZB = [z for z in D.ZONAS if REPRESENTANTE[z] in D.SUB_BABAHOYO]
DIAS = pd.date_range(INI.normalize(), FIN.normalize())


def plan_apoyo(cap=5):
    plan = {}
    for sub, zs in (("Subregión Quevedo", ZQ), ("Subregión Babahoyo", ZB)):
        s = PZ[zs].sum(axis=1).sort_index()
        activa = s > s.shift(1).rolling(28, min_periods=14).quantile(0.75)
        for d in DIAS:
            if d in activa.index and bool(activa[d]):
                plan.setdefault(d, []).append((sub, "INT", REPRESENTANTE[PZ.loc[d, zs].idxmax()], cap))
    return plan


SIN = dict(coord=COORD[2026])                                      # despacho actual (demora medida 2026)
CON = dict(despacho="salvable", lote_min=30, apoyo=True)          # sistema: revisión cada 30 min + salvable + apoyo
print("Parámetros congelados:", BASE, "| cuadrilla nueva:", CAP_NUEVA, "casos/día, presencia", round(PRES, 3), flush=True)


def kw_de(e, sem, mas=None, quitar=None):
    kw = dict(BASE, coord=e.get("coord"), despacho=e.get("despacho", "fifo"), lote_min=e.get("lote_min"), quitar=quitar)
    if e.get("apoyo"):
        kw["refuerzos"] = plan_apoyo()
    if mas:
        kw["adicionales"], kw["pres_adicionales"] = mas, PRES
    return kw



# 2. Calibración enero-julio de la variante «cola_robo»
CALV = (pd.Timestamp("2026-01-01"), pd.Timestamp("2026-07-31 23:59:59"))
cal = []
for esc in (0.8, 0.9, 1.0):
    for mg in (1, 2):
        err, ses = [], []
        for sem in (1, 2):
            kw = dict(BASE, esc_sitio=esc, extra={"SNL": mg, "STN": mg}, coord=COORD[2026], despacho="cola_robo", ventana=CALV)
            o, _ = correr("P0", semilla=sem, **kw)
            m = mensual(o)
            err.append(float((m.real - m.sim).abs().mean()))
            ses.append(float((m.sim - m.real).mean()))
        cal.append({"despacho": "cola_robo", "esc_sitio": esc, "margen": mg, "MAE_mensual_pp": round(float(np.mean(err)), 3), "sesgo_pp": round(float(np.mean(ses)), 3)})
        print("calibración:", cal[-1], flush=True)
pd.DataFrame(cal).to_csv(OUT / "calibracion_cola_robo_ene_jul.csv", index=False, sep=";", decimal=",", encoding="utf-8-sig")
print("OK ->", OUT)
