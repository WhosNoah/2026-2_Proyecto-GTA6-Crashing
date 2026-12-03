# -- coding: utf-8 --
"""
Proyecto 2 - Matemáticas Discretas / Investigación de Operaciones
Planeación y optimización del lanzamiento global de GTA VI (CPM + Crashing)
Autores: Andru Rafael Ochoa Villa, Alejandro Rangel
Modelo: Grafo dirigido acíclico G = (V, E) con 18 nodos (A..R).
Programación lineal entera mixta (MILP) resuelta con scipy.optimize.milp (HiGHS).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import networkx as nx
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

BASE_DIR = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Actividad:
    nodo: str
    nombre: str
    predecesoras: Tuple[str, ...]
    tn: int        # Tiempo normal (semanas)
    tq: int        # Tiempo de quiebre (semanas)
    cn: float      # Costo normal ($k USD)
    cq: float      # Costo de quiebre ($k USD)

    @property
    def max_red(self) -> int:
        return self.tn - self.tq

    @property
    def pendiente(self) -> float:
        return (self.cq - self.cn) / self.max_red if self.max_red > 0 else 0.0


# ---------------------------------------------------------------------------
# 1. DATOS DEL PROYECTO (18 actividades, 22 arcos de precedencia)
# ---------------------------------------------------------------------------
ACTIVIDADES: List[Actividad] = [
    Actividad("A", "Precios oficiales ($79.99 / $99.99 / upgrade $20)", (), 2, 1, 150, 240),
    Actividad("B", "Clasificación por edad (ESRB, PEGI, CERO)", ("A",), 4, 2, 200, 340),
    Actividad("C", "Apertura de preórdenes digitales y físicas", ("A",), 3, 2, 180, 260),
    Actividad("D", "Certificación Gold Master (Sony y Microsoft)", ("B",), 8, 5, 600, 900),
    Actividad("E", "Acuerdos mayoristas con retailers", ("C",), 5, 3, 350, 490),
    Actividad("F", "Impresión de cajas code-in-box (sin disco)", ("D",), 6, 4, 800, 1100),
    Actividad("G", "Pósters A3 y folletos Ultimate Upgrade", ("D",), 7, 4, 550, 820),
    Actividad("H", "Infraestructura CDN para descarga digital", ("D",), 5, 3, 450, 630),
    Actividad("I", "Campaña de publicidad global y tráilers", ("C", "E"), 8, 5, 1200, 1650),
    Actividad("J", "Ensamblaje y sellado de copias físicas", ("F", "G"), 3, 2, 220, 310),
    Actividad("K", "Parche Día 1 y certificación de tienda", ("H",), 4, 2, 300, 460),
    Actividad("L", "Review codes a prensa bajo embargo", ("H", "I"), 2, 1, 120, 190),
    Actividad("M", "Transporte internacional a centros regionales", ("J",), 6, 3, 700, 1150),
    Actividad("N", "Activación de precarga digital (pre-load)", ("K",), 2, 1, 160, 240),
    Actividad("O", "Distribución a sucursales y e-commerce", ("M",), 4, 2, 400, 620),
    Actividad("P", "Auditoría antifiltraciones y control de fechas", ("L", "O"), 2, 1, 140, 220),
    Actividad("Q", "Pasarelas de pago y soporte 24/7", ("N",), 2, 1, 180, 250),
    Actividad("R", "Apertura oficial de ventas (Día 1)", ("P", "Q"), 1, 1, 250, 250),
]

ACT_MAP: Dict[str, Actividad] = {a.nodo: a for a in ACTIVIDADES}
NODES: List[str] = [a.nodo for a in ACTIVIDADES]
IDX: Dict[str, int] = {n: i for i, n in enumerate(NODES)}
N: int = len(NODES)


# ---------------------------------------------------------------------------
# 2. CONSTRUCCIÓN Y VALIDACIÓN DEL GRAFO DIRIGIDO ACÍCLICO (DAG)
# ---------------------------------------------------------------------------
def construir_grafo() -> nx.DiGraph:
    G = nx.DiGraph()
    for act in ACTIVIDADES:
        G.add_node(act.nodo, nombre=act.nombre)
        for pred in act.predecesoras:
            G.add_edge(pred, act.nodo)

    if not nx.is_directed_acyclic_graph(G):
        raise ValueError("Error estructural: el grafo contiene ciclos y no es un DAG.")
    return G


G = construir_grafo()


# ---------------------------------------------------------------------------
# 3. MÉTODO DE LA RUTA CRÍTICA (CPM)
# ---------------------------------------------------------------------------
def calcular_cpm(duraciones: Dict[str, int]) -> dict:
    orden_topo = list(nx.topological_sort(G))
    ES: Dict[str, int] = {}
    EF: Dict[str, int] = {}

    for n in orden_topo:
        ES[n] = max((EF[p] for p in ACT_MAP[n].predecesoras), default=0)
        EF[n] = ES[n] + duraciones[n]

    duracion_total = max(EF.values())
    LF: Dict[str, int] = {}
    LS: Dict[str, int] = {}

    for n in reversed(orden_topo):
        sucesoras = list(G.successors(n))
        LF[n] = min((LS[s] for s in sucesoras), default=duracion_total)
        LS[n] = LF[n] - duraciones[n]

    holgura = {n: LS[n] - ES[n] for n in NODES}
    nodos_criticos = [n for n in orden_topo if holgura[n] == 0]

    # Un arco (u, v) es crítico si u y v son críticos y no hay holgura libre entre ellos
    arcos_criticos = [
        (u, v)
        for u, v in G.edges()
        if holgura[u] == 0 and holgura[v] == 0 and EF[u] == ES[v]
    ]

    return {
        "ES": ES,
        "EF": EF,
        "LS": LS,
        "LF": LF,
        "holgura": holgura,
        "criticos": nodos_criticos,
        "arcos_criticos": arcos_criticos,
        "T": duracion_total,
    }


# ---------------------------------------------------------------------------
# 4. OPTIMIZACIÓN DE CRASHING POR PROGRAMACIÓN LINEAL ENTERA MIXTA (MILP)
# ---------------------------------------------------------------------------
def resolver_crashing(T_meta: int) -> Optional[Tuple[Dict[str, int], float]]:
    """
    Variables:
      x[0..N-1]   = y_i (semanas enteras reducidas en la actividad i)
      x[N..2N-1]  = s_i (tiempo de inicio continuo de la actividad i)
    """
    nv = 2 * N
    c = np.zeros(nv)
    for act in ACTIVIDADES:
        c[IDX[act.nodo]] = act.pendiente

    filas, lb, ub = [], [], []

    # Restricciones de precedencia: s_j - s_i + y_i >= tn_i
    for act in ACTIVIDADES:
        j = IDX[act.nodo]
        for pred in act.predecesoras:
            i = IDX[pred]
            fila = np.zeros(nv)
            fila[N + j] = 1.0
            fila[N + i] = -1.0
            fila[i] = 1.0
            filas.append(fila)
            lb.append(float(ACT_MAP[pred].tn))
            ub.append(np.inf)

    # Restricción de plazo máximo: s_R - y_R <= T_meta - tn_R
    idx_R = IDX["R"]
    fila_meta = np.zeros(nv)
    fila_meta[N + idx_R] = 1.0
    fila_meta[idx_R] = -1.0
    filas.append(fila_meta)
    lb.append(-np.inf)
    ub.append(float(T_meta - ACT_MAP["R"].tn))

    integrality = np.array([1] * N + [0] * N)
    lo = np.zeros(nv)
    hi = np.array([act.max_red for act in ACTIVIDADES] + [np.inf] * N, dtype=float)

    res = milp(
        c=c,
        constraints=LinearConstraint(np.array(filas), lb, ub),
        integrality=integrality,
        bounds=Bounds(lo, hi),
    )

    if not res.success or res.x is None:
        return None

    reducciones = {n: int(round(res.x[IDX[n]])) for n in NODES}
    costo_extra = float(round(res.fun, 4))
    return reducciones, costo_extra


def evaluar_plan(reducciones: Dict[str, int]) -> Tuple[Dict[str, int], float]:
    duraciones = {n: ACT_MAP[n].tn - reducciones[n] for n in NODES}
    costo_base = sum(a.cn for a in ACTIVIDADES)
    costo_extra = sum(ACT_MAP[n].pendiente * reducciones[n] for n in NODES)
    return duraciones, costo_base + costo_extra


# ---------------------------------------------------------------------------
# 5. EJECUCIÓN PRINCIPAL Y REPORTE EN CONSOLA
# ---------------------------------------------------------------------------
def main() -> None:
    T_META = 29
    PRESUPUESTO = 8500.0

    tn = {a.nodo: a.tn for a in ACTIVIDADES}
    costo_base = sum(a.cn for a in ACTIVIDADES)

    cpm_normal = calcular_cpm(tn)
    print("=" * 72)
    print("PLAN NORMAL (SIN ACELERACIÓN)")
    print(f"Duración total : {cpm_normal['T']} semanas")
    print(f"Costo base     : ${costo_base:,.0f}k USD")
    print(f"Ruta crítica   : {' -> '.join(cpm_normal['criticos'])}")
    print("=" * 72)

    sol = resolver_crashing(T_META)
    if sol is None:
        raise RuntimeError(f"No existe solución factible para T_meta = {T_META} semanas.")

    y_opt, costo_extra = sol
    dur_opt, costo_total = evaluar_plan(y_opt)
    cpm_opt = calcular_cpm(dur_opt)

    print(f"\nPLAN OPTIMIZADO (META: {T_META} SEMANAS)")
    print(f"Duración real  : {cpm_opt['T']} semanas (ahorro de {cpm_normal['T'] - cpm_opt['T']} sem)")
    print(f"Costo extra    : +${costo_extra:,.0f}k USD")
    print(f"Costo total    : ${costo_total:,.0f}k USD (Presupuesto: ${PRESUPUESTO:,.0f}k)")
    print(f"Ruta crítica   : {' -> '.join(cpm_opt['criticos'])}")
    print("\nDetalle por actividad:")
    print(f"{'Nodo':<5} {'Tn':>4} {'Red':>5} {'Treal':>6} {'ES':>4} {'EF':>4} {'Holg':>5} {'Extra($k)':>10}")
    print("-" * 50)
    for n in NODES:
        red = y_opt[n]
        extra_n = red * ACT_MAP[n].pendiente
        marca = "*" if n in cpm_opt["criticos"] else " "
        print(
            f"{n + marca:<5} {tn[n]:>4} {-red:>5} {dur_opt[n]:>6} "
            f"{cpm_opt['ES'][n]:>4} {cpm_opt['EF'][n]:>4} {cpm_opt['holgura'][n]:>5} {extra_n:>10.0f}"
        )

    # Generación de curva tiempo-costo completa
    curva = []
    for T in range(cpm_normal["T"], 0, -1):
        res_t = resolver_crashing(T)
        if res_t is None:
            break
        yy, ex = res_t
        total_t = costo_base + ex
        curva.append(
            {
                "T": T,
                "ahorro": cpm_normal["T"] - T,
                "extra": ex,
                "total": total_t,
                "en_presupuesto": total_t <= PRESUPUESTO,
                "y": {k: v for k, v in yy.items() if v > 0},
            }
        )

    factibles_presupuesto = [p for p in curva if p["en_presupuesto"]]
    mejor_en_presupuesto = factibles_presupuesto[-1]

    print("\n" + "=" * 72)
    print(f"Mínima duración técnicamente posible : {curva[-1]['T']} sem (${curva[-1]['total']:,.0f}k)")
    print(
        f"Mínima duración dentro de presupuesto: {mejor_en_presupuesto['T']} sem "
        f"(${mejor_en_presupuesto['total']:,.0f}k)"
    )
    print("=" * 72)

    salida = {
        "costo_base": costo_base,
        "presupuesto": PRESUPUESTO,
        "T_meta": T_META,
        "tn": tn,
        "pendiente": {a.nodo: a.pendiente for a in ACTIVIDADES},
        "normal": cpm_normal,
        "optimo": {
            "y": y_opt,
            "dur": dur_opt,
            "extra": costo_extra,
            "total": costo_total,
            **cpm_opt,
        },
        "curva": curva,
    }

    ruta_json = BASE_DIR / "resultados.json"
    with open(ruta_json, "w", encoding="utf-8") as f:
        json.dump(salida, f, indent=2, ensure_ascii=False)
    print(f"\nResultados guardados en: {ruta_json}")


if __name__ == "__main__":
    main()
