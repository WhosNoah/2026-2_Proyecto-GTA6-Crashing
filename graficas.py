# -- coding: utf-8 --
"""
Generación de figuras para el Reporte del Proyecto 2 (GTA VI - CPM y Crashing)
Lee 'resultados.json' y guarda las 5 gráficas en la carpeta './fig/'.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch

import crashing_gta6 as M

BASE_DIR = Path(__file__).resolve().parent
FIG_DIR = BASE_DIR / "fig"
FIG_DIR.mkdir(parents=True, exist_ok=True)

with open(BASE_DIR / "resultados.json", "r", encoding="utf-8") as f:
    R = json.load(f)

POS = {
    "A": (0.0, 2.0),
    "B": (1.0, 3.0),
    "C": (1.0, 0.0),
    "D": (2.0, 3.0),
    "E": (2.0, 0.0),
    "F": (3.0, 4.2),
    "G": (3.0, 3.0),
    "H": (3.0, 1.8),
    "I": (3.0, 0.0),
    "J": (4.0, 3.6),
    "K": (4.0, 1.8),
    "L": (4.0, 0.0),
    "M": (5.0, 3.6),
    "N": (5.0, 1.8),
    "O": (6.0, 3.6),
    "P": (7.0, 2.6),
    "Q": (6.3, 0.9),
    "R": (8.0, 2.0),
}


def dibujar_red(dur: dict, criticos: list, arcos_crit: list, y: dict, titulo: str, nombre_archivo: str) -> None:
    fig, ax = plt.subplots(figsize=(11.5, 5.4))
    set_criticos = set(criticos)
    set_arcos_crit = {tuple(e) for e in arcos_crit}

    for u, v in M.G.edges():
        es_critico = (u, v) in set_arcos_crit
        flecha = FancyArrowPatch(
            POS[u],
            POS[v],
            arrowstyle="-|>",
            mutation_scale=13,
            shrinkA=18,
            shrinkB=18,
            color="#C0392B" if es_critico else "#9AA5B1",
            lw=2.2 if es_critico else 1.1,
            zorder=1,
        )
        ax.add_patch(flecha)

    for n, (x, yy) in POS.items():
        es_crit = n in set_criticos
        ax.scatter(
            x,
            yy,
            s=950,
            color="#FADBD8" if es_crit else "#D6EAF8",
            edgecolor="#C0392B" if es_crit else "#2E86C1",
            lw=2.0,
            zorder=2,
        )
        ax.text(x, yy + 0.03, n, ha="center", va="center", fontsize=11, fontweight="bold", zorder=3)
        red = y.get(n, 0)
        etiqueta = f"{dur[n]} sem" + (f" (-{red})" if red > 0 else "")
        ax.text(
            x,
            yy - 0.43,
            etiqueta,
            ha="center",
            va="center",
            fontsize=8,
            fontweight="bold" if red > 0 else "normal",
            color="#B03A2E" if red > 0 else "#154360",
            zorder=3,
        )

    leyenda = [
        Line2D([0], [0], marker="o", color="w", label="Actividad crítica (holgura = 0)",
               markerfacecolor="#FADBD8", markeredgecolor="#C0392B", markersize=11, markeredgewidth=2),
        Line2D([0], [0], marker="o", color="w", label="Actividad con holgura",
               markerfacecolor="#D6EAF8", markeredgecolor="#2E86C1", markersize=11, markeredgewidth=2),
    ]
    ax.legend(handles=leyenda, loc="lower left", frameon=True, fontsize=8.5)
    ax.set_title(titulo, fontsize=12.5, fontweight="bold", pad=10)
    ax.axis("off")
    ax.set_xlim(-0.6, 8.6)
    ax.set_ylim(-0.85, 4.8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / nombre_archivo, dpi=200)
    plt.close(fig)


def dibujar_curva() -> None:
    cv = R["curva"]
    T = [p["T"] for p in cv]
    C = [p["total"] for p in cv]

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ax.plot(T, C, marker="o", color="#1F4E79", lw=2.2, label="Costo total óptimo")
    ax.axhline(R["presupuesto"], color="#C0392B", ls="--", lw=1.6, label=f"Presupuesto máximo (${R['presupuesto']:,.0f}k)")

    # Punto meta (29 semanas)
    i29 = T.index(29)
    ax.scatter([29], [C[i29]], s=150, color="#27AE60", zorder=5, label=f"Meta: 29 sem (${C[i29]:,.0f}k)")

    # Punto límite dentro de presupuesto (23 semanas)
    i23 = T.index(23)
    ax.scatter([23], [C[i23]], s=120, color="#F39C12", zorder=5, label=f"Mín. en presupuesto: 23 sem (${C[i23]:,.0f}k)")

    ax.invert_xaxis()
    ax.set_xlabel("Duración del proyecto (semanas)", fontsize=10)
    ax.set_ylabel("Costo total ($ miles USD)", fontsize=10)
    ax.set_title("Curva tiempo-costo del lanzamiento global de GTA VI", fontsize=12, fontweight="bold")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "curva.png", dpi=200)
    plt.close(fig)


def dibujar_reducciones() -> None:
    y_opt = R["optimo"]["y"]
    pendiente = R["pendiente"]
    nodos_red = [n for n in M.NODES if y_opt[n] > 0]
    costos_extra = [y_opt[n] * pendiente[n] for n in nodos_red]

    fig, ax = plt.subplots(figsize=(8.2, 4.3))
    barras = ax.bar(nodos_red, costos_extra, color="#2E86C1", edgecolor="#1B4F72", width=0.55)
    for barra, n, c_ex in zip(barras, nodos_red, costos_extra):
        ax.text(
            barra.get_x() + barra.get_width() / 2,
            barra.get_height() + 4,
            f"-{y_opt[n]} sem\n(${c_ex:,.0f}k)",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )

    ax.set_ylim(0, max(costos_extra) * 1.22)
    ax.set_ylabel("Costo adicional ($k USD)", fontsize=10)
    ax.set_xlabel("Actividad acelerada", fontsize=10)
    ax.set_title("Costo adicional y reducción por actividad (Meta: 29 semanas)", fontsize=12, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "reducciones.png", dpi=200)
    plt.close(fig)


def dibujar_gantt() -> None:
    fig, axs = plt.subplots(1, 2, figsize=(12.5, 5.5), sharey=True)
    escenarios = [
        (R["normal"]["ES"], R["tn"], R["normal"]["criticos"], f"Plan normal: {R['normal']['T']} sem"),
        (R["optimo"]["ES"], R["optimo"]["dur"], R["optimo"]["criticos"], f"Plan optimizado: {R['optimo']['T']} sem"),
    ]

    for ax, (ES, dur, criticos, titulo) in zip(axs, escenarios):
        set_crit = set(criticos)
        for k, n in enumerate(M.NODES):
            ax.barh(
                k,
                dur[n],
                left=ES[n],
                color="#E74C3C" if n in set_crit else "#5DADE2",
                edgecolor="white",
                height=0.72,
            )
        ax.set_yticks(range(len(M.NODES)))
        ax.set_yticklabels(M.NODES, fontsize=9)
        ax.invert_yaxis()
        ax.set_xlim(0, 38)
        ax.set_title(titulo, fontweight="bold", fontsize=11)
        ax.set_xlabel("Semana", fontsize=10)
        ax.grid(axis="x", alpha=0.3)

    leyenda = [
        Line2D([0], [0], color="#E74C3C", lw=6, label="Actividad en ruta crítica"),
        Line2D([0], [0], color="#5DADE2", lw=6, label="Actividad con holgura"),
    ]
    axs[1].legend(handles=leyenda, loc="lower right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "gantt.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    y_cero = {n: 0 for n in M.NODES}
    dibujar_red(
        R["tn"],
        R["normal"]["criticos"],
        R["normal"]["arcos_criticos"],
        y_cero,
        "Red de actividades - Plan normal (37 semanas). Ruta crítica en rojo",
        "red_normal.png",
    )
    dibujar_red(
        R["optimo"]["dur"],
        R["optimo"]["criticos"],
        R["optimo"]["arcos_criticos"],
        R["optimo"]["y"],
        "Red de actividades - Plan optimizado con crashing (29 semanas)",
        "red_optima.png",
    )
    dibujar_curva()
    dibujar_reducciones()
    dibujar_gantt()
    print(f"Figuras generadas correctamente en: {FIG_DIR}")
