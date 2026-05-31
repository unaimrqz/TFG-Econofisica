"""Master de exploracion para el modelo ABM institucional (efectivo + cuenta).

Objetivos:
1) Ejecutar escenarios comparativos del modelo bancario institucional.
2) Generar figuras estaticas de Gini, deuda y distribuciones finales.
3) Generar GIFs por escenario (histograma lineal + puntos semilog).

Todos los artefactos se exportan a results/final_plots_word.
"""

from __future__ import annotations

import csv
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

try:
    from simulations.bank_agent.institutional_bank_core import run_institutional_bank_simulation
    from utils.figure_style import COLORS, save_figure, set_custom_style
except ModuleNotFoundError:
    repo_root = Path(__file__).resolve().parent
    while not (repo_root / "utils").exists() and repo_root.parent != repo_root:
        repo_root = repo_root.parent
    sys.path.insert(0, str(repo_root))
    from simulations.bank_agent.institutional_bank_core import run_institutional_bank_simulation
    from utils.figure_style import COLORS, save_figure, set_custom_style


REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = REPO_ROOT / "figures_main" / "bank_agent" / "modelo_bruto"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Resolucion temporal del estudio ABM institucional.
STEPS = 300_000
SAMPLE_EVERY_STEPS = 3_000
GIF_SKIP_INITIAL_FRAMES = 1
GIF_FPS = 15

BASE = {
    "n_agents": 1200,
    "d_initial": 1000.0,
    "steps": STEPS,
    "liquidation_freq": 100,
    "p_transaction": 0.88,
    "p_bank_interaction": 0.12,
    "save_threshold": 800.0,
    "need_threshold": 200.0,
    "credit_limit": 5000.0,
    "sample_every_steps": SAMPLE_EVERY_STEPS,
    "tax_period_steps": 100,
}

SCENARIOS = {
    "abm_ref_sin_interes": {
        "label": "Referencia sin interes",
        "r_dep": 0.0,
        "r_loan": 0.0,
        "wealth_tax": 0.0,
        "redistribute_bank_margin": False,
        "p_bank_interaction": 0.0,
        "seed": 20260431,
        "color": COLORS["blue"],
    },
    "abm_banco_asimetrico": {
        "label": "Banco asimetrico",
        "r_dep": 0.000005,
        "r_loan": 0.000025,
        "wealth_tax": 0.0,
        "redistribute_bank_margin": False,
        "p_bank_interaction": 0.12,
        "seed": 20260432,
        "color": COLORS["red"],
    },
    "abm_banco_estado_tau03": {
        "label": "Banco + Estado (tau=0.03)",
        "r_dep": 0.000005,
        "r_loan": 0.000025,
        "wealth_tax": 0.03,
        "redistribute_bank_margin": False,
        "p_bank_interaction": 0.12,
        "seed": 20260433,
        "color": COLORS["green"],
    },
    "abm_banco_estado_tau10": {
        "label": "Banco + Estado (tau=0.10)",
        "r_dep": 0.000005,
        "r_loan": 0.000025,
        "wealth_tax": 0.10,
        "redistribute_bank_margin": False,
        "p_bank_interaction": 0.12,
        "seed": 20260434,
        "color": COLORS["orange"],
    },
}


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9_]+", "_", name.lower())


def _hist_range() -> tuple[float, float]:
    return -BASE["credit_limit"], 8.0 * BASE["d_initial"]


def run_scenario(scenario_key: str, cfg: dict) -> dict:
    params = dict(BASE)
    params.update(
        {
            "r_dep": cfg["r_dep"],
            "r_loan": cfg["r_loan"],
            "wealth_tax": cfg["wealth_tax"],
            "redistribute_bank_margin": cfg["redistribute_bank_margin"],
            "p_bank_interaction": cfg["p_bank_interaction"],
            "seed": cfg["seed"],
        }
    )

    (
        cash_final,
        account_final,
        t_hist,
        gini_hist,
        m1_hist,
        reserves_hist,
        debt_ratio_hist,
        debt_total_hist,
        wealth_snapshots,
    ) = run_institutional_bank_simulation(
        n_agents=params["n_agents"],
        d_initial=params["d_initial"],
        steps=params["steps"],
        liquidation_freq=params["liquidation_freq"],
        r_dep=params["r_dep"],
        r_loan=params["r_loan"],
        p_transaction=params["p_transaction"],
        p_bank_interaction=params["p_bank_interaction"],
        save_threshold=params["save_threshold"],
        need_threshold=params["need_threshold"],
        credit_limit=params["credit_limit"],
        sample_every_steps=params["sample_every_steps"],
        wealth_tax=params["wealth_tax"],
        tax_period_steps=params["tax_period_steps"],
        redistribute_bank_margin=params["redistribute_bank_margin"],
        seed=params["seed"],
    )

    final_wealth = cash_final + account_final
    debt_ratio_final = float(np.mean(account_final < 0.0))

    out = {
        "key": scenario_key,
        "label": cfg["label"],
        "color": cfg["color"],
        "params": params,
        "time": t_hist,
        "gini": gini_hist,
        "m1": m1_hist,
        "reserves": reserves_hist,
        "debt_ratio": debt_ratio_hist,
        "debt_total": debt_total_hist,
        "wealth_snapshots": wealth_snapshots,
        "wealth_final": final_wealth,
        "gini_final": float(gini_hist[-1]),
        "debt_ratio_final": debt_ratio_final,
        "reserves_final": float(reserves_hist[-1]),
        "m1_final": float(m1_hist[-1]),
        "debt_total_final": float(debt_total_hist[-1]),
    }

    print(
        f"[{scenario_key}] Gf={out['gini_final']:.4f} | "
        f"deudores={100.0 * out['debt_ratio_final']:.2f}% | "
        f"reserva_final={out['reserves_final']:.2f}"
    )

    return out


def compute_histories_for_gif(wealth_snapshots: np.ndarray, hist_edges: np.ndarray) -> np.ndarray:
    n_frames = wealth_snapshots.shape[0]
    n_bins = hist_edges.shape[0] - 1
    out = np.zeros((n_frames, n_bins), dtype=np.float64)
    bin_w = hist_edges[1] - hist_edges[0]
    n_agents = wealth_snapshots.shape[1]

    for i in range(n_frames):
        counts, _ = np.histogram(wealth_snapshots[i], bins=hist_edges)
        out[i] = counts / (n_agents * bin_w)

    return out


def save_metrics(results: list[dict]) -> None:
    csv_path = OUTPUT_DIR / "abm_institutional_metrics.csv"
    txt_path = OUTPUT_DIR / "abm_institutional_metrics.txt"

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "scenario",
                "label",
                "gini_final",
                "debt_ratio_final",
                "debt_total_final",
                "reserves_final",
                "m1_final",
                "r_dep",
                "r_loan",
                "wealth_tax",
                "p_bank_interaction",
            ]
        )
        for r in results:
            p = r["params"]
            writer.writerow(
                [
                    r["key"],
                    r["label"],
                    f"{r['gini_final']:.6f}",
                    f"{r['debt_ratio_final']:.6f}",
                    f"{r['debt_total_final']:.6f}",
                    f"{r['reserves_final']:.6f}",
                    f"{r['m1_final']:.6f}",
                    f"{p['r_dep']:.8f}",
                    f"{p['r_loan']:.8f}",
                    f"{p['wealth_tax']:.6f}",
                    f"{p['p_bank_interaction']:.6f}",
                ]
            )

    with txt_path.open("w", encoding="utf-8") as f:
        f.write("ABM institucional - resumen final por escenario\n")
        f.write("=" * 66 + "\n")
        for r in results:
            f.write(
                f"- {r['key']}: Gf={r['gini_final']:.4f}, "
                f"deudores={100.0 * r['debt_ratio_final']:.2f}%, "
                f"deuda_total={r['debt_total_final']:.1f}, "
                f"reserva={r['reserves_final']:.1f}, M1={r['m1_final']:.1f}\n"
            )


def plot_comparative_timeseries(results: list[dict]) -> None:
    set_custom_style(font_scale=1.0)

    fig, (ax_g, ax_d, ax_r) = plt.subplots(1, 3, figsize=(16.0, 4.2))

    for r in results:
        lbl = f"{r['label']} (Gf={r['gini_final']:.3f})"
        ax_g.plot(r["time"], r["gini"], lw=1.8, color=r["color"], label=lbl)

        lbl_d = f"{r['label']} ({100*r['debt_ratio_final']:.1f}%)"
        ax_d.plot(r["time"], 100.0 * r["debt_ratio"], lw=1.8, color=r["color"], label=lbl_d)

        ax_r.plot(r["time"], r["reserves"], lw=1.8, color=r["color"], label=r["label"])

    ax_g.set_title("ABM institucional - Gini(t)")
    ax_g.set_xlabel("Tiempo (pasos)")
    ax_g.set_ylabel("Indice de Gini")
    ax_g.set_ylim(0.0, 1.0)
    ax_g.grid(True, which="both", alpha=0.35)
    ax_g.legend(loc="best")

    ax_d.set_title("ABM institucional - Fraccion de deudores")
    ax_d.set_xlabel("Tiempo (pasos)")
    ax_d.set_ylabel("Deudores (%)")
    ax_d.set_ylim(0.0, 100.0)
    ax_d.grid(True, which="both", alpha=0.35)
    ax_d.legend(loc="best")

    ax_r.set_title("ABM institucional - Reservas del banco")
    ax_r.set_xlabel("Tiempo (pasos)")
    ax_r.set_ylabel("Reservas")
    ax_r.grid(True, which="both", alpha=0.35)
    ax_r.legend(loc="best")

    fig.tight_layout()
    save_figure(
        fig,
        base_name="abm_institutional_timeseries_comparative",
        folder=str(OUTPUT_DIR),
        save_svg=True,
        save_pdf=True,
        save_png=False,
        close=True,
    )


def plot_final_distribution(results: list[dict]) -> None:
    hist_min, hist_max = _hist_range()
    hist_edges = np.linspace(hist_min, hist_max, 160)
    centers = 0.5 * (hist_edges[:-1] + hist_edges[1:])

    set_custom_style(font_scale=1.0)
    fig, (ax_lin, ax_log) = plt.subplots(1, 2, figsize=(11.8, 4.2))

    for r in results:
        counts, _ = np.histogram(r["wealth_final"], bins=hist_edges)
        pm = counts / (r["wealth_final"].shape[0] * (hist_edges[1] - hist_edges[0]))
        ax_lin.plot(centers, pm, lw=1.6, color=r["color"], label=f"{r['label']} | Gf={r['gini_final']:.3f}")

        mask = pm > 0.0
        ax_log.semilogy(centers[mask], pm[mask], marker="o", linestyle="", color=r["color"], markersize=2.5)

    ax_lin.axvline(0.0, color="gray", ls="--", lw=1.0)
    ax_log.axvline(0.0, color="gray", ls="--", lw=1.0)

    ax_lin.set_title("ABM institucional - Distribucion final (lineal)")
    ax_lin.set_xlabel("Riqueza neta")
    ax_lin.set_ylabel("P(m)")
    ax_lin.grid(True, which="both", alpha=0.35)
    ax_lin.legend(loc="upper right")

    ax_log.set_title("ABM institucional - Distribucion final (semilog)")
    ax_log.set_xlabel("Riqueza neta")
    ax_log.set_ylabel("P(m)")
    ax_log.set_ylim(1e-6, 2e-2)
    ax_log.grid(True, which="both", alpha=0.35)

    fig.tight_layout()
    save_figure(
        fig,
        base_name="abm_institutional_distribution_final",
        folder=str(OUTPUT_DIR),
        save_svg=True,
        save_pdf=True,
        save_png=False,
        close=True,
    )


def plot_single_distribution(result: dict) -> None:
    hist_min, hist_max = _hist_range()
    hist_edges = np.linspace(hist_min, hist_max, 160)
    centers = 0.5 * (hist_edges[:-1] + hist_edges[1:])
    bin_w = hist_edges[1] - hist_edges[0]

    counts, _ = np.histogram(result["wealth_final"], bins=hist_edges)
    pm = counts / (result["wealth_final"].shape[0] * bin_w)

    set_custom_style(font_scale=1.0)
    fig, (ax_lin, ax_log) = plt.subplots(1, 2, figsize=(11.8, 4.2))

    ax_lin.bar(
        centers,
        pm,
        width=0.95 * bin_w,
        color=result["color"],
        alpha=0.35,
        edgecolor="none",
        label="Distribucion final",
    )
    ax_lin.axvline(0.0, color="gray", ls="--", lw=1.0)
    ax_lin.set_title(
        f"{result['label']} - Lineal | Gf={result['gini_final']:.3f} | "
        f"deudores={100.0 * result['debt_ratio_final']:.1f}%"
    )
    ax_lin.set_xlabel("Riqueza neta")
    ax_lin.set_ylabel("P(m)")
    ax_lin.grid(True, which="both", alpha=0.35)
    ax_lin.legend(loc="upper right")

    mask = pm > 0.0
    ax_log.semilogy(
        centers[mask],
        pm[mask],
        marker="o",
        linestyle="",
        color=result["color"],
        markersize=3.0,
        label="Distribucion final",
    )
    ax_log.axvline(0.0, color="gray", ls="--", lw=1.0)
    ax_log.set_title(f"{result['label']} - Semilog | Gf={result['gini_final']:.3f}")
    ax_log.set_xlabel("Riqueza neta")
    ax_log.set_ylabel("P(m)")
    ax_log.set_ylim(1e-6, 2e-2)
    ax_log.grid(True, which="both", alpha=0.35)
    ax_log.legend(loc="upper right")

    fig.tight_layout()
    save_figure(
        fig,
        base_name=f"abm_institutional_{_slug(result['key'])}_distribution_final",
        folder=str(OUTPUT_DIR),
        save_svg=True,
        save_pdf=True,
        save_png=False,
        close=True,
    )


def generate_evolution_gif(result: dict) -> None:
    hist_min, hist_max = _hist_range()
    hist_edges = np.linspace(hist_min, hist_max, 130)
    centers = 0.5 * (hist_edges[:-1] + hist_edges[1:])

    hist_frames = compute_histories_for_gif(result["wealth_snapshots"], hist_edges)
    t_frames = result["time"]
    g_frames = result["gini"]

    if len(t_frames) > GIF_SKIP_INITIAL_FRAMES:
        start_idx = GIF_SKIP_INITIAL_FRAMES
    else:
        start_idx = 0

    hist_view = hist_frames[start_idx:]
    t_view = t_frames[start_idx:]
    g_view = g_frames[start_idx:]

    if len(t_view) == 0:
        hist_view = hist_frames
        t_view = t_frames
        g_view = g_frames

    y_max_lin = max(1e-6, float(np.max(hist_view)) * 1.15)
    gini_final = float(g_view[-1])

    set_custom_style(font_scale=1.0)
    fig, (ax_lin, ax_log) = plt.subplots(1, 2, figsize=(11.8, 4.2))

    # Panel lineal: barras.
    bar_w = 0.95 * (centers[1] - centers[0])
    bars = ax_lin.bar(
        centers,
        np.zeros_like(centers),
        width=bar_w,
        color=COLORS["blue"],
        alpha=0.35,
        edgecolor="none",
        label="Histograma instantaneo",
    )
    ax_lin.axvline(0.0, color="gray", ls="--", lw=1.0)
    ax_lin.set_xlim(hist_min, hist_max)
    ax_lin.set_ylim(0.0, y_max_lin)
    ax_lin.set_xlabel("Riqueza neta")
    ax_lin.set_ylabel("P(m)")
    ax_lin.grid(True, which="both", alpha=0.35)
    ax_lin.legend(loc="upper right")

    # Panel log: puntos.
    points, = ax_log.plot(
        [],
        [],
        marker="o",
        linestyle="",
        color=COLORS["black"],
        markersize=3.0,
        label="Puntos semilog",
    )
    ax_log.axvline(0.0, color="gray", ls="--", lw=1.0)
    ax_log.set_xlim(hist_min, hist_max)
    ax_log.set_yscale("log")
    ax_log.set_ylim(1e-6, 2e-2)
    ax_log.set_xlabel("Riqueza neta")
    ax_log.set_ylabel("P(m)")
    ax_log.grid(True, which="both", alpha=0.35)
    ax_log.legend(loc="upper right")

    def init():
        for rect in bars.patches:
            rect.set_height(0.0)
        points.set_data([], [])
        return [*bars.patches, points]

    def update(i: int):
        h = hist_view[i]
        for rect, height in zip(bars.patches, h):
            rect.set_height(float(height))

        mask = h > 0.0
        points.set_data(centers[mask], h[mask])

        ax_lin.set_title(
            f"{result['label']} - Lineal | t={int(t_view[i])} | G(t)={g_view[i]:.3f}"
        )
        ax_log.set_title(f"{result['label']} - Semilog | G(t)={g_view[i]:.3f} | Gf={gini_final:.3f}")

        return [*bars.patches, points]

    anim = FuncAnimation(
        fig,
        update,
        frames=len(t_view),
        init_func=init,
        interval=1000 / GIF_FPS,
        blit=False,
    )

    gif_name = f"abm_institutional_{_slug(result['key'])}_evolution.gif"
    anim.save(OUTPUT_DIR / gif_name, writer=PillowWriter(fps=GIF_FPS))
    plt.close(fig)

    print(
        f"[{result['key']}] GIF generado: {gif_name} | "
        f"frames={len(t_view)} | Gini_final={gini_final:.4f}"
    )


def main() -> None:
    print("=" * 90)
    print("MASTER ABM INSTITUCIONAL - EFECTIVO, CUENTA, CREDITO E IMPUESTO")
    print("=" * 90)

    results: list[dict] = []
    for key, cfg in SCENARIOS.items():
        print(f"\n--- Ejecutando {key} ---")
        res = run_scenario(key, cfg)
        results.append(res)

    save_metrics(results)
    plot_comparative_timeseries(results)
    plot_final_distribution(results)

    for res in results:
        plot_single_distribution(res)

    for res in results:
        generate_evolution_gif(res)

    print("\nEjecucion finalizada. Resultados ABM institucional exportados en final_plots_word.")


if __name__ == "__main__":
    main()
