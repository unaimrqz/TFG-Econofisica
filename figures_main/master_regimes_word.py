"""Script maestro para regimenes clasicos y crediticios con peaje asimetrico.

Este script centraliza:
1) Figuras estaticas promediadas por regimen.
2) GIFs de evolucion temporal desde condicion inicial igualitaria.

Se apoya en un nucleo cinetico donde la friccion bancaria vive en la colision.
"""

import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from numba import njit

try:
    from simulations.bank_agent.universal_bank_core import run_universal_simulation
    from utils.figure_style import COLORS, save_figure, set_custom_style
except ModuleNotFoundError:
    repo_root = Path(__file__).resolve().parent
    while not (repo_root / "utils").exists() and repo_root.parent != repo_root:
        repo_root = repo_root.parent
    sys.path.insert(0, str(repo_root))
    from simulations.bank_agent.universal_bank_core import run_universal_simulation
    from utils.figure_style import COLORS, save_figure, set_custom_style


REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = REPO_ROOT / "figures_main" / "bank_agent" / "modelo_sencillo"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Tiempos largos para promediado estacionario (fase estatica).
STATIC_PRETHERMAL_MCS = 2000
STATIC_SAMPLE_EVERY_MCS = 10
STATIC_STEPS_MCS = 5000

# Submuestreo temporal para GIF (fase evolutiva desde t=0).
GIF_STEPS_MCS = 5000
GIF_SAMPLE_EVERY_MCS = 50
GIF_FPS = 15
GIF_SKIP_INITIAL_FRAMES = 1

TAX_PERIOD_MCS = 10
GLOBAL_SEED = 20260421
GIF_YMIN_FIXED = 1e-5
GIF_YMAX_FIXED = 0.08

REGIMES = {
    # Limite termico puro: lambda=0 recupera Boltzmann-Gibbs por maximizacion entropica.
    "01_Aditivo": {
        "N": 2000,
        "M_total": 2000000.0,
        "lambda_save": 0.0,
        "L_debt": 0.0,
        "r_save": 0.0,
        "r_toll": 0.0,
        "tau": 0.0,
        "hist_max": 8000.0,
        "hist_n_bins": 120,
        "theory": "exp",
        "show_gini_panel": False,
        "seed": GLOBAL_SEED + 1,
    },
    # Multiplicativo homogeneo: genera distribucion Gamma en equilibrio.
    "02_Multiplicativo_Homogeneo": {
        "N": 2000,
        "M_total": 2000000.0,
        "lambda_save": 0.3,
        "L_debt": 0.0,
        "r_save": 0.0,
        "r_toll": 0.0,
        "tau": 0.0,
        "hist_max": 8000.0,
        "hist_n_bins": 120,
        "theory": "gamma",
        "show_gini_panel": False,
        "seed": GLOBAL_SEED + 2,
    },
    # Deuda fija: traslacion del soporte con barrera repulsiva en -L_debt.
    "03_Deuda_Fija": {
        "N": 2000,
        "M_total": 2000000.0,
        "lambda_save": 0.3,
        "L_debt": 1000.0,
        "r_save": 0.0,
        "r_toll": 0.0,
        "tau": 0.0,
        "hist_max": 8000.0,
        "hist_n_bins": 140,
        "theory": None,
        "show_gini_panel": False,
        "seed": GLOBAL_SEED + 3,
    },
    # Dinero fiat con friccion bancaria: M_total=0 para forzar colapso hacia deuda.
    "04_Banco_Asimetrico": {
        "N": 2000,
        "M_total": 0.0,
        "lambda_save": 0.3,
        "L_debt": 1500.0,
        "r_save": 0.0,
        "r_toll": 0.28,
        "tau": 0.0,
        "hist_max": 8000.0,
        "hist_n_bins": 140,
        "theory": None,
        "show_gini_panel": True,
        "seed": GLOBAL_SEED + 4,
    },
    # Banco + estado: terminos fiscales como fuerza restauradora.
    "05_Banco_Estado": {
        "N": 2000,
        "M_total": 0.0,
        "lambda_save": 0.3,
        "L_debt": 1500.0,
        "r_save": 0.0,
        "r_toll": 0.28,
        "tau": 0.10,
        "hist_max": 8000.0,
        "hist_n_bins": 140,
        "theory": None,
        "show_gini_panel": True,
        "seed": GLOBAL_SEED + 5,
    },
    # Multiplicativo heterogeneo: control de cola pesada (limite clasico sin peaje).
    "06_Multiplicativo_Heterogeneo": {
        "N": 2000,
        "M_total": 2000000.0,
        "lambda_save": 0.3,
        "lambda_mode": "heterogeneous_uniform",
        "lambda_low": 0.0,
        "lambda_high": 0.999,
        "L_debt": 0.0,
        "r_save": 0.0,
        "r_toll": 0.0,
        "tau": 0.0,
        "hist_max": 20000.0,
        "hist_n_bins": 160,
        "theory": None,
        "log_panel_mode": "loglog",
        "pareto_tail_min": 1200.0,
        "pareto_tail_max": 12000.0,
        "show_gini_panel": False,
        "seed": GLOBAL_SEED + 6,
    },
}


def ensure_left_boundary_tick(ax, left_value: float, right_value: float) -> None:
    """Fija rango fisico y garantiza tick explicito en el borde izquierdo."""
    ax.set_xlim(left=left_value, right=right_value)
    ticks = ax.get_xticks()
    if len(ticks) == 0:
        ax.set_xticks([left_value])
        return

    eps = 1e-10
    in_range = ticks[(ticks >= left_value - eps) & (ticks <= right_value + eps)]
    if not np.any(np.isclose(in_range, left_value, rtol=0.0, atol=eps)):
        in_range = np.append(in_range, left_value)

    new_ticks = np.unique(np.round(in_range, 10))
    new_ticks.sort()
    ax.set_xticks(new_ticks)


def exp_pdf_nonnegative(x: np.ndarray, T: float) -> np.ndarray:
    y = np.zeros_like(x)
    mask = x >= 0.0
    y[mask] = (1.0 / T) * np.exp(-x[mask] / T)
    return y


def gamma_pdf_nonnegative(x: np.ndarray, lam: float, T: float) -> np.ndarray:
    y = np.zeros_like(x)
    if lam >= 1.0:
        return y
    mask = x >= 0.0
    shape_k = (1.0 + 2.0 * lam) / (1.0 - lam)
    theta = T / shape_k
    pref = 1.0 / (math.gamma(shape_k) * (theta ** shape_k))
    y[mask] = pref * np.power(x[mask], shape_k - 1.0) * np.exp(-x[mask] / theta)
    return y


def compute_hist_range(cfg: dict) -> tuple[float, float]:
    hist_min = -cfg["L_debt"] if cfg["L_debt"] > 0.0 else 0.0
    hist_max = cfg["hist_max"]
    return float(hist_min), float(hist_max)


def build_lambda_array(cfg: dict) -> np.ndarray:
    """Construye vector de ahorro (homogeneo por defecto, heterogeneo opcional)."""
    mode = cfg.get("lambda_mode", "homogeneous")
    if mode == "heterogeneous_uniform":
        rng = np.random.default_rng(cfg["seed"] + 7000)
        low = float(cfg.get("lambda_low", 0.0))
        high = float(cfg.get("lambda_high", 1.0))
        high = min(high, 1.0 - 1e-6)
        if high <= low:
            high = min(1.0 - 1e-6, low + 1e-3)
        return rng.uniform(low, high, cfg["N"]).astype(np.float64)
    return np.full(cfg["N"], cfg["lambda_save"], dtype=np.float64)


def fit_power_law_tail(
    bin_centers: np.ndarray,
    p_m: np.ndarray,
    m_min: float,
    m_max: float,
    min_points: int = 12,
) -> tuple[float, float, float, np.ndarray] | None:
    """Ajuste lineal en log-log de la cola: log P = slope * log m + intercept."""
    mask = (bin_centers >= m_min) & (bin_centers <= m_max) & (bin_centers > 0.0) & (p_m > 0.0)
    if np.sum(mask) < min_points:
        return None

    x = np.log(bin_centers[mask])
    y = np.log(p_m[mask])
    slope, intercept = np.polyfit(x, y, 1)
    y_hat = slope * x + intercept
    ss_res = np.sum((y - y_hat) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0.0 else 0.0
    return float(slope), float(intercept), float(r2), mask


def generate_static_plot(regime_name: str, cfg: dict) -> float:
    """Genera figura estatica 1x2 para un regimen y devuelve Gini final."""
    hist_min, hist_max = compute_hist_range(cfg)
    lambda_arr = build_lambda_array(cfg)
    log_panel_mode = cfg.get("log_panel_mode", "semilogy")
    if log_panel_mode == "loglog" and hist_min < 0.0:
        log_panel_mode = "semilogy"

    wealth, t_hist, g_hist, _, drift_abs, bin_centers, p_m = run_universal_simulation(
        N=cfg["N"],
        M_total=cfg["M_total"],
        steps_mcs=STATIC_STEPS_MCS,
        lambda_arr=lambda_arr,
        L_debt=cfg["L_debt"],
        r_save=cfg["r_save"],
        r_toll=cfg["r_toll"],
        tau=cfg["tau"],
        tax_period_mcs=TAX_PERIOD_MCS,
        sample_every_mcs=STATIC_SAMPLE_EVERY_MCS,
        prethermal_mcs=STATIC_PRETHERMAL_MCS,
        hist_min=hist_min,
        hist_max=hist_max,
        hist_n_bins=cfg["hist_n_bins"],
        seed=cfg["seed"],
    )

    gini_final = float(g_hist[-1])

    set_custom_style(font_scale=1.0)
    fig, (ax_lin, ax_log) = plt.subplots(1, 2, figsize=(11.8, 4.2))

    if len(bin_centers) > 1:
        bar_w = 0.95 * (bin_centers[1] - bin_centers[0])
    else:
        bar_w = 1.0

    ax_lin.bar(
        bin_centers,
        p_m,
        width=bar_w,
        color=COLORS["blue"],
        alpha=0.35,
        label="Simulacion promediada",
    )

    x_theory = np.linspace(hist_min, hist_max, 800)
    if cfg["theory"] == "exp":
        mean_m = cfg["M_total"] / cfg["N"]
        p_th = exp_pdf_nonnegative(x_theory, mean_m)
        ax_lin.plot(x_theory, p_th, "--", color=COLORS["red"], lw=1.8, label="Exponencial teorica")
        if log_panel_mode == "loglog":
            pos = x_theory > 0.0
            ax_log.loglog(x_theory[pos], p_th[pos], "--", color=COLORS["red"], lw=1.8, label="Exponencial teorica")
        else:
            ax_log.semilogy(x_theory, p_th, "--", color=COLORS["red"], lw=1.8, label="Exponencial teorica")
    elif cfg["theory"] == "gamma":
        lam = float(cfg["lambda_save"])
        mean_m = cfg["M_total"] / cfg["N"]
        p_th = gamma_pdf_nonnegative(x_theory, lam=lam, T=mean_m)
        ax_lin.plot(x_theory, p_th, "--", color=COLORS["red"], lw=1.8, label="Gamma teorica")
        if log_panel_mode == "loglog":
            pos = x_theory > 0.0
            ax_log.loglog(x_theory[pos], p_th[pos], "--", color=COLORS["red"], lw=1.8, label="Gamma teorica")
        else:
            ax_log.semilogy(x_theory, p_th, "--", color=COLORS["red"], lw=1.8, label="Gamma teorica")

    if log_panel_mode == "loglog":
        mask_log = (p_m > 0.0) & (bin_centers > 0.0)
        ax_log.loglog(
            bin_centers[mask_log],
            p_m[mask_log],
            marker="o",
            linestyle="",
            color="black",
            markersize=3.0,
            label="Simulacion promediada",
        )

        m_tail_min = float(cfg.get("pareto_tail_min", max(1.0, 0.25 * hist_max)))
        m_tail_max = float(cfg.get("pareto_tail_max", 0.85 * hist_max))
        fit = fit_power_law_tail(bin_centers, p_m, m_tail_min, m_tail_max)
        if fit is not None:
            slope, intercept, r2, tail_mask = fit
            x_tail = bin_centers[tail_mask]
            y_tail_fit = np.exp(intercept) * np.power(x_tail, slope)
            ax_log.loglog(
                x_tail,
                y_tail_fit,
                "--",
                color=COLORS["orange"],
                lw=1.8,
                label=f"Ajuste cola: s={slope:.2f}, R2={r2:.2f}",
            )
            print(
                f"[{regime_name}] Ajuste cola log-log: slope={slope:.4f}, "
                f"alpha_ccdf~={-slope - 1.0:.4f}, R2={r2:.4f}, "
                f"rango=[{m_tail_min:.0f}, {m_tail_max:.0f}]"
            )
    else:
        mask_log = p_m > 0.0
        ax_log.semilogy(
            bin_centers[mask_log],
            p_m[mask_log],
            marker="o",
            linestyle="",
            color="black",
            markersize=3.0,
            label="Simulacion promediada",
        )

    if cfg["L_debt"] > 0.0:
        ax_lin.axvline(0.0, color="gray", linestyle="--", lw=1.0)
        if log_panel_mode != "loglog":
            ax_log.axvline(0.0, color="gray", linestyle="--", lw=1.0)

    ensure_left_boundary_tick(ax_lin, hist_min, hist_max)
    if log_panel_mode == "loglog":
        pos_centers = bin_centers[bin_centers > 0.0]
        if len(pos_centers) > 0:
            ax_log.set_xlim(left=max(1e-8, float(np.min(pos_centers))), right=hist_max)
    else:
        ensure_left_boundary_tick(ax_log, hist_min, hist_max)

    ax_lin.set_title(f"{regime_name} - Lineal | Gf={gini_final:.3f}")
    ax_lin.set_xlabel("Riqueza m")
    ax_lin.set_ylabel("P(m)")
    ax_lin.grid(True, which="both", alpha=0.35)
    ax_lin.legend(loc="upper right")

    if log_panel_mode == "loglog":
        ax_log.set_title(f"{regime_name} - Log-Log | Gf={gini_final:.3f}")
    else:
        ax_log.set_title(f"{regime_name} - Semilog | Gf={gini_final:.3f}")
    ax_log.set_xlabel("Riqueza m")
    ax_log.set_ylabel("P(m)")
    ax_log.grid(True, which="both", alpha=0.35)
    ax_log.legend(loc="upper right")

    fig.tight_layout()
    save_figure(
        fig,
        base_name=f"master_{regime_name}_static",
        folder=str(OUTPUT_DIR),
        save_svg=True,
        save_pdf=True,
        save_png=False,
        close=True,
    )

    drift_rel = drift_abs / (1.0 if cfg["M_total"] == 0.0 else abs(cfg["M_total"]))
    print(f"[{regime_name}] Gini final={gini_final:.4f} | drift_rel_ref={drift_rel:.3e} | muestras={len(t_hist)}")

    return gini_final


@njit
def gini_from_wealth(wealth: np.ndarray, work: np.ndarray) -> float:
    min_w = wealth[0]
    for a in range(wealth.shape[0]):
        wa = wealth[a]
        if wa < min_w:
            min_w = wa

    shift = 0.0
    if min_w <= 0.0:
        shift = -min_w + 1e-12

    for a in range(wealth.shape[0]):
        work[a] = wealth[a] + shift

    sorted_w = np.sort(work)
    s = 0.0
    sw = 0.0
    n = wealth.shape[0]

    for a in range(n):
        v = sorted_w[a]
        s += v
        sw += (a + 1.0) * v

    if s <= 0.0:
        return 0.0
    return (2.0 * sw) / (n * s) - (n + 1.0) / n


@njit
def simulate_temporal_histories(
    N: int,
    M_total: float,
    lambda_arr: np.ndarray,
    L_debt: float,
    r_save: float,
    r_toll: float,
    tau: float,
    tax_period_mcs: int,
    steps_mcs: int,
    sample_every_mcs: int,
    hist_min: float,
    hist_max: float,
    hist_n_bins: int,
    seed: int,
):
    """Simula una trayectoria unica y guarda histogramas desde t=0 por submuestreo."""
    np.random.seed(seed)

    wealth = np.full(N, M_total / N, dtype=np.float64)
    debt_floor = -L_debt

    hist_edges = np.linspace(hist_min, hist_max, hist_n_bins + 1)
    bin_w = hist_edges[1] - hist_edges[0]

    n_frames = steps_mcs // sample_every_mcs + 1
    hist_frames = np.zeros((n_frames, hist_n_bins), dtype=np.float64)
    t_frames = np.zeros(n_frames, dtype=np.float64)
    g_frames = np.zeros(n_frames, dtype=np.float64)

    g_work = np.empty(N, dtype=np.float64)

    # Frame inicial: delta de Dirac por condicion igualitaria.
    counts, _ = np.histogram(wealth, bins=hist_edges)
    for b in range(hist_n_bins):
        hist_frames[0, b] = counts[b] / (N * bin_w)
    t_frames[0] = 0.0
    g_frames[0] = gini_from_wealth(wealth, g_work)

    idx = 1

    for mcs in range(1, steps_mcs + 1):
        bank_profit = 0.0

        for _ in range(N):
            i = np.random.randint(0, N)
            j = np.random.randint(0, N)
            while i == j:
                j = np.random.randint(0, N)

            wi = wealth[i]
            wj = wealth[j]
            lam_i = lambda_arr[i]
            lam_j = lambda_arr[j]

            xi = wi + L_debt
            xj = wj + L_debt
            eps = np.random.rand()

            flow_i_to_j = (1.0 - eps) * (1.0 - lam_i) * xi
            flow_j_to_i = eps * (1.0 - lam_j) * xj

            d_ij = flow_j_to_i - flow_i_to_j
            wi_new = wi + d_ij
            wj_new = wj - d_ij

            if r_toll > 0.0:
                if wi < 0.0 and flow_i_to_j > 0.0:
                    toll_i = r_toll * flow_i_to_j
                    wi_new -= toll_i
                    bank_profit += toll_i
                if wj < 0.0 and flow_j_to_i > 0.0:
                    toll_j = r_toll * flow_j_to_i
                    wj_new -= toll_j
                    bank_profit += toll_j

            if wi_new < debt_floor:
                wi_new = debt_floor
            if wj_new < debt_floor:
                wj_new = debt_floor

            wealth[i] = wi_new
            wealth[j] = wj_new

        if bank_profit > 0.0:
            total_positive = 0.0
            for a in range(N):
                wa = wealth[a]
                if wa > 0.0:
                    total_positive += wa

            if total_positive > 0.0:
                for a in range(N):
                    wa = wealth[a]
                    if wa > 0.0:
                        wealth[a] = wa + bank_profit * (wa / total_positive)

        if r_save > 0.0:
            for a in range(N):
                wa = wealth[a]
                if wa > 0.0:
                    wealth[a] = wa * (1.0 + r_save)

        if tau > 0.0 and tax_period_mcs > 0 and (mcs % tax_period_mcs == 0):
            state_budget = 0.0
            for a in range(N):
                wa = wealth[a]
                if wa > 0.0:
                    tax = tau * wa
                    wealth[a] = wa - tax
                    state_budget += tax

            if state_budget != 0.0:
                rebate = state_budget / N
                for a in range(N):
                    wealth[a] += rebate

        if L_debt > 0.0:
            for a in range(N):
                if wealth[a] < debt_floor:
                    wealth[a] = debt_floor

        if mcs % sample_every_mcs == 0 and idx < n_frames:
            counts, _ = np.histogram(wealth, bins=hist_edges)
            for b in range(hist_n_bins):
                hist_frames[idx, b] = counts[b] / (N * bin_w)

            t_frames[idx] = mcs
            g_frames[idx] = gini_from_wealth(wealth, g_work)
            idx += 1

    return hist_edges, hist_frames[:idx], t_frames[:idx], g_frames[:idx]


def generate_evolution_gif(regime_name: str, cfg: dict) -> None:
    """Genera GIF evolutivo 1x2 para un regimen."""
    hist_min, hist_max = compute_hist_range(cfg)
    lambda_arr = build_lambda_array(cfg)
    log_panel_mode = cfg.get("log_panel_mode", "semilogy")
    if log_panel_mode == "loglog" and hist_min < 0.0:
        log_panel_mode = "semilogy"

    edges, hist_frames, t_frames, g_frames = simulate_temporal_histories(
        N=cfg["N"],
        M_total=cfg["M_total"],
        lambda_arr=lambda_arr,
        L_debt=cfg["L_debt"],
        r_save=cfg["r_save"],
        r_toll=cfg["r_toll"],
        tau=cfg["tau"],
        tax_period_mcs=TAX_PERIOD_MCS,
        steps_mcs=GIF_STEPS_MCS,
        sample_every_mcs=GIF_SAMPLE_EVERY_MCS,
        hist_min=hist_min,
        hist_max=hist_max,
        hist_n_bins=cfg["hist_n_bins"],
        seed=cfg["seed"],
    )

    centers = 0.5 * (edges[:-1] + edges[1:])

    # Evita el aplastamiento del panel lineal por la delta inicial t=0.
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
    if len(centers) > 1:
        bar_w = 0.95 * (centers[1] - centers[0])
    else:
        bar_w = 1.0

    set_custom_style(font_scale=1.0)
    fig, (ax_lin, ax_log) = plt.subplots(1, 2, figsize=(11.8, 4.2))

    # Panel izquierdo: histograma lineal (estilo legacy).
    ensure_left_boundary_tick(ax_lin, hist_min, hist_max)
    ax_lin.set_ylim(0.0, y_max_lin)
    ax_lin.set_xlabel("Riqueza m")
    ax_lin.set_ylabel("P(m)")
    ax_lin.grid(True, which="both", alpha=0.35)
    if cfg["L_debt"] > 0.0:
        ax_lin.axvline(0.0, color="gray", linestyle="--", lw=1.0)

    bar_container = ax_lin.bar(
        centers,
        np.zeros_like(centers),
        width=bar_w,
        color=COLORS["blue"],
        alpha=0.35,
        edgecolor="none",
        label="Histograma instantaneo",
    )
    ax_lin.legend(loc="upper right")

    # Panel derecho: puntos en escala log (semilog o log-log segun regimen).
    if log_panel_mode == "loglog":
        pos_centers = centers[centers > 0.0]
        x_min_log = max(1e-8, float(np.min(pos_centers))) if len(pos_centers) > 0 else 1e-8
        positive_hist = hist_view[hist_view > 0.0]
        y_min_log = max(1e-10, float(np.min(positive_hist)) * 0.8) if len(positive_hist) > 0 else 1e-10
        y_max_log = max(1e-8, float(np.max(hist_view)) * 1.2)

        ax_log.set_xscale("log")
        ax_log.set_yscale("log")
        ax_log.set_xlim(x_min_log, hist_max)
        ax_log.set_ylim(y_min_log, y_max_log)
        log_title = "Log-Log"
    else:
        ensure_left_boundary_tick(ax_log, hist_min, hist_max)
        ax_log.set_yscale("log")
        ax_log.set_ylim(GIF_YMIN_FIXED, GIF_YMAX_FIXED)
        log_title = "Semilog"
        if cfg["L_debt"] > 0.0:
            ax_log.axvline(0.0, color="gray", linestyle="--", lw=1.0)

    ax_log.set_xlabel("Riqueza m")
    ax_log.set_ylabel("P(m)")
    ax_log.grid(True, which="both", alpha=0.35)
    log_points, = ax_log.plot(
        [],
        [],
        marker="o",
        linestyle="",
        color=COLORS["black"],
        markersize=3.0,
        label="Puntos en escala log",
    )
    ax_log.legend(loc="upper right")

    def init():
        for rect in bar_container.patches:
            rect.set_height(0.0)
        log_points.set_data([], [])
        return [*bar_container.patches, log_points]

    def update(frame_idx: int):
        h = hist_view[frame_idx]
        for rect, height in zip(bar_container.patches, h):
            rect.set_height(float(height))

        if log_panel_mode == "loglog":
            mask = (h > 0.0) & (centers > 0.0)
        else:
            mask = h > 0.0

        log_points.set_data(centers[mask], h[mask])

        ax_lin.set_title(f"{regime_name} - Lineal | t={int(t_view[frame_idx])} MCS | G(t)={g_view[frame_idx]:.3f}")
        ax_log.set_title(f"{regime_name} - {log_title} | G(t)={g_view[frame_idx]:.3f} | Gf={gini_final:.3f}")

        return [*bar_container.patches, log_points]

    anim = FuncAnimation(
        fig,
        update,
        frames=len(t_view),
        init_func=init,
        interval=1000 / GIF_FPS,
        blit=False,
    )

    gif_path = OUTPUT_DIR / f"master_{regime_name}_evolution.gif"
    anim.save(gif_path, writer=PillowWriter(fps=GIF_FPS))
    plt.close(fig)

    print(f"[{regime_name}] GIF generado: {gif_path.name} | frames={len(t_view)} | Gini_final={gini_final:.4f}")


def main() -> None:
    print("=" * 80)
    print("MASTER REGIMES - EJECUCION UNIFICADA")
    print("=" * 80)

    for regime_name, cfg in REGIMES.items():
        print(f"\n--- Ejecutando {regime_name} ---")
        generate_static_plot(regime_name, cfg)
        generate_evolution_gif(regime_name, cfg)

    print("\nEjecucion finalizada. Se generaron figuras estaticas y GIFs por regimen.")


if __name__ == "__main__":
    main()
