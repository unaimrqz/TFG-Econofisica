"""
Monte Carlo para Browniano (Wiener) con intervalo de confianza al 95%.

Este script busca tres objetivos:
1) Simular W_t y validar rapidamente que W_T ~ N(0, T).
2) Estimar E[g(W_T)] por Monte Carlo y reportar IC95 de la media.
3) Cuantificar rendimiento comparando:
     - bucles Python puros
     - bucles compilados con Numba JIT
     - version vectorizada de NumPy

Nota conceptual:
El IC95 de la MEDIA no es "el 95% de valores de la distribucion".
Es un intervalo de incertidumbre de tu estimador de E[X].
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path
from statistics import NormalDist
from typing import Callable

import numpy as np

try:
    import matplotlib.pyplot as plt

    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False

try:
    from numba import njit

    HAS_NUMBA = True
except ImportError:
    HAS_NUMBA = False

    def njit(*args, **kwargs):  # type: ignore
        """Fallback para que el script siga importando aunque no haya numba."""

        def decorator(func):
            return func

        return decorator


@dataclass
class MCResult:
    """Resultado de una estimación Monte Carlo con IC configurable."""

    estimate: float
    std_sample: float
    standard_error: float
    ci_low: float
    ci_high: float
    ci_half_width: float
    confidence_level: float
    z_critical: float
    n_samples: int


@dataclass
class TimingResult:
    """Tiempos medidos para un metodo de simulacion."""

    label: str
    seconds: float


TYPICAL_CONFIDENCE_LEVELS = (0.90, 0.95, 0.99)


def z_critical_for_confidence(confidence_level: float) -> float:
    """Devuelve el cuantil z para un IC bilateral con nivel dado."""
    if not (0.0 < confidence_level < 1.0):
        raise ValueError("confidence_level debe estar en (0, 1)")

    alpha = 1.0 - confidence_level
    return float(NormalDist().inv_cdf(1.0 - alpha / 2.0))


def brownian_paths_vectorized(
    n_paths: int,
    n_steps: int,
    t_horizon: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Simula trayectorias Brownianas W_t en [0, T] usando vectorización NumPy.

    Matemáticamente:
      W_{t_{k+1}} = W_{t_k} + sqrt(dt) * Z_k,  Z_k ~ N(0,1) i.i.d.

    Devuelve:
      times: vector (n_steps + 1,)
      paths: matriz (n_paths, n_steps + 1)
    """
    dt = t_horizon / n_steps
    times = np.linspace(0.0, t_horizon, n_steps + 1)

    # Increments shape = (n_paths, n_steps)
    increments = math.sqrt(dt) * rng.standard_normal(size=(n_paths, n_steps))

    # W_0 = 0 para todas las trayectorias
    paths = np.empty((n_paths, n_steps + 1), dtype=np.float64)
    paths[:, 0] = 0.0 # el valor antes de la coma puesto con : se refiere a todas las filas, y el 0 se refiere a la primera columna (W_0)
    
    # cumsum con estos argumentos lo que hace es sumar a lo largo de las columnas (axis=1) para cada fila, es decir, para cada trayectoria.
    paths[:, 1:] = np.cumsum(increments, axis=1) # cumsum a lo largo de las columnas para obtener W_t a cada paso, queda como resultado
                                                 # la matriz de trayectorias completa, donde los elementos de las filas son los valores de W_t
                                                 # en cada paso temporal para cada trayectoria. Es decir, paths[i, k] es el valor de W_t para la 
                                                 # trayectoria i en el paso k.

    return times, paths


def brownian_paths_naive_loop(
    n_paths: int,
    n_steps: int,
    t_horizon: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Misma simulación pero con bucles explícitos (más lenta).
    Útil para entender la lógica y comparar con versión vectorizada.
    """
    dt = t_horizon / n_steps
    times = np.linspace(0.0, t_horizon, n_steps + 1)
    paths = np.zeros((n_paths, n_steps + 1), dtype=np.float64)

    for i in range(n_paths):
        for k in range(1, n_steps + 1):
            z = rng.standard_normal()
            paths[i, k] = paths[i, k - 1] + math.sqrt(dt) * z

    return times, paths


def brownian_terminal_naive_loop(
    n_paths: int,
    n_steps: int,
    t_horizon: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Simula solo W_T con bucle Python (sin guardar toda la trayectoria).

    Es util para benchmark porque reduce uso de memoria y mide mejor el coste
    real del bucle en Python.
    """
    dt_sqrt = math.sqrt(t_horizon / n_steps)
    w_t = np.zeros(n_paths, dtype=np.float64)

    for i in range(n_paths):
        x = 0.0
        for _ in range(n_steps):
            x += dt_sqrt * rng.standard_normal()
        w_t[i] = x

    return w_t


@njit(cache=True)
def brownian_terminal_numba(
    n_paths: int,
    n_steps: int,
    dt_sqrt: float,
    seed: int,
) -> np.ndarray:
    """
    Simula W_T con bucles compilados por Numba.

    Con JIT, el primer llamado incluye coste de compilacion. Tras eso,
    las siguientes ejecuciones suelen ser mucho mas rapidas.
    """
    np.random.seed(seed)
    w_t = np.zeros(n_paths, dtype=np.float64)

    for i in range(n_paths):
        x = 0.0
        for _ in range(n_steps):
            x += dt_sqrt * np.random.standard_normal()
        w_t[i] = x

    return w_t


def mc_estimate_with_ci(samples: np.ndarray, confidence_level: float = 0.95) -> MCResult:
    """
    Dado un conjunto de muestras i.i.d. de una variable X, estima:
      - media muestral
      - error estándar
      - IC bilateral para E[X] usando aproximación normal

    IC = mean +/- z_(1-alpha/2) * s/sqrt(n), alpha = 1 - confidence_level
    """
    n = samples.size
    mean = float(np.mean(samples))
    std_sample = float(np.std(samples, ddof=1))
    se = std_sample / math.sqrt(n)
    z_critical = z_critical_for_confidence(confidence_level)
    margin = z_critical * se

    return MCResult(
        estimate=mean,
        std_sample=std_sample,
        standard_error=se,
        ci_low=mean - margin,
        ci_high=mean + margin,
        ci_half_width=margin,
        confidence_level=confidence_level,
        z_critical=z_critical,
        n_samples=n,
    )


def required_n_for_ci(
    sample_std: float,
    target_half_width: float,
    confidence_level: float = 0.95,
) -> int:
    """
    Tamaño muestral aproximado para lograr semiancho de IC <= epsilon.

    z_(1-alpha/2) * sigma / sqrt(n) <= epsilon
    => n >= (z_(1-alpha/2)*sigma/epsilon)^2
    """
    if target_half_width <= 0:
        raise ValueError("target_half_width debe ser > 0")

    z_critical = z_critical_for_confidence(confidence_level)
    n = (z_critical * sample_std / target_half_width) ** 2
    return int(math.ceil(n))


def mc_expectation_of_functional(
    n_paths: int,
    n_steps: int,
    t_horizon: float,
    functional: Callable[[np.ndarray], np.ndarray],
    confidence_level: float = 0.95,
    seed: int = 42,
) -> MCResult:
    """
    Estima E[f(W_T)] por Monte Carlo con IC bilateral configurable.

    - Simula trayectorias
    - Toma W_T
    - Evalúa f(W_T)
    - Devuelve estadísticos + IC
    """
    rng = np.random.default_rng(seed)
    _, paths = brownian_paths_vectorized(n_paths, n_steps, t_horizon, rng)
    w_t = paths[:, -1]
    values = functional(w_t)
    return mc_estimate_with_ci(values, confidence_level=confidence_level)


def benchmark_simulators(
    n_paths: int,
    n_steps: int,
    t_horizon: float,
    seed: int,
) -> tuple[list[TimingResult], np.ndarray, np.ndarray, np.ndarray]:
    """
    Mide tiempo de simulacion para 3 enfoques y devuelve sus W_T.

    Devuelve:
      timings: lista de resultados de tiempo
      wt_loop: terminales por bucle Python
      wt_numba: terminales por Numba (si no hay Numba, array vacio)
      wt_vec: terminales por NumPy vectorizado
    """
    timings: list[TimingResult] = []
    dt_sqrt = math.sqrt(t_horizon / n_steps)

    # 1) Bucle Python puro
    rng_loop = np.random.default_rng(seed)
    t0 = time.perf_counter()
    wt_loop = brownian_terminal_naive_loop(n_paths, n_steps, t_horizon, rng_loop)
    t1 = time.perf_counter()
    timings.append(TimingResult("Python loop", t1 - t0))

    # 2) Numba JIT (si esta disponible)
    if HAS_NUMBA:
        # Primer llamado: incluye compilacion JIT
        t2 = time.perf_counter()
        _ = brownian_terminal_numba(8, 8, dt_sqrt, seed)
        t3 = time.perf_counter()

        t4 = time.perf_counter()
        wt_numba = brownian_terminal_numba(n_paths, n_steps, dt_sqrt, seed)
        t5 = time.perf_counter()

        timings.append(TimingResult("Numba JIT (compilacion inicial)", t3 - t2))
        timings.append(TimingResult("Numba JIT (ejecucion estable)", t5 - t4))
    else:
        wt_numba = np.array([], dtype=np.float64)

    # 3) Vectorizacion NumPy
    rng_vec = np.random.default_rng(seed)
    t6 = time.perf_counter()
    _, paths_vec = brownian_paths_vectorized(n_paths, n_steps, t_horizon, rng_vec)
    wt_vec = paths_vec[:, -1]
    t7 = time.perf_counter()
    timings.append(TimingResult("NumPy vectorizado", t7 - t6))

    return timings, wt_loop, wt_numba, wt_vec


def build_convergence_curve(
    w_t: np.ndarray,
    confidence_level: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Construye curva de convergencia de la media con IC al crecer n.

    Usa prefijos de una misma muestra simulada para mostrar como se estabiliza
    el estimador y como se estrecha el IC95 al aumentar el numero de trayectorias.
    """
    n_total = w_t.size
    grid = np.array([100, 300, 1_000, 3_000, 10_000, 30_000, n_total], dtype=int)
    n_grid = np.unique(np.clip(grid, 30, n_total))

    means = np.empty(n_grid.size, dtype=np.float64)
    half_widths = np.empty(n_grid.size, dtype=np.float64)

    for idx, n in enumerate(n_grid):
        res = mc_estimate_with_ci(w_t[:n], confidence_level=confidence_level)
        means[idx] = res.estimate
        half_widths[idx] = res.ci_half_width

    return n_grid, means, half_widths


def make_diagnostic_plots(
    times: np.ndarray,
    paths: np.ndarray,
    w_t: np.ndarray,
    t_horizon: float,
    confidence_level: float,
    output_dir: Path,
) -> None:
    """Genera y guarda 3 figuras didacticas de la simulacion Browniana."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # Figura 1: algunas trayectorias para ver la dinamica temporal de W_t.
    n_show = min(30, paths.shape[0])
    fig1, ax1 = plt.subplots(figsize=(10, 5))
    ax1.plot(times, paths[:n_show].T, lw=1.0, alpha=0.75)
    ax1.set_title(f"Trayectorias Brownianas (muestra de {n_show})")
    ax1.set_xlabel("t")
    ax1.set_ylabel("W_t")
    ax1.grid(alpha=0.25)
    fig1.tight_layout()
    fig1.savefig(output_dir / "brownian_paths_sample.png", dpi=150)
    plt.close(fig1)

    # Figura 2: distribucion terminal W_T y densidad teorica N(0, T).
    std_theory = math.sqrt(t_horizon)
    x = np.linspace(-4.5 * std_theory, 4.5 * std_theory, 600)
    pdf = (1.0 / (std_theory * math.sqrt(2.0 * math.pi))) * np.exp(
        -0.5 * (x / std_theory) ** 2
    )

    fig2, ax2 = plt.subplots(figsize=(10, 5))
    ax2.hist(w_t, bins=80, density=True, alpha=0.6, label="MC: hist W_T")
    ax2.plot(x, pdf, "r-", lw=2.0, label="Teoria: N(0, T)")
    ax2.set_title("Distribucion terminal W_T")
    ax2.set_xlabel("w")
    ax2.set_ylabel("densidad")
    ax2.legend()
    ax2.grid(alpha=0.25)
    fig2.tight_layout()
    fig2.savefig(output_dir / "brownian_terminal_distribution.png", dpi=150)
    plt.close(fig2)

    # Figura 3: convergencia de media e IC al aumentar n_paths.
    n_grid, means, half_widths = build_convergence_curve(w_t, confidence_level)
    fig3, (ax3a, ax3b) = plt.subplots(1, 2, figsize=(12, 4.8))

    ax3a.plot(n_grid, means, marker="o", lw=1.8)
    ax3a.axhline(0.0, color="k", ls="--", lw=1.0, label="E[W_T]=0")
    ax3a.fill_between(
        n_grid,
        means - half_widths,
        means + half_widths,
        alpha=0.25,
        label=f"IC {confidence_level:.0%}",
    )
    ax3a.set_xscale("log")
    ax3a.set_title("Convergencia de la media")
    ax3a.set_xlabel("n_paths (escala log)")
    ax3a.set_ylabel("estimador de E[W_T]")
    ax3a.legend()
    ax3a.grid(alpha=0.25)

    ax3b.plot(n_grid, half_widths, marker="o", lw=1.8)
    ax3b.set_xscale("log")
    ax3b.set_yscale("log")
    ax3b.set_title(f"Semiancho de IC {confidence_level:.0%} vs n_paths")
    ax3b.set_xlabel("n_paths (log)")
    ax3b.set_ylabel("semiancho IC95 (log)")
    ax3b.grid(alpha=0.25)

    fig3.tight_layout()
    fig3.savefig(output_dir / "brownian_mc_convergence.png", dpi=150)
    plt.close(fig3)


def main() -> None:
    """Demo principal: estimacion + IC configurable + benchmark."""

    # T: horizonte temporal total (por ejemplo, 1 anio).
    T = 1.0
    # n_steps: discretizacion temporal de cada trayectoria.
    n_steps = 252
    # n_paths: numero de trayectorias Monte Carlo (tamano muestral).
    n_paths = 50_000
    # seed: semilla para reproducibilidad (mismos numeros pseudoaleatorios).
    seed = 123
    # confidence_level: nivel de confianza del IC bilateral para E[X].
    confidence_level = 0.95
    # output_dir: carpeta donde se guardaran las figuras de diagnostico.
    output_dir = Path("results") / "plots"

    print("=" * 72)
    print("MONTE CARLO BROWNIANO + IC CONFIGURABLE + BENCHMARK")
    print("=" * 72)
    print(
        f"T = {T}, n_steps = {n_steps}, n_paths = {n_paths}, "
        f"confidence_level = {confidence_level:.0%}"
    )

    # 1) Simulacion base (vectorizada) para analisis estadistico.
    rng = np.random.default_rng(seed)
    _, paths = brownian_paths_vectorized(n_paths, n_steps, T, rng)
    w_T = paths[:, -1]

    # Chequeo contra teoria: en Browniano estandar, W_T tiene media 0 y var T.
    mean_wt = np.mean(w_T)
    var_wt = np.var(w_T, ddof=1)
    print("\nChequeo W_T ~ N(0,T):")
    print(f"  media empírica = {mean_wt:.5f} (teórica: 0)")
    print(f"  varianza empírica = {var_wt:.5f} (teórica: {T:.5f})")

    # 2) Estimacion de E[W_T] con incertidumbre Monte Carlo (IC de la media).
    res_mean = mc_estimate_with_ci(w_T, confidence_level=confidence_level)
    print(f"\nEstimacion de E[W_T] con IC {confidence_level:.0%}:")
    print(f"  estimate = {res_mean.estimate:.6f}")
    print(f"  IC = [{res_mean.ci_low:.6f}, {res_mean.ci_high:.6f}]")
    print(f"  z_critical = {res_mean.z_critical:.6f}")
    print(f"  standard_error = {res_mean.standard_error:.6f}")

    # 3) Ejemplo de funcional no lineal con solucion teorica conocida.
    res_exp = mc_expectation_of_functional(
        n_paths=n_paths,
        n_steps=n_steps,
        t_horizon=T,
        functional=np.exp,
        confidence_level=confidence_level,
        seed=seed,
    )
    theo_exp = math.exp(T / 2.0)

    print(f"\nEstimacion de E[exp(W_T)] con IC {confidence_level:.0%}:")
    print(f"  estimate = {res_exp.estimate:.6f}")
    print(f"  IC = [{res_exp.ci_low:.6f}, {res_exp.ci_high:.6f}]")
    print(f"  valor teórico = exp(T/2) = {theo_exp:.6f}")

    # 4) Dimensionado muestral: cuantas trayectorias para un margen objetivo.
    epsilon = 0.005
    n_req = required_n_for_ci(
        sample_std=res_exp.std_sample,
        target_half_width=epsilon,
        confidence_level=confidence_level,
    )
    print("\nTamano muestral requerido para semiancho objetivo:")
    print(f"  epsilon = {epsilon}")
    print(f"  nivel de confianza = {confidence_level:.0%}")
    print(f"  n_requerido ≈ {n_req}")

    # 5) Benchmark de rendimiento: Python loop vs Numba vs NumPy.
    timings, wt_loop, wt_numba, wt_vec = benchmark_simulators(
        n_paths=n_paths,
        n_steps=n_steps,
        t_horizon=T,
        seed=seed,
    )
    print("\nBenchmark de simulacion (menor tiempo = mejor):")
    for tr in timings:
        print(f"  {tr.label:33s}: {tr.seconds:.4f} s")

    # Reporte estadistico rapido para verificar que todos producen algo coherente.
    print("\nMedias de W_T por metodo (deben ser cercanas a 0):")
    print(f"  Python loop             : {np.mean(wt_loop): .6f}")
    if wt_numba.size > 0:
        print(f"  Numba JIT               : {np.mean(wt_numba): .6f}")
    else:
        print("  Numba JIT               : no disponible (instalar numba)")
    print(f"  NumPy vectorizado       : {np.mean(wt_vec): .6f}")

    # Aclaracion formal sobre el intervalo de confianza.
    alpha = 1.0 - confidence_level
    z_selected = z_critical_for_confidence(confidence_level)
    print("\nDefinicion formal de intervalo de confianza bilateral para E[X]:")
    print("  IC_(1-alpha) = x_bar +/- z_(1-alpha/2) * s/sqrt(n)")
    print(
        f"  Para este run: alpha = {alpha:.4f}, "
        f"z_(1-alpha/2) = {z_selected:.6f}"
    )
    print("  Interpretacion:")
    print("  - NO es el rango donde cae ese porcentaje de valores de X.")
    print("  - SI es un intervalo para la media verdadera E[X].")
    print(
        "  - Si repites el experimento muchas veces, aproximadamente "
        f"{confidence_level:.0%} de esos intervalos contienen E[X]."
    )

    print("\nNiveles de confianza tipicos (IC bilateral, normal):")
    for cl in TYPICAL_CONFIDENCE_LEVELS:
        print(f"  {cl:.0%} -> z = {z_critical_for_confidence(cl):.6f}")

    if not HAS_NUMBA:
        print("\nSugerencia:")
        print("  Instala numba para benchmark completo: pip install numba")

    # 6) Diagnosticos visuales: trayectorias, histograma terminal, convergencia.
    if HAS_MATPLOTLIB:
        make_diagnostic_plots(
            times=np.linspace(0.0, T, n_steps + 1),
            paths=paths,
            w_t=w_T,
            t_horizon=T,
            confidence_level=confidence_level,
            output_dir=output_dir,
        )
        print("\nFiguras generadas:")
        print(f"  - {output_dir / 'brownian_paths_sample.png'}")
        print(f"  - {output_dir / 'brownian_terminal_distribution.png'}")
        print(f"  - {output_dir / 'brownian_mc_convergence.png'}")
    else:
        print("\nSugerencia:")
        print("  Instala matplotlib para graficar: pip install matplotlib")


if __name__ == "__main__":
    main()
