# fig_entropy_evolution_3reglas_2panel_word.py
# Comparación 2 paneles: simulación base vs 1000x transacciones

import numpy as np
import matplotlib.pyplot as plt
from numba import njit
import os

# --- ESTILO WORD (misma estética, tipografía 2x respecto a la versión inicial) ---
plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'Times'],
    'text.usetex': False,
    'mathtext.fontset': 'stix',
    'font.size': 20,
    'axes.labelsize': 22,
    'legend.fontsize': 18,
    'xtick.labelsize': 18,
    'ytick.labelsize': 18,
    'figure.figsize': (10.0, 3.6),
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'svg.fonttype': 'path',
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.linewidth': 0.8,
    'lines.linewidth': 1.5,
})

# --- PARÁMETROS ---
N = 500
M = 5e5
T = M / N
n_bins = 200
m_max = 6 * T
puntos = 500

# Escalas de simulación
TMAX_BASE = 2000
TMAX_LARGO = 1000 * TMAX_BASE


@njit
def entropia_evol(N, M, tmax, puntos, rule, n_bins, m_max):
    T = M / N
    pasos = tmax // puntos
    dinero = np.full(N, T, dtype=np.float64)
    dm = m_max / n_bins
    entropia = np.zeros(puntos)

    for punto in range(puntos):
        for _ in range(pasos):
            i = np.random.randint(0, N)
            j = np.random.randint(0, N)
            while i == j:
                j = np.random.randint(0, N)

            if rule == 1:
                delta_m = 1.0
            elif rule == 2:
                delta_m = np.random.random() * (dinero[i] + dinero[j]) / 2
            else:
                delta_m = np.random.random() * T

            if dinero[i] >= delta_m:
                dinero[i] -= delta_m
                dinero[j] += delta_m

        hist = np.zeros(n_bins)
        for d in dinero:
            idx = int(d / dm)
            if 0 <= idx < n_bins:
                hist[idx] += 1

        P = hist / N
        S = 0.0
        for p in P:
            if p > 0:
                S -= p * np.log(p)
        entropia[punto] = S

    return entropia


def simular_tripleta(tmax):
    print(f"Calculando evolución de entropía para tmax={tmax}...")
    print("  Regla 1...")
    s1 = entropia_evol(N, M, tmax, puntos, 1, n_bins, m_max)
    print("  Regla 2...")
    s2 = entropia_evol(N, M, tmax, puntos, 2, n_bins, m_max)
    print("  Regla 3...")
    s3 = entropia_evol(N, M, tmax, puntos, 3, n_bins, m_max)
    t = np.linspace(0, tmax, puntos)
    return t, s1, s2, s3


def plot_tripleta(ax, tiempo, s1, s2, s3, mostrar_leyenda=False):
    ax.plot(tiempo, s1, '-', color='#1f77b4', lw=1.5, label=r'Regla 1: $\Delta m = 1$')
    ax.plot(tiempo, s2, '-', color='#ff7f0e', lw=1.5, label=r'Regla 2: $\Delta m = \nu \langle m \rangle_{ij}$')
    ax.plot(tiempo, s3, '-', color='#2ca02c', lw=1.5, label=r'Regla 3: $\Delta m = \nu T$')
    ax.set_xlabel('Tiempo (transacciones)')
    ax.set_ylim(0, 5)
    ax.grid(True, color='gray', ls=':', lw=0.5, alpha=0.4)
    if mostrar_leyenda:
        ax.legend(frameon=False, loc='lower right')


if __name__ == '__main__':
    tiempo_base, S1_base, S2_base, S3_base = simular_tripleta(TMAX_BASE)
    tiempo_largo, S1_largo, S2_largo, S3_largo = simular_tripleta(TMAX_LARGO)

    fig, axes = plt.subplots(1, 2, sharey=True)

    plot_tripleta(axes[0], tiempo_base, S1_base, S2_base, S3_base, mostrar_leyenda=True)
    axes[0].set_ylabel(r'Entropía $S$')
    axes[0].set_title(r'$t_{\max}=2000$')

    plot_tripleta(axes[1], tiempo_largo, S1_largo, S2_largo, S3_largo, mostrar_leyenda=False)
    axes[1].set_title(r'$t_{\max}=2\cdot10^6$')

    fig.tight_layout()

    out_dir = os.path.dirname(os.path.abspath(__file__))
    out_png = os.path.join(out_dir, 'entropy_evolution_3reglas_2panel.png')
    out_svg = os.path.join(out_dir, 'entropy_evolution_3reglas_2panel.svg')

    fig.savefig(out_png, dpi=300)
    fig.savefig(out_svg)
    plt.close(fig)

    print('Guardado: entropy_evolution_3reglas_2panel.png y .svg')
