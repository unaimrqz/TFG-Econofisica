import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from matplotlib.colors import to_rgba


plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'Times'],
    'text.usetex': False,
    'mathtext.fontset': 'stix',
    'font.size': 10,
    'axes.labelsize': 11,
    'legend.fontsize': 9,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'svg.fonttype': 'path',
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.linewidth': 0.8,
    'lines.linewidth': 1.5,
})


def exacta_discreta_estrellas_barras(N, M):
    p = np.zeros(M + 1, dtype=np.float64)
    p[0] = (N - 1) / (M + N - 1)
    for m in range(0, M):
        p[m + 1] = p[m] * (M - m) / (M - m + N - 2)
    p /= p.sum()
    return p


def boltzmann_truncada_discreta(M, T):
    m = np.arange(M + 1, dtype=np.float64)
    p = np.exp(-m / T)
    p /= p.sum()
    return p


def coarse_bin_prob_per_unit(p, step, xmax):
    mmax = min(len(p) - 1, xmax)
    edges = np.arange(0, mmax + step + 1, step)
    if edges[-1] <= mmax:
        edges = np.append(edges, mmax + 1)

    lefts = []
    heights = []
    for i in range(len(edges) - 1):
        a = int(edges[i])
        b = int(min(edges[i + 1], mmax + 1))
        width = b - a
        if width <= 0:
            continue
        mass = p[a:b].sum()
        lefts.append(a)
        heights.append(mass / width)

    return np.array(lefts), np.array(heights)


def guardar_en_rutas(fig, nombre_base, rutas):
    for ruta in rutas:
        os.makedirs(ruta, exist_ok=True)
        fig.savefig(os.path.join(ruta, f"{nombre_base}.png"), dpi=300)
        fig.savefig(os.path.join(ruta, f"{nombre_base}.svg"))


print("=" * 72)
print("DEMO DISCRETIZACION: REGLA 1 CON BINS DE 10 Y 100")
print("=" * 72)

T = 100
casos_N = [10, 100, 1000]
estilo_por_N = {
    10: {'color': '#d62728', 'edge': '#b01f1f', 'hatch': '////', 'face_alpha': 0.56, 'zorder': 4},
    100: {'color': '#1f77b4', 'edge': '#165f90', 'hatch': '\\\\', 'face_alpha': 0.32, 'zorder': 3},
    1000: {'color': '#1e8f3a', 'edge': '#13692a', 'hatch': 'xx', 'face_alpha': 0.30, 'zorder': 2},
}

xmax = 8 * T
steps = [10, 100]

fig, axes = plt.subplots(2, 2, figsize=(11.8, 8.0), sharex='col')

for row, step in enumerate(steps):
    ax_lin = axes[row, 0]
    ax_log = axes[row, 1]

    x_ref = np.arange(0, xmax + 1)
    p_boltz_ref = boltzmann_truncada_discreta(xmax, T)

    for N in [1000, 100, 10]:
        M = N * T
        p_exacta = exacta_discreta_estrellas_barras(N, M)
        estilo = estilo_por_N[N]

        lefts, heights = coarse_bin_prob_per_unit(p_exacta, step, xmax)

        ax_lin.bar(
            lefts,
            heights,
            width=step,
            align='edge',
            color=to_rgba(estilo['color'], estilo['face_alpha']),
            edgecolor=estilo['edge'],
            linewidth=0.45,
            hatch=estilo['hatch'],
            zorder=estilo['zorder'],
            label=fr'Exacta discreta $N={N}$',
        )
        ax_lin.step(
            lefts,
            heights,
            where='post',
            color=estilo['edge'],
            lw=1.1,
            zorder=estilo['zorder'] + 0.3,
        )

        ax_log.bar(
            lefts,
            heights,
            width=step,
            align='edge',
            color=to_rgba(estilo['color'], estilo['face_alpha']),
            edgecolor=estilo['edge'],
            linewidth=0.45,
            hatch=estilo['hatch'],
            zorder=estilo['zorder'],
            label=fr'Exacta discreta $N={N}$',
        )
        ax_log.step(
            lefts,
            heights,
            where='post',
            color=estilo['edge'],
            lw=1.1,
            zorder=estilo['zorder'] + 0.3,
        )

    ax_lin.plot(x_ref, p_boltz_ref, color='k', ls=(0, (5, 3)), lw=1.8, zorder=5, label='Boltzmann')
    ax_log.plot(x_ref, p_boltz_ref, color='k', ls=(0, (5, 3)), lw=1.8, zorder=5, label='Boltzmann')

    ax_lin.set_xlim(0, xmax)
    ax_lin.set_ylim(0, 0.012)
    ax_lin.set_ylabel(fr'$\Delta m={step}$: $P(m)$ (lineal)')
    ax_lin.grid(True, color='gray', ls=':', lw=0.5, alpha=0.4)

    ax_log.set_xlim(0, xmax)
    ax_log.set_yscale('log')
    ax_log.set_ylim(1e-6, 2e-2)
    ax_log.set_ylabel(fr'$\Delta m={step}$: $P(m)$ (log)')
    ax_log.grid(True, which='both', color='gray', ls=':', lw=0.5, alpha=0.4)

axes[1, 0].set_xlabel(r'Dinero $m$')
axes[1, 1].set_xlabel(r'Dinero $m$')

legend_handles = [
    Patch(facecolor=to_rgba(estilo_por_N[10]['color'], estilo_por_N[10]['face_alpha']), edgecolor=estilo_por_N[10]['edge'], hatch=estilo_por_N[10]['hatch'], label=r'Exacta discreta $N=10$'),
    Patch(facecolor=to_rgba(estilo_por_N[100]['color'], estilo_por_N[100]['face_alpha']), edgecolor=estilo_por_N[100]['edge'], hatch=estilo_por_N[100]['hatch'], label=r'Exacta discreta $N=100$'),
    Patch(facecolor=to_rgba(estilo_por_N[1000]['color'], estilo_por_N[1000]['face_alpha']), edgecolor=estilo_por_N[1000]['edge'], hatch=estilo_por_N[1000]['hatch'], label=r'Exacta discreta $N=1000$'),
    Line2D([0], [0], color='k', lw=1.8, linestyle=(0, (5, 3)), label='Boltzmann'),
]

for ax in axes.flat:
    ax.legend(handles=legend_handles, frameon=False, loc='upper right')

fig.tight_layout()

script_dir = os.path.dirname(os.path.abspath(__file__))
repo_root = os.path.abspath(os.path.join(script_dir, '..'))
rutas_salida = [
    script_dir,
    os.path.join(repo_root, 'results', 'plots', 'modelos_aditivos', 'finite_size_effects'),
]

guardar_en_rutas(fig, 'finite_size_regla1_discreta_bins_demo', rutas_salida)
plt.close(fig)

print('Figura generada: finite_size_regla1_discreta_bins_demo.(png/svg)')
for ruta in rutas_salida:
    print(f'  - {ruta}')
