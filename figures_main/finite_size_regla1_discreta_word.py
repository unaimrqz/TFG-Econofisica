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
    'font.size': 20,
    'axes.labelsize': 22,
    'axes.titlesize': 20,
    'legend.fontsize': 18,
    'xtick.labelsize': 18,
    'ytick.labelsize': 18,
    'figure.figsize': (6.0, 4.0),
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


def error_rel_mean(p_ref, p_obj, mask):
    eps = 1e-15
    return np.mean(np.abs((p_obj[mask] - p_ref[mask]) / (p_ref[mask] + eps)))


def guardar_en_rutas(fig, nombre_base, rutas):
    for ruta in rutas:
        os.makedirs(ruta, exist_ok=True)
        fig.savefig(os.path.join(ruta, f"{nombre_base}.png"), dpi=300)
        fig.savefig(os.path.join(ruta, f"{nombre_base}.svg"))


def guardar_word_ligero(fig, nombre_base, rutas):
    nombre_ligero = f"{nombre_base}_word_lite"
    for ruta in rutas:
        os.makedirs(ruta, exist_ok=True)
        fig.savefig(
            os.path.join(ruta, f"{nombre_ligero}.png"),
            dpi=220,
            facecolor='white',
            edgecolor='none',
            pil_kwargs={'optimize': True, 'compress_level': 9},
        )


print("=" * 70)
print("REGLA 1 DISCRETA: EXACTA FINITA VS BOLTZMANN (LINEAL Y LOG)")
print("=" * 70)

T = 100
casos_N = [10, 100, 1000]
colores = ['#d62728', '#1f77b4', '#2ca02c']
hatches = ['////', '\\\\', 'xx']

estilo_por_N = {
    10: {'color': '#d62728', 'edge': '#b01f1f', 'hatch': '////', 'face_alpha': 0.56, 'zorder': 4},
    100: {'color': '#1f77b4', 'edge': '#165f90', 'hatch': '\\\\', 'face_alpha': 0.32, 'zorder': 3},
    1000: {'color': '#1e8f3a', 'edge': '#13692a', 'hatch': 'xx', 'face_alpha': 0.30, 'zorder': 2},
}

fig, (ax_lin, ax_log) = plt.subplots(1, 2, figsize=(11.8, 4.2), sharex=True)

xmax = 8 * T
xerr = 4 * T
x_ref = np.arange(0, xmax + 1)
p_boltz_ref = boltzmann_truncada_discreta(xmax, T)

for N in [1000, 100, 10]:
    M = N * T
    m = np.arange(M + 1)
    p_exacta = exacta_discreta_estrellas_barras(N, M)
    p_boltz = boltzmann_truncada_discreta(M, T)
    estilo = estilo_por_N[N]

    mask = m <= xmax
    mask_err = (m <= xerr) & (p_boltz > 1e-8)

    err_mean = error_rel_mean(p_boltz, p_exacta, mask_err)
    print(f"N={N}: eps_rel_med={100*err_mean:.2f}% en m<=4T")

    ax_lin.bar(
        m[mask],
        p_exacta[mask],
        width=0.95,
        color=to_rgba(estilo['color'], estilo['face_alpha']),
        edgecolor=estilo['edge'],
        linewidth=0.28,
        hatch=estilo['hatch'],
        align='center',
        zorder=estilo['zorder'],
        label=fr'Exacta discreta $N={N}$',
    )
    ax_lin.plot(
        m[mask],
        p_exacta[mask],
        color=estilo['edge'],
        lw=1.0,
        zorder=estilo['zorder'] + 0.25,
    )

    ax_log.bar(
        m[mask],
        p_exacta[mask],
        width=0.95,
        color=to_rgba(estilo['color'], estilo['face_alpha']),
        edgecolor=estilo['edge'],
        linewidth=0.28,
        hatch=estilo['hatch'],
        align='center',
        zorder=estilo['zorder'],
        label=fr'Exacta discreta $N={N}$',
    )
    ax_log.plot(
        m[mask],
        p_exacta[mask],
        color=estilo['edge'],
        lw=1.0,
        zorder=estilo['zorder'] + 0.25,
    )

ax_lin.plot(x_ref, p_boltz_ref, color='k', ls=(0, (5, 3)), lw=1.8, label='Boltzmann')
ax_log.plot(x_ref, p_boltz_ref, color='k', ls=(0, (5, 3)), lw=1.8, label='Boltzmann')

legend_handles = [
    Patch(facecolor=to_rgba(estilo_por_N[10]['color'], estilo_por_N[10]['face_alpha']), edgecolor=estilo_por_N[10]['edge'], hatch=estilo_por_N[10]['hatch'], label=r'Exacta discreta $N=10$'),
    Patch(facecolor=to_rgba(estilo_por_N[100]['color'], estilo_por_N[100]['face_alpha']), edgecolor=estilo_por_N[100]['edge'], hatch=estilo_por_N[100]['hatch'], label=r'Exacta discreta $N=100$'),
    Patch(facecolor=to_rgba(estilo_por_N[1000]['color'], estilo_por_N[1000]['face_alpha']), edgecolor=estilo_por_N[1000]['edge'], hatch=estilo_por_N[1000]['hatch'], label=r'Exacta discreta $N=1000$'),
    Line2D([0], [0], color='k', lw=1.8, linestyle=(0, (5, 3)), label='Boltzmann'),
]

ax_lin.set_xlim(0, xmax)
ax_lin.set_ylim(0, 0.012)
ax_lin.set_xlabel(r'Dinero $m$')
ax_lin.set_ylabel(r'$P(m)$ (lineal)')
ax_lin.grid(True, color='gray', ls=':', lw=0.5, alpha=0.4)
ax_lin.legend(handles=legend_handles, frameon=False, loc='upper right')

ax_log.set_xlim(0, xmax)
ax_log.set_yscale('log')
ax_log.set_ylim(1e-6, 2e-2)
ax_log.set_xlabel(r'Dinero $m$')
ax_log.set_ylabel(r'$P(m)$ (log)')
ax_log.grid(True, which='both', color='gray', ls=':', lw=0.5, alpha=0.4)

fig.tight_layout()

script_dir = os.path.dirname(os.path.abspath(__file__))
repo_root = os.path.abspath(os.path.join(script_dir, '..'))
rutas_salida = [
    script_dir,
    os.path.join(repo_root, 'results', 'plots', 'modelos_aditivos', 'finite_size_effects'),
    os.path.join(repo_root, 'docs', 'Memoria_TFG_v2', 'figures'),
]

guardar_en_rutas(fig, 'finite_size_regla1_discreta', rutas_salida)
guardar_word_ligero(fig, 'finite_size_regla1_discreta', [script_dir, os.path.join(repo_root, 'results', 'plots', 'modelos_aditivos', 'finite_size_effects')])
plt.close(fig)

print("Figuras generadas:")
print("  - finite_size_regla1_discreta.(png/svg)")
print("  - finite_size_regla1_discreta_word_lite.png (recomendada para Word)")
print("Guardadas en:")
for ruta in rutas_salida:
    print(f"  - {ruta}")
