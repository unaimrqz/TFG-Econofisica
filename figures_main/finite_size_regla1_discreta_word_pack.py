import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from matplotlib.patches import Patch
from matplotlib.lines import Line2D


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

    lefts, heights = [], []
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


def save_outputs(fig, base_name, routes, save_svg=True, save_png=True, png_dpi=300):
    for route in routes:
        os.makedirs(route, exist_ok=True)
        if save_png:
            fig.savefig(os.path.join(route, f"{base_name}.png"), dpi=png_dpi, facecolor='white', edgecolor='none')
        if save_svg:
            fig.savefig(os.path.join(route, f"{base_name}.svg"))


print('=' * 76)
print('PACK WORD REGLA 1 DISCRETA: TOP SVG (dm=100,10) + BOTTOM PNG (dm=1)')
print('=' * 76)

T = 100
xmax = 8 * T
casos_N = [10, 100, 1000]

# MISMA paleta y estilo que la figura definitiva Δm=1
style_by_N = {
    10: {'color': '#d62728', 'edge': '#b01f1f', 'hatch': '////', 'face_alpha': 0.56, 'zorder': 4},
    100: {'color': '#1f77b4', 'edge': '#165f90', 'hatch': '\\\\', 'face_alpha': 0.32, 'zorder': 3},
    1000: {'color': '#1e8f3a', 'edge': '#13692a', 'hatch': 'xx', 'face_alpha': 0.30, 'zorder': 2},
}

legend_handles = [
    Patch(facecolor=to_rgba(style_by_N[10]['color'], style_by_N[10]['face_alpha']), edgecolor=style_by_N[10]['edge'], hatch=style_by_N[10]['hatch'], label=r'Exacta discreta $N=10$'),
    Patch(facecolor=to_rgba(style_by_N[100]['color'], style_by_N[100]['face_alpha']), edgecolor=style_by_N[100]['edge'], hatch=style_by_N[100]['hatch'], label=r'Exacta discreta $N=100$'),
    Patch(facecolor=to_rgba(style_by_N[1000]['color'], style_by_N[1000]['face_alpha']), edgecolor=style_by_N[1000]['edge'], hatch=style_by_N[1000]['hatch'], label=r'Exacta discreta $N=1000$'),
    Line2D([0], [0], color='k', lw=1.8, linestyle=(0, (5, 3)), label='Boltzmann'),
]

script_dir = os.path.dirname(os.path.abspath(__file__))
repo_root = os.path.abspath(os.path.join(script_dir, '..'))
routes_word = [script_dir]

# ------------------------------------------------------------------
# 1) TOP SVG: dos paneles lineales (izq Δm=100, dcha Δm=10)
# ------------------------------------------------------------------
fig_top, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(11.8, 4.2), sharey=True)

for ax, step in [(ax_left, 100), (ax_right, 10)]:
    x_ref = np.arange(0, xmax + 1)
    p_boltz_ref = boltzmann_truncada_discreta(xmax, T)

    for N in [1000, 100, 10]:
        M = N * T
        p_exacta = exacta_discreta_estrellas_barras(N, M)
        style = style_by_N[N]

        lefts, heights = coarse_bin_prob_per_unit(p_exacta, step, xmax)

        ax.bar(
            lefts,
            heights,
            width=step,
            align='edge',
            color=to_rgba(style['color'], style['face_alpha']),
            edgecolor=style['edge'],
            linewidth=0.42,
            hatch=style['hatch'],
            zorder=style['zorder'],
        )
        ax.step(
            lefts,
            heights,
            where='post',
            color=style['edge'],
            lw=1.05,
            zorder=style['zorder'] + 0.3,
        )

    ax.plot(x_ref, p_boltz_ref, color='k', ls=(0, (5, 3)), lw=1.8, zorder=5)
    ax.set_xlim(0, xmax)
    ax.set_ylim(0, 0.012)
    ax.set_xlabel(r'Dinero $m$')
    ax.grid(True, color='gray', ls=':', lw=0.5, alpha=0.4)

ax_left.set_title(r'$\Delta m = 100$ (lineal)')
ax_right.set_title(r'$\Delta m = 10$ (lineal)')
ax_left.set_ylabel(r'Probabilidad $P(m)$')
ax_right.legend(handles=legend_handles, frameon=False, loc='upper right')

fig_top.tight_layout()
save_outputs(fig_top, 'finite_size_regla1_discreta_top_bins', routes_word, save_svg=True, save_png=True, png_dpi=300)
plt.close(fig_top)

# ------------------------------------------------------------------
# 2) BOTTOM PNG: Δm=1 con panel lineal + log (alta calidad para Word)
# ------------------------------------------------------------------
fig_bottom, (ax_lin, ax_log) = plt.subplots(1, 2, figsize=(11.8, 4.3), sharex=True)
bottom_alpha_factor = 0.84

x_ref = np.arange(0, xmax + 1)
p_boltz_ref = boltzmann_truncada_discreta(xmax, T)

for N in [1000, 100, 10]:
    M = N * T
    m = np.arange(M + 1)
    p_exacta = exacta_discreta_estrellas_barras(N, M)
    style = style_by_N[N]
    mask = m <= xmax

    ax_lin.bar(
        m[mask],
        p_exacta[mask],
        width=0.95,
        align='center',
        color=to_rgba(style['color'], style['face_alpha'] * bottom_alpha_factor),
        edgecolor=style['edge'],
        linewidth=0.18,
        hatch=style['hatch'],
        zorder=style['zorder'],
    )
    ax_lin.plot(
        m[mask],
        p_exacta[mask],
        color=style['edge'],
        lw=1.0,
        zorder=style['zorder'] + 0.25,
    )

    ax_log.bar(
        m[mask],
        p_exacta[mask],
        width=0.95,
        align='center',
        color=to_rgba(style['color'], style['face_alpha'] * bottom_alpha_factor),
        edgecolor=style['edge'],
        linewidth=0.18,
        hatch=style['hatch'],
        zorder=style['zorder'],
    )
    ax_log.plot(
        m[mask],
        p_exacta[mask],
        color=style['edge'],
        lw=1.0,
        zorder=style['zorder'] + 0.25,
    )

ax_lin.plot(x_ref, p_boltz_ref, color='k', ls=(0, (5, 3)), lw=1.8, zorder=5)
ax_log.plot(x_ref, p_boltz_ref, color='k', ls=(0, (5, 3)), lw=1.8, zorder=5)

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

fig_bottom.tight_layout()
save_outputs(fig_bottom, 'finite_size_regla1_discreta_bottom_dm1_hq', routes_word, save_svg=False, save_png=True, png_dpi=320)
plt.close(fig_bottom)

print('Archivos generados:')
print('  - finite_size_regla1_discreta_top_bins.svg  (arriba, 2 paneles vectoriales)')
print('  - finite_size_regla1_discreta_bottom_dm1_hq.png  (abajo, dm=1 lineal+log, alta calidad)')
print('Rutas:')
for route in routes_word:
    print(f'  - {route}')
