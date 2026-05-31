import os
import numpy as np
import matplotlib.pyplot as plt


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


T = 100
Ns = [10, 100, 1000]
colors = ['#d62728', '#1f77b4', '#2ca02c']


def boltzmann(m, temp):
    return (1.0 / temp) * np.exp(-m / temp)


def continua_finita(m, N, M):
    y = np.zeros_like(m, dtype=np.float64)
    mask = (m >= 0) & (m <= M)
    y[mask] = (N - 1) / M * (1.0 - m[mask] / M) ** (N - 2)
    return y


def error_rel_mean(p_ref, p_obj, mask):
    eps = 1e-15
    return np.mean(np.abs((p_obj[mask] - p_ref[mask]) / (p_ref[mask] + eps)))


def guardar_en_rutas(fig, nombre_base, rutas):
    for ruta in rutas:
        os.makedirs(ruta, exist_ok=True)
        fig.savefig(os.path.join(ruta, f"{nombre_base}.png"), dpi=300)
        fig.savefig(os.path.join(ruta, f"{nombre_base}.svg"))
        fig.savefig(os.path.join(ruta, f"{nombre_base}.pdf"))


print("=" * 72)
print("EFECTOS DE TAMAÑO FINITO CONTINUO: SOLUCIÓN FINITA VS BOLTZMANN")
print("=" * 72)

x = np.linspace(0, 800, 1200)
y_b = boltzmann(x, T)
xerr = 4 * T

fig, (ax_lin, ax_log) = plt.subplots(1, 2, figsize=(11.8, 4.2), sharex=True)

for i, N in enumerate(Ns):
    M = N * T
    y = continua_finita(x, N, M)

    mask_err = (x <= xerr) & (y_b > 1e-8)
    err_mean = error_rel_mean(y_b, y, mask_err)
    print(f"N={N}: eps_rel_med={100*err_mean:.2f}% en m<=4T")

    ax_lin.plot(x, y, color=colors[i], lw=1.7, label=fr'Continua finita $N={N}$')
    ax_log.plot(x, y, color=colors[i], lw=1.7, label=fr'Continua finita $N={N}$')

ax_lin.plot(x, y_b, color='k', ls=(0, (5, 3)), lw=1.8, label='Boltzmann')
ax_log.plot(x, y_b, color='k', ls=(0, (5, 3)), lw=1.8, label='Boltzmann')

ax_lin.set_xlim(0, 800)
ax_lin.set_ylim(0, 0.012)
ax_lin.set_xlabel(r'Dinero $m$')
ax_lin.set_ylabel(r'$P(m)$ (lineal)')
ax_lin.grid(True, color='gray', ls=':', lw=0.5, alpha=0.4)
ax_lin.legend(frameon=False, loc='upper right')

ax_log.set_xlim(0, 800)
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

guardar_en_rutas(fig, 'finite_size_continua', rutas_salida)

plt.close(fig)

print('Figura generada: finite_size_continua (.png/.svg/.pdf)')
print('N usados (paralelos a discreto):', Ns)
