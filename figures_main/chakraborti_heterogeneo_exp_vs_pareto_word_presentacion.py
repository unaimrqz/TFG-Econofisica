# chakraborti_heterogeneo_exp_vs_pareto_word.py
# Figura adicional: comparación exponencial vs Pareto en el caso heterogéneo

import numpy as np
import matplotlib.pyplot as plt
from numba import njit
import os

# --- ESTILO WORD ---
FONT_SCALE = 2.05 # Aumentado otro ~8% respecto a 1.9
AXIS_LABEL_FACTOR = 0.9

plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'Times'],
    'text.usetex': False,
    'mathtext.fontset': 'stix',
    'font.size': 11 * FONT_SCALE,
    'axes.labelsize': 12 * FONT_SCALE * AXIS_LABEL_FACTOR,
    'legend.fontsize': 10 * FONT_SCALE,
    'xtick.labelsize': 10 * FONT_SCALE,
    'ytick.labelsize': 10 * FONT_SCALE,
    'figure.figsize': (9.0, 4.0), # Ancho incrementado 1.5x exacto (6.0 -> 9.0)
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
numero_agentes = 2000
dinero_total = 2e6
temperatura = dinero_total / numero_agentes  # T = 1000

transacciones_equilibrio = 5_000_000
n_muestras = 2000
pasos_entre_muestras = 1000
transacciones_totales = transacciones_equilibrio + (n_muestras * pasos_entre_muestras)

# Intervalos de ajuste (reportables en pie de figura)
pareto_fit_min, pareto_fit_max = 200.0, 5000.0
exp_fit_min, exp_fit_max = 120.0, 900.0


@njit
def simular_chakraborti_hetero(n_agentes, dinero_total, trans_totales, trans_eq,
                               pasos_muestreo, n_muestras):
    dinero = np.full(n_agentes, dinero_total / n_agentes, dtype=np.float64)

    # λ_i heterogéneos
    lambdas = np.random.uniform(0.0, 1.0, n_agentes)

    dinero_max = (dinero_total / n_agentes) * 15
    n_bins = 300
    bordes = np.linspace(0, dinero_max, n_bins + 1)
    histograma = np.zeros(n_bins, dtype=np.float64)
    muestras = 0

    for t in range(trans_totales):
        i = np.random.randint(0, n_agentes)
        j = np.random.randint(0, n_agentes)
        while i == j:
            j = np.random.randint(0, n_agentes)

        m_i, m_j = dinero[i], dinero[j]
        l_i, l_j = lambdas[i], lambdas[j]

        bote = (1 - l_i) * m_i + (1 - l_j) * m_j
        epsilon = np.random.rand()

        dinero[i] = l_i * m_i + epsilon * bote
        dinero[j] = l_j * m_j + (1 - epsilon) * bote

        if t >= trans_eq and (t - trans_eq) % pasos_muestreo == 0:
            h, _ = np.histogram(dinero, bins=bordes)
            histograma += h
            muestras += 1

    return histograma, bordes, muestras


print('=' * 60)
print('CHAKRABORTI HETEROGÉNEO - Exponencial vs Pareto')
print('=' * 60)
print('  Simulando con lambda_i ~ U(0,1) para cada agente...')

hist, bordes, n_m = simular_chakraborti_hetero(
    numero_agentes, dinero_total, transacciones_totales,
    transacciones_equilibrio, pasos_entre_muestras, n_muestras
)

centros = (bordes[:-1] + bordes[1:]) / 2
ancho = bordes[1] - bordes[0]
prob = hist / (numero_agentes * n_m * ancho)

print('\nGenerando figura...')

fig, ax = plt.subplots()

# Simulación
mask = prob > 0
ax.loglog(centros[mask], prob[mask], 'o', ms=4, alpha=0.6,
          color='#1f77b4', markeredgewidth=0, label='Simulación')

# --- Guía Pareto: P(m) ~ m^{-2} ajustada en intervalo de cola ---
x_tail = centros[mask]
y_tail = prob[mask]
mask_pareto = (x_tail >= pareto_fit_min) & (x_tail <= pareto_fit_max) & (y_tail > 0)

# Fallback robusto si hay pocos puntos en el rango nominal
if np.sum(mask_pareto) < 8:
    pareto_fit_min, pareto_fit_max = 300.0, 4000.0
    mask_pareto = (x_tail >= pareto_fit_min) & (x_tail <= pareto_fit_max) & (y_tail > 0)

x_par = x_tail[mask_pareto]
y_par = y_tail[mask_pareto]

# Ajuste con exponente fijo -2: log C = <log y + 2 log x>
logC = np.mean(np.log(y_par) + 2.0 * np.log(x_par))
C_pareto = np.exp(logC)

# Pendiente libre (solo diagnóstico)
s_par, c_par = np.polyfit(np.log(x_par), np.log(y_par), 1)

x_min_plot = x_tail[0]
x_max_plot = x_tail[-1]
x_refgrid = np.logspace(np.log10(x_min_plot), np.log10(x_max_plot), 200)
y_pareto = C_pareto * x_refgrid ** (-2)
ax.plot(x_refgrid, y_pareto, '--', lw=2, color='#d62728',
        label=r'Guía Pareto $P(m)\propto m^{-2}$')

# --- Guía exponencial por ajuste local en tramo inicial ---
# Ajuste semilog: ln P(m) = a + b m  =>  P(m) = exp(a) exp(b m)
fit_min, fit_max = exp_fit_min, exp_fit_max
mask_fit = (x_tail >= fit_min) & (x_tail <= fit_max) & (y_tail > 0)

# Fallback robusto por si el tramo elegido tiene pocos puntos útiles
if np.sum(mask_fit) < 8:
    fit_min, fit_max = 80.0, 1200.0
    mask_fit = (x_tail >= fit_min) & (x_tail <= fit_max) & (y_tail > 0)

x_fit = x_tail[mask_fit]
y_fit = y_tail[mask_fit]

b, a = np.polyfit(x_fit, np.log(y_fit), 1)
y_exp_local = np.exp(a + b * x_refgrid)

# Temperatura efectiva del ajuste local (si b<0)
if b < 0:
    t_eff = -1.0 / b
    label_exp = rf'Guía exp. local $\propto e^{{-m/T_{{\mathrm{{eff}}}}}}$'
else:
    t_eff = np.nan
    label_exp = r'Guía exp. local'

ax.plot(x_refgrid, y_exp_local, '-.', lw=2, color='#333333', label=label_exp)

ax.set_xlabel(r'Dinero ($m$)')
ax.set_ylabel(r'$P(m)$')
ax.grid(True, which='both', color='gray', ls=':', lw=0.5, alpha=0.4)
ax.legend(frameon=False, loc='lower left', bbox_to_anchor=(-0.01, 0.03))

ax.set_xlim(50, 2e4)
ax.set_ylim(1e-7, 1e-2)

fig.tight_layout()

output_dir = os.path.dirname(os.path.abspath(__file__))

fig.savefig(os.path.join(output_dir, 'fig_pareto_vs_exponencial_loglog_presentacion.png'), dpi=300, bbox_inches='tight')
fig.savefig(os.path.join(output_dir, 'fig_pareto_vs_exponencial_loglog_presentacion.svg'), bbox_inches='tight')
print('Guardado: fig_pareto_vs_exponencial_loglog_presentacion.png y .svg')

print('\nResumen de ajustes:')
print(f'  Exponencial local: m in [{fit_min:.0f}, {fit_max:.0f}]')
if np.isfinite(t_eff):
    print(f'    Teff = {t_eff:.2f}')
else:
    print('    Teff no definido (pendiente no negativa)')

print(f'  Pareto (exponente fijo -2): m in [{pareto_fit_min:.0f}, {pareto_fit_max:.0f}]')
print(f'    Pendiente libre estimada en ese tramo = {s_par:.3f}')

plt.close(fig)
