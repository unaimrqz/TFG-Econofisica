# chakraborti_heterogeneo_word.py
# Versión Word con estilo estándar

import numpy as np
import matplotlib.pyplot as plt
from numba import njit
import os

# --- ESTILO WORD ---
FONT_SCALE = 1.5
AXIS_LABEL_FACTOR = 0.9

plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'Times'],
    'text.usetex': False,
    'mathtext.fontset': 'stix',
    'font.size': 10 * FONT_SCALE,
    'axes.labelsize': 11 * FONT_SCALE * AXIS_LABEL_FACTOR,
    'legend.fontsize': 9 * FONT_SCALE,
    'xtick.labelsize': 9 * FONT_SCALE,
    'ytick.labelsize': 9 * FONT_SCALE,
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

# --- PARÁMETROS ---
numero_agentes = 2000
dinero_total = 2e6
temperatura = dinero_total / numero_agentes  # T = 1000

# Simulación
transacciones_equilibrio = 5_000_000
n_muestras = 2000
pasos_entre_muestras = 1000
transacciones_totales = transacciones_equilibrio + (n_muestras * pasos_entre_muestras)

# --- SIMULACIÓN ---
@njit
def simular_chakraborti_hetero(n_agentes, dinero_total, trans_totales, trans_eq, 
                                pasos_muestreo, n_muestras):
    """Modelo de Chakraborti con λ heterogéneo (cada agente tiene su propio λ)"""
    dinero = np.full(n_agentes, dinero_total / n_agentes, dtype=np.float64)
    
    # Cada agente tiene su propio λ ~ U(0,1)
    lambdas = np.random.uniform(0.0, 1.0, n_agentes)
    
    dinero_max = (dinero_total / n_agentes) * 15  # Cola más larga
    n_bins = 300
    bordes = np.linspace(0, dinero_max, n_bins + 1)
    histograma = np.zeros(n_bins, dtype=np.float64)
    muestras = 0
    
    for t in range(trans_totales):
        # Elegir par de agentes
        i = np.random.randint(0, n_agentes)
        j = np.random.randint(0, n_agentes)
        while i == j:
            j = np.random.randint(0, n_agentes)
        
        # Regla de Chakraborti con λ individual
        m_i, m_j = dinero[i], dinero[j]
        l_i, l_j = lambdas[i], lambdas[j]
        
        bote = (1 - l_i) * m_i + (1 - l_j) * m_j
        epsilon = np.random.rand()
        
        dinero[i] = l_i * m_i + epsilon * bote
        dinero[j] = l_j * m_j + (1 - epsilon) * bote
        
        # Muestreo
        if t >= trans_eq and (t - trans_eq) % pasos_muestreo == 0:
            h, _ = np.histogram(dinero, bins=bordes)
            histograma += h
            muestras += 1
    
    return histograma, bordes, muestras

# --- EJECUCIÓN ---
print("="*60)
print("MODELO CHAKRABORTI HETEROGÉNEO - Cola de Pareto")
print("="*60)

print(f"  Simulando con λ_i ~ U(0,1) para cada agente...")
hist, bordes, n_m = simular_chakraborti_hetero(
    numero_agentes, dinero_total, transacciones_totales,
    transacciones_equilibrio, pasos_entre_muestras, n_muestras
)

# Normalizar
centros = (bordes[:-1] + bordes[1:]) / 2
ancho = bordes[1] - bordes[0]
prob = hist / (numero_agentes * n_m * ancho)

print("\nGenerando figura...")

# --- FIGURA: ESCALA LOG-LOG ---
fig, ax = plt.subplots()

# Colores
color_sim = '#1f77b4'
color_pareto = '#d62728'

# Datos de simulación (puntos)
mask = prob > 0
ax.loglog(centros[mask], prob[mask], 'o', ms=4, alpha=0.6, 
          color=color_sim, markeredgewidth=0, label='Simulación')

# Guía de ley de potencia P(m) ~ m^{-2}
# Anclamos en la zona de power-law (m ~ 1000)
x_tail = centros[mask]
y_tail = prob[mask]
idx_ref = np.argmin(np.abs(x_tail - 1000))  # Punto en la zona lineal
x_ref = x_tail[idx_ref]
y_ref = y_tail[idx_ref]
C = y_ref * (x_ref ** 2)

# Línea que cubre TODO el rango visible
x_min_plot = x_tail[0]
x_max_plot = x_tail[-1]
x_pareto = np.logspace(np.log10(x_min_plot), np.log10(x_max_plot), 100)
y_pareto = C * x_pareto ** (-2)
ax.plot(x_pareto, y_pareto, '--', lw=2, color=color_pareto, 
        label=r'Pareto $P(m) \propto m^{-2}$')

# Configuración
ax.set_xlabel(r'Dinero ($m$)')
ax.set_ylabel(r'$P(m)$')
ax.grid(True, which='both', color='gray', ls=':', lw=0.5, alpha=0.4)
ax.legend(frameon=False, loc='lower left')

# Límites
ax.set_xlim(50, 2e4)
ax.set_ylim(1e-7, 1e-2)

fig.tight_layout()

# GUARDAR
output_dir = os.path.dirname(os.path.abspath(__file__))
fig.savefig(os.path.join(output_dir, "fig_pareto_loglog.png"), dpi=300)
fig.savefig(os.path.join(output_dir, "fig_pareto_loglog.svg"))
print("Guardado: fig_pareto_loglog.png y .svg")
plt.close(fig)
