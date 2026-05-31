# fig_distribucion_equilibrio_word.py
# Versión Word con estilo estándar

import numpy as np
import matplotlib.pyplot as plt
from numba import njit
import os

# --- ESTILO WORD ---
plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'Times'],
    'text.usetex': False,
    'mathtext.fontset': 'stix',
    'font.size': 24, # +20% respecto al original 20
    'axes.labelsize': 26, # +20% respecto al original 22
    'axes.titlesize': 24, # +20% respecto al original 20
    'legend.fontsize': 22, # +20% respecto al original 18
    'xtick.labelsize': 22, # +20% respecto al original 18
    'ytick.labelsize': 22, # +20% respecto al original 18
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

# =============================================================================
# PARÁMETROS
# =============================================================================
N = 1000          # Número de agentes
T = 100           # Temperatura (dinero medio)
M = N * T         # Dinero total

n_equil = N * 500        # Pasos de termalización
n_muestras = 200         # Número de muestras independientes
pasos_entre = N * 10     # Pasos entre muestras (decorrelación)

# =============================================================================
# SIMULACIÓN CON REGLA 3 (termaliza rápido)
# =============================================================================
@njit
def simular_equilibrio(N, M, T, n_equil, n_muestras, pasos_entre):
    """Simula el modelo conservativo con Regla 3: delta_m = nu * T"""
    dinero = np.full(N, T, dtype=np.float64)
    
    # Termalización
    for _ in range(n_equil):
        i = np.random.randint(0, N)
        j = np.random.randint(0, N)
        while i == j:
            j = np.random.randint(0, N)
        delta_m = np.random.random() * T
        if dinero[i] >= delta_m:
            dinero[i] -= delta_m
            dinero[j] += delta_m
    
    # Muestreo
    muestras = np.zeros(N * n_muestras, dtype=np.float64)
    idx = 0
    for _ in range(n_muestras):
        for _ in range(pasos_entre):
            i = np.random.randint(0, N)
            j = np.random.randint(0, N)
            while i == j:
                j = np.random.randint(0, N)
            delta_m = np.random.random() * T
            if dinero[i] >= delta_m:
                dinero[i] -= delta_m
                dinero[j] += delta_m
        muestras[idx:idx+N] = dinero
        idx += N
    
    return muestras

# =============================================================================
# EJECUCIÓN
# =============================================================================
print("="*60)
print("DISTRIBUCIÓN DE EQUILIBRIO - MODELO CONSERVATIVO")
print("="*60)
print(f"  N = {N} agentes")
print(f"  T = {T} (dinero medio)")
print(f"  Muestras: {n_muestras} × {N} = {n_muestras * N} datos")
print()

print("Simulando...")
muestras = simular_equilibrio(N, M, T, n_equil, n_muestras, pasos_entre)

# Histograma
n_bins = 50
m_max = 6 * T
hist, bin_edges = np.histogram(muestras, bins=n_bins, range=(0, m_max), density=True)
bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

# Teoría
m_teo = np.linspace(0, m_max, 500)
P_boltzmann = (1/T) * np.exp(-m_teo/T)

# =============================================================================
# FIGURA
# =============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.2))

# --- Panel izquierdo: Escala lineal ---
ax1.bar(bin_centers, hist, width=bin_edges[1]-bin_edges[0], alpha=0.7, 
        color='#1f77b4', edgecolor='none', label='Simulación MC')
ax1.plot(m_teo, P_boltzmann, 'r-', lw=2.5, label='Boltzmann-Gibbs')

ax1.set_xlabel(r'Dinero $(m)$')
ax1.set_ylabel(r'$P(m)$ (lineal)')
ax1.set_xlim(0, m_max)
ax1.set_ylim(0, 0.012)
ax1.legend(frameon=False, loc='upper right')
ax1.grid(True, color='gray', ls=':', lw=0.5, alpha=0.4)

# --- Panel derecho: Escala semilogarítmica ---
mask = hist > 0
ax2.scatter(bin_centers[mask], hist[mask], s=40, alpha=0.7, 
            color='#1f77b4', edgecolor='none', label='Simulación MC')
ax2.plot(m_teo, P_boltzmann, 'r-', lw=2.5, label=r'Boltzmann-Gibbs')

ax2.set_xlabel(r'Dinero $(m)$')
ax2.set_ylabel(r'$P(m)$ (log)')
ax2.set_xlim(0, m_max)
ax2.set_ylim(1e-5, 2e-2)
ax2.set_yscale('log')
ax2.grid(True, which='both', color='gray', ls=':', lw=0.5, alpha=0.4)

fig.tight_layout()

# GUARDAR EN TODAS LAS RUTAS
script_dir = os.path.dirname(os.path.abspath(__file__))
repo_root = os.path.abspath(os.path.join(script_dir, '..'))
rutas_salida = [
    script_dir,
    os.path.join(repo_root, 'results', 'plots', 'modelos_aditivos'),
    os.path.join(repo_root, 'docs', 'Memoria_TFG_v2', 'figures'),
]

for ruta in rutas_salida:
    os.makedirs(ruta, exist_ok=True)
    fig.savefig(os.path.join(ruta, "distribucion_equilibrio_presentacion.png"), dpi=300, bbox_inches='tight')
    fig.savefig(os.path.join(ruta, "distribucion_equilibrio_presentacion.svg"), bbox_inches='tight')
    fig.savefig(os.path.join(ruta, "distribucion_equilibrio_presentacion.pdf"), bbox_inches='tight')

print("Guardado: distribucion_equilibrio_presentacion (.png/.svg/.pdf)")
for ruta in rutas_salida:
    print(f"  - {ruta}")
plt.close(fig)
