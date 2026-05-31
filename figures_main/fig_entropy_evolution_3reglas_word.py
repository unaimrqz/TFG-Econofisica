# fig_entropy_evolution_3reglas_word.py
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
    'font.size': 10,
    'axes.labelsize': 11,
    'legend.fontsize': 9,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'figure.figsize': (4.5, 3.0),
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
T = M / N  # = 1000
n_bins = 200
m_max = 6 * T
tmax = 2000
puntos = 500

# --- SIMULACIÓN ---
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
            else:  # rule == 3
                delta_m = np.random.random() * T
            
            if dinero[i] >= delta_m:
                dinero[i] -= delta_m
                dinero[j] += delta_m
        
        # Histograma y entropía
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

# --- EJECUCIÓN ---
print("Calculando evolución de entropía para las 3 reglas...")
print("  Regla 1...")
S1 = entropia_evol(N, M, tmax, puntos, 1, n_bins, m_max)
print("  Regla 2...")
S2 = entropia_evol(N, M, tmax, puntos, 2, n_bins, m_max)
print("  Regla 3...")
S3 = entropia_evol(N, M, tmax, puntos, 3, n_bins, m_max)

tiempo = np.linspace(0, tmax, puntos)

# --- FIGURA ---
fig, ax = plt.subplots()

ax.plot(tiempo, S1, '-', color='#1f77b4', lw=1.5, label=r'Regla 1: $\Delta m = 1$')
ax.plot(tiempo, S2, '-', color='#ff7f0e', lw=1.5, label=r'Regla 2: $\Delta m = \nu \langle m \rangle_{ij}$')
ax.plot(tiempo, S3, '-', color='#2ca02c', lw=1.5, label=r'Regla 3: $\Delta m = \nu T$')

ax.set_xlabel(r'Tiempo (transacciones)')
ax.set_ylabel(r'Entropía $S$')
ax.set_xlim(0, tmax)
ax.set_ylim(0, 5)
ax.legend(frameon=False, loc='lower right')
ax.grid(True, color='gray', ls=':', lw=0.5, alpha=0.4)

fig.tight_layout()

# GUARDAR
output_dir = os.path.dirname(os.path.abspath(__file__))
fig.savefig(os.path.join(output_dir, "entropy_evolution_3reglas.png"), dpi=300)
fig.savefig(os.path.join(output_dir, "entropy_evolution_3reglas.svg"))
print("Guardado: entropy_evolution_3reglas.png y .svg")
plt.close(fig)
