# fig_entropy_evolution_comparacion.py
# Evolución de entropía: Regla 3 vs Regla 1 (con tiempo reescalado)
# Demuestra que Regla 1 necesita ~500x más tiempo para termalizar

import numpy as np
import matplotlib.pyplot as plt
from numba import njit

# --- ESTILO CIENTÍFICO ---
import matplotlib
matplotlib.rcParams['text.usetex'] = False
plt.rc('font', family='serif', size=12)
plt.rc('mathtext', fontset='cm')

# --- PARÁMETROS ---
N = 500
M = 5e5
T = M / N  # = 1000
n_bins = 200
m_max = 6 * T

# Tiempos
tmax_R3 = 2000           # Regla 3: 2000 transacciones
tmax_R1 = 2000 * 500     # Regla 1: 1,000,000 transacciones (500x más)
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
print("Calculando evolución de entropía...")
print("  Regla 3 (t_max = 2000)...")
S3 = entropia_evol(N, M, tmax_R3, puntos, 3, n_bins, m_max)

print("  Regla 1 (t_max = 1,000,000 = 500 × 2000)...")
S1 = entropia_evol(N, M, tmax_R1, puntos, 1, n_bins, m_max)

# Eje temporal común (reescalado para comparación visual)
tiempo = np.linspace(0, tmax_R3, puntos)

# --- FIGURA ---
fig, ax = plt.subplots(figsize=(8, 5))

ax.plot(tiempo, S3, '-', color='#2ca02c', lw=2, 
        label=r'Regla 3: $\Delta m = \nu T$')
ax.plot(tiempo, S1, '-', color='#1f77b4', lw=2, 
        label=r'Regla 1: $\Delta m = 1$ (tiempo $\times 500$)')

ax.set_xlabel(r'Tiempo (unidades reescaladas)', fontsize=13)
ax.set_ylabel(r'Entropía $S$', fontsize=13)
ax.set_xlim(0, tmax_R3)
ax.set_ylim(0, 5)
ax.legend(fontsize=11, frameon=False, loc='lower right')
ax.grid(True, color='gray', ls=':', lw=0.5, alpha=0.4)

fig.tight_layout()
plt.show()

print("\n" + "="*50)
print("GUARDAR COMO: entropy_evolution_comparacion.pdf")
print("UBICACIÓN: results/plots/modelos_aditivos/entropy_evolution/")
print("="*50)
