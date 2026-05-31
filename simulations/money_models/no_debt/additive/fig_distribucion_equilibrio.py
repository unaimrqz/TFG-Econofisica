# fig_distribucion_equilibrio.py
# Distribución de equilibrio Boltzmann-Gibbs para modelos conservativos
# Compara simulación Monte Carlo con teoría exponencial

import numpy as np
import matplotlib.pyplot as plt
from numba import njit

# --- ESTILO CIENTÍFICO ---
import matplotlib
matplotlib.rcParams['text.usetex'] = False
plt.rc('font', family='serif', size=12)
plt.rc('mathtext', fontset='cm')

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
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

# --- Panel izquierdo: Escala lineal ---
ax1.bar(bin_centers, hist, width=bin_edges[1]-bin_edges[0], alpha=0.7, 
        color='#1f77b4', edgecolor='none', label='Simulación MC')
ax1.plot(m_teo, P_boltzmann, 'r-', lw=2.5, label=r'Boltzmann-Gibbs: $P(m) = \frac{1}{T}e^{-m/T}$')

ax1.set_xlabel(r'Dinero $m$', fontsize=13)
ax1.set_ylabel(r'Densidad de probabilidad $P(m)$', fontsize=13)
ax1.set_title('Escala lineal', fontsize=14, fontweight='bold')
ax1.set_xlim(0, m_max)
ax1.set_ylim(0, 0.012)
ax1.legend(fontsize=11, frameon=False, loc='upper right')
ax1.grid(True, color='gray', ls=':', lw=0.5, alpha=0.4)

# --- Panel derecho: Escala semilogarítmica ---
mask = hist > 0
ax2.scatter(bin_centers[mask], hist[mask], s=40, alpha=0.7, 
            color='#1f77b4', edgecolor='none', label='Simulación MC')
ax2.plot(m_teo, P_boltzmann, 'r-', lw=2.5, label=r'Boltzmann-Gibbs')

ax2.set_xlabel(r'Dinero $m$', fontsize=13)
ax2.set_ylabel(r'Densidad de probabilidad $P(m)$', fontsize=13)
ax2.set_title('Escala semilogarítmica', fontsize=14, fontweight='bold')
ax2.set_xlim(0, m_max)
ax2.set_ylim(1e-5, 2e-2)
ax2.set_yscale('log')
ax2.legend(fontsize=11, frameon=False, loc='upper right')
ax2.grid(True, which='both', color='gray', ls=':', lw=0.5, alpha=0.4)

# Texto con parámetros
textstr = f'$N = {N}$\n$T = {T}$'
ax2.text(0.95, 0.55, textstr, transform=ax2.transAxes, fontsize=12,
         verticalalignment='top', horizontalalignment='right',
         bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

fig.suptitle('Distribución de equilibrio del modelo conservativo', 
             fontsize=15, fontweight='bold', y=1.02)
fig.tight_layout()

plt.show()

print()
print("="*60)
print("GUARDAR COMO: distribucion_equilibrio.pdf")
print("UBICACIÓN: results/plots/modelos_aditivos/distribucion_equilibrio/")
print("="*60)
