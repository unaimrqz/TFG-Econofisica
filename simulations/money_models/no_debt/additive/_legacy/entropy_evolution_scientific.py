# entropy_evolution_scientific.py
# Evolución temporal de la entropía: comparación de velocidades de termalización
# Demuestra que diferentes reglas convergen al mismo equilibrio pero a diferente ritmo

import numpy as np
import matplotlib.pyplot as plt
from numba import njit

# --- ESTILO GRÁFICO CIENTÍFICO ---
import matplotlib
matplotlib.rcParams['text.usetex'] = False
plt.rc('font', family='serif', size=12)
plt.rc('mathtext', fontset='cm')

# --- PARÁMETROS ---
N = 500          # Número de agentes
M = 5e5          # Dinero total (T = M/N = 1000)
tmax = 2000      # Tiempo máximo (transacciones)
puntos = 1000    # Puntos de muestreo

# --- SIMULACIÓN ---
@njit
def entropia_evol(N, M, tmax, puntos, rule):
    """
    Simula evolución de entropía para una regla dada.
    Regla 1: δm = 1 (muy lenta)
    Regla 2: δm = ν·(m_i + m_j)/2 (media)
    Regla 3: δm = ν·T (rápida)
    """
    transacciones = tmax
    pasos = transacciones // puntos
    T = M / N
    
    dinero = np.full(N, T, dtype=np.float64)
    
    # Bins para histograma
    dinero_max = T * 6
    n_bins = 200
    bordes = np.linspace(0, dinero_max, n_bins + 1)
    
    entropia = np.zeros(puntos, dtype=np.float64)
    muestra = 0
    
    for i in range(transacciones):
        idx1 = np.random.randint(0, N)
        idx2 = np.random.randint(0, N)
        while idx1 == idx2:
            idx2 = np.random.randint(0, N)
        
        # Selección de regla
        if rule == 1:
            delta_m = 1.0
        elif rule == 2:
            nu = np.random.rand()
            delta_m = nu * (dinero[idx1] + dinero[idx2]) / 2
        else:  # rule == 3
            nu = np.random.rand()
            delta_m = nu * T
        
        if dinero[idx1] >= delta_m:
            dinero[idx1] -= delta_m
            dinero[idx2] += delta_m
        
        if (i + 1) % pasos == 0:
            hist, _ = np.histogram(dinero, bins=bordes)
            P = hist / N
            P_valid = P[P > 0]
            S = -np.sum(P_valid * np.log(P_valid))
            entropia[muestra] = S
            muestra += 1
    
    return entropia

# --- EJECUCIÓN ---
print("="*50)
print("EVOLUCIÓN TEMPORAL DE LA ENTROPÍA")
print("="*50)

tiempo = np.linspace(0, tmax, puntos)
colors = {'R1': '#1f77b4', 'R2': '#ff7f0e', 'R3': '#2ca02c'}

# Calcular para las 3 reglas
print("Simulando Regla 1...")
S1 = entropia_evol(N, M, tmax, puntos, 1)
print("Simulando Regla 2...")
S2 = entropia_evol(N, M, tmax, puntos, 2)
print("Simulando Regla 3...")
S3 = entropia_evol(N, M, tmax, puntos, 3)

# --- FIGURA 1: Comparación directa (misma escala temporal) ---
fig1, ax1 = plt.subplots(figsize=(8, 6))

ax1.plot(tiempo, S1, '-', color=colors['R1'], lw=1.5, label=r'Regla 1: $\Delta m = 1$')
ax1.plot(tiempo, S2, '-', color=colors['R2'], lw=1.5, label=r'Regla 2: $\Delta m = \nu \cdot \bar{m}_{ij}$')
ax1.plot(tiempo, S3, '-', color=colors['R3'], lw=1.5, label=r'Regla 3: $\Delta m = \nu \cdot T$')

# Nota: El valor de saturación depende de n_bins y m_max (ver Anexo Entropía)
# Lo importante es que TODAS las reglas convergen al MISMO valor

ax1.set_xlabel(r'Tiempo (transacciones)', fontsize=14)
ax1.set_ylabel(r'Entropía $S$', fontsize=14)
ax1.set_title('Evolución de la Entropía: Comparación de Reglas', fontsize=16, fontweight='bold')
ax1.set_xlim(0, tmax)
ax1.set_ylim(0, 4.5)
ax1.legend(fontsize=11, frameon=False, loc='lower right')
ax1.grid(True, color='gray', ls=':', lw=0.5, alpha=0.4)
fig1.tight_layout()

# --- FIGURA 2: Réplica del paper (escalas reajustadas) ---
# Regla 1 necesita ~500x más tiempo para termalizar
print("Simulando Regla 1 con escala temporal extendida...")
factor_escala = 500
tmax_R1 = tmax * factor_escala
S1_larga = entropia_evol(N, M, tmax_R1, puntos, 1)

fig2, ax2 = plt.subplots(figsize=(8, 6))

ax2.plot(tiempo, S3, '-', color=colors['R3'], lw=2, label=r'Regla 3: $\Delta m = \nu \cdot T$')
ax2.plot(tiempo, S1_larga, '-', color=colors['R1'], lw=2, label=r'Regla 1: $\Delta m = 1$ (tiempo $\times 500$)')

ax2.set_xlabel(r'Tiempo (unidades reescaladas)', fontsize=14)
ax2.set_ylabel(r'Entropía $S$', fontsize=14)
ax2.set_title('Termalización: Regla 1 vs Regla 3', fontsize=16, fontweight='bold')
ax2.set_xlim(0, tmax)
ax2.set_ylim(0, 4.5)
ax2.legend(fontsize=11, frameon=False, loc='lower right')
ax2.grid(True, color='gray', ls=':', lw=0.5, alpha=0.4)

# Anotación
ax2.annotate('Regla 1 requiere\n~500× más tiempo', 
             xy=(1200, 2.5), fontsize=11, ha='center',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

fig2.tight_layout()

plt.show()
print("Listo.")
