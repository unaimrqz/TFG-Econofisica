# finite_size_stirling.py
# Comparación de efectos de tamaño finito: Simulación vs Teoría Exacta vs Boltzmann
# Usa Regla 3: delta_m = nu * T (más rápida termalización que Regla 1)
# La fórmula exacta P(m) = (N-1)/M * (1 - m/M)^(N-2) emerge del volumen del Símplex

import numpy as np
import matplotlib.pyplot as plt
from numba import njit

# --- ESTILO GRÁFICO CIENTÍFICO ---
import matplotlib
matplotlib.rcParams['text.usetex'] = False
plt.rc('font', family='serif', size=12)
plt.rc('mathtext', fontset='cm')

# --- PARÁMETROS ---
temperatura = 100       # T = M/N constante para todos los casos
configs_N = [5, 50, 5000]
n_muestras = 10000      # Muestras por caso (Regla 3 converge rápido)
pasos_entre_muestras = 1000  # Sin decorrelación extra, Regla 3 mezcla bien

# --- FUNCIONES TEÓRICAS ---
def boltzmann(m, T):
    return (1/T) * np.exp(-m/T)

def exacta_finita(m, N, M):
    prob = np.zeros_like(m)
    mask = m < M
    prob[mask] = (N-1)/M * (1 - m[mask]/M)**(N-2)
    return prob

# --- SIMULACIÓN CON REGLA 3 ---
@njit
def simular_regla3(N, M, T, n_equil, n_muestras, pasos_entre):
    """
    Regla 3: delta_m = nu * T, donde nu ~ U(0,1)
    Termaliza mucho más rápido que Regla 1 (delta_m = 1)
    """
    dinero = np.full(N, T, dtype=np.float64)  # Todos empiezan con T = M/N
    bins = np.linspace(0, 600, 61)
    hist = np.zeros(60, dtype=np.float64)
    
    # Termalización
    for _ in range(n_equil):
        i, j = np.random.randint(0, N), np.random.randint(0, N)
        while i == j: 
            j = np.random.randint(0, N)
        delta_m = np.random.random() * T  # Regla 3
        if dinero[i] >= delta_m:
            dinero[i] -= delta_m
            dinero[j] += delta_m
    
    # Muestreo (sin decorrelación extra)
    for _ in range(n_muestras):
        for _ in range(pasos_entre):
            i, j = np.random.randint(0, N), np.random.randint(0, N)
            while i == j: 
                j = np.random.randint(0, N)
            delta_m = np.random.random() * T  # Regla 3
            if dinero[i] >= delta_m:
                dinero[i] -= delta_m
                dinero[j] += delta_m
        h, _ = np.histogram(dinero, bins=bins)
        hist += h
    
    return hist, bins

# --- EJECUCIÓN ---
print("="*50)
print("EFECTOS DE TAMAÑO FINITO (Regla 3)")
print("="*50)

colors = ['#2ca02c', '#ff7f0e', '#1f77b4']
x_teo = np.linspace(0, 600, 500)
resultados = []

for idx, N in enumerate(configs_N):
    M = N * temperatura
    n_equil = N * 1000  # Menos termalización necesaria con Regla 3
    
    print(f"  N={N}, M={M}: {n_muestras} muestras...")
    hist, bins = simular_regla3(N, M, temperatura, n_equil, n_muestras, pasos_entre_muestras)
    
    # Normalizar a densidad de probabilidad
    width = bins[1] - bins[0]
    prob = hist / (np.sum(hist) * width)
    centers = (bins[:-1] + bins[1:]) / 2
    resultados.append({'N': N, 'centers': centers, 'prob': prob, 'color': colors[idx]})

print("Generando gráficas...")

# --- GRÁFICO LOG ---
fig1, ax1 = plt.subplots(figsize=(8, 6))
for r in resultados:
    M = r['N'] * temperatura
    ax1.plot(x_teo, exacta_finita(x_teo, r['N'], M), '-', lw=1.5, color=r['color'], label=f"Exacta $N={r['N']}$", zorder=2)
    mask = r['prob'] > 0
    ax1.plot(r['centers'][mask], r['prob'][mask], 'o', ms=5, alpha=0.6, color=r['color'], markeredgewidth=0, zorder=3)
# Boltzmann encima con guiones espaciados para que se vea sobre N=5000
ax1.plot(x_teo, boltzmann(x_teo, temperatura), color='k', ls=(0, (5, 3)), lw=1.8, label=r'Boltzmann ($N \to \infty$)', zorder=10)

ax1.set_yscale('log')
ax1.set_xlim(0, 600); ax1.set_ylim(1e-5, 2e-2)
ax1.set_xlabel(r'Dinero ($m$)', fontsize=14)
ax1.set_ylabel(r'Densidad de Probabilidad $P(m)$', fontsize=14)
ax1.set_title('Efectos de Tamaño Finito (Log)', fontsize=16, fontweight='bold')
ax1.grid(True, which='both', color='gray', ls=':', lw=0.5, alpha=0.4)
ax1.legend(fontsize=11, frameon=False)
fig1.tight_layout()

# --- GRÁFICO LINEAL ---
fig2, ax2 = plt.subplots(figsize=(8, 6))
for r in resultados:
    M = r['N'] * temperatura
    ax2.plot(x_teo, exacta_finita(x_teo, r['N'], M), '-', lw=1.5, color=r['color'], label=f"Exacta $N={r['N']}$", zorder=2)
    ax2.plot(r['centers'], r['prob'], 'o', ms=5, alpha=0.6, color=r['color'], markeredgewidth=0, zorder=3)
# Boltzmann encima con guiones espaciados para que se vea sobre N=5000
ax2.plot(x_teo, boltzmann(x_teo, temperatura), color='k', ls=(0, (5, 3)), lw=1.8, label=r'Boltzmann ($N \to \infty$)', zorder=10)

ax2.set_xlim(0, 600); ax2.set_ylim(0, 0.012)
ax2.set_xlabel(r'Dinero ($m$)', fontsize=14)
ax2.set_ylabel(r'Densidad de Probabilidad $P(m)$', fontsize=14)
ax2.set_title('Efectos de Tamaño Finito (Lineal)', fontsize=16, fontweight='bold')
ax2.grid(True, color='gray', ls=':', lw=0.5, alpha=0.4)
ax2.legend(fontsize=11, frameon=False)
fig2.tight_layout()

plt.show()
print("Listo.")
