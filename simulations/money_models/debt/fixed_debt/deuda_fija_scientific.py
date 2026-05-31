# deuda_fija_scientific.py
# Distribución del modelo con deuda fija - muestra exponencial desplazada
# ESTILO CIENTÍFICO - Solo muestra, NO guarda automáticamente

import numpy as np
import matplotlib.pyplot as plt
from numba import njit

# --- ESTILO GRÁFICO CIENTÍFICO ---
import matplotlib
matplotlib.rcParams['text.usetex'] = False
plt.rc('font', family='serif', size=12)
plt.rc('mathtext', fontset='cm')

# --- PARÁMETROS ---
numero_agentes = 1000
dinero_total = 1e6
temperatura = dinero_total / numero_agentes  # T = 1000
deuda_maxima = 500  # m_d

# Simulación
transacciones_equilibrio = 500_000
n_muestras = 2000
pasos_entre_muestras = 500
transacciones_totales = transacciones_equilibrio + (n_muestras * pasos_entre_muestras)

# --- SIMULACIÓN ---
@njit
def simular_deuda_fija(n_agentes, M_total, m_d, trans_totales, trans_eq, 
                        pasos_muestreo, n_muestras):
    """Modelo con deuda fija (Regla 3)"""
    dinero = np.full(n_agentes, M_total / n_agentes, dtype=np.float64)
    
    # Histograma
    dinero_max = (M_total / n_agentes) * 5
    n_bins = 80
    bordes = np.linspace(-m_d, dinero_max, n_bins + 1)
    histograma = np.zeros(n_bins, dtype=np.float64)
    muestras = 0
    
    delta_max = M_total / n_agentes  # Regla 3
    
    for t in range(trans_totales):
        # Elegir par
        i = np.random.randint(0, n_agentes)
        j = np.random.randint(0, n_agentes)
        while i == j:
            j = np.random.randint(0, n_agentes)
        
        # Regla 3: delta aleatorio
        delta = np.random.rand() * delta_max
        
        # Verificar límite de deuda
        if dinero[i] - delta >= -m_d:
            dinero[i] -= delta
            dinero[j] += delta
        
        # Muestreo
        if t >= trans_eq and (t - trans_eq) % pasos_muestreo == 0:
            h, _ = np.histogram(dinero, bins=bordes)
            histograma += h
            muestras += 1
    
    return histograma, bordes, muestras

# --- EJECUCIÓN ---
print("="*60)
print("MODELO CON DEUDA FIJA")
print("="*60)
print(f"  N = {numero_agentes}, M = {dinero_total:,.0f}")
print(f"  T = M/N = {temperatura:.0f}")
print(f"  Deuda máxima m_d = {deuda_maxima}")
print(f"  T_eff = T + m_d = {temperatura + deuda_maxima:.0f}")
print(f"  Simulando...")

hist, bordes, n_m = simular_deuda_fija(
    numero_agentes, dinero_total, deuda_maxima,
    transacciones_totales, transacciones_equilibrio, 
    pasos_entre_muestras, n_muestras
)

# Normalizar
centros = (bordes[:-1] + bordes[1:]) / 2
ancho = bordes[1] - bordes[0]
prob = hist / (numero_agentes * n_m * ancho)

print(f"  Muestras: {n_m}")
print("\nGenerando figura...")

# --- FIGURA ---
fig, ax = plt.subplots(figsize=(8, 6))

color_sim = '#1f77b4'
color_teo = '#d62728'

# Simulación (step histogram)
mask = prob > 0
ax.step(centros[mask], prob[mask], where='mid', lw=1.5, color=color_sim, 
        label='Simulación')
ax.fill_between(centros[mask], prob[mask], step='mid', color=color_sim, alpha=0.15)

# Teoría: P(m) = (1/T_eff) * exp(-(m + m_d)/T_eff)
T_eff = temperatura + deuda_maxima
m_teo = np.linspace(-deuda_maxima, centros[mask][-1], 200)
P_teo = (1/T_eff) * np.exp(-(m_teo + deuda_maxima) / T_eff)
ax.plot(m_teo, P_teo, '--', lw=2.5, color=color_teo, 
        label=f'Teoría: $T_{{eff}} = T + m_d = {T_eff:.0f}$')

# Línea vertical en m=0
ax.axvline(0, ls=':', lw=1, color='gray', alpha=0.6)

# Configuración
ax.set_xlabel(r'Dinero ($m$)', fontsize=14)
ax.set_ylabel(r'Densidad de Probabilidad $P(m)$', fontsize=14)
ax.set_title(r'Modelo con Deuda Fija: Exponencial Desplazada', 
             fontsize=14, fontweight='bold')
ax.grid(True, color='gray', ls=':', lw=0.5, alpha=0.4)
ax.legend(fontsize=10, frameon=False, loc='upper right')
ax.set_xlim(-deuda_maxima, centros[mask][-1])

plt.tight_layout()

print("\n" + "="*60)
print("GUARDAR COMO: deuda_fija_distribucion.pdf")
print("UBICACIÓN: results/plots/deuda/fixed_debt/")
print("COPIAR A: docs/Memoria_TFG_v2/figures/")
print("="*60)

plt.show()
