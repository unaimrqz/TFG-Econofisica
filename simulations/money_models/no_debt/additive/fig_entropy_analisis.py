# fig_entropy_analisis_completo_v3.py
# Análisis de los factores que afectan la entropía calculada
# VERSIÓN FINAL con explicaciones correctas

import numpy as np
import matplotlib.pyplot as plt
from numba import njit
from scipy.special import gammaln

# --- ESTILO CIENTÍFICO ---
import matplotlib
matplotlib.rcParams['text.usetex'] = False
plt.rc('font', family='serif', size=12)
plt.rc('mathtext', fontset='cm')

# =============================================================================
# FUNCIONES TEÓRICAS
# =============================================================================

def entropia_diferencial_exponencial(T):
    """Entropía diferencial de P(m) = (1/T)exp(-m/T): S = 1 + ln(T)"""
    return 1 + np.log(T)

def entropia_shannon_teorica_discretizada(N, M, n_bins, m_max):
    """
    Entropía de Shannon de la distribución EXACTA de tamaño finito,
    discretizada con los MISMOS bins que la simulación.
    """
    dm = m_max / n_bins
    m_centers = (np.arange(n_bins) + 0.5) * dm
    
    P_density = np.zeros(n_bins)
    mask = m_centers < M
    P_density[mask] = (N - 1) / M * (1 - m_centers[mask] / M) ** (N - 2)
    
    P_k = P_density * dm
    P_k = P_k / np.sum(P_k)
    
    P_valid = P_k[P_k > 0]
    return -np.sum(P_valid * np.log(P_valid))

def entropia_boltzmann_por_agente(N, M_discreto):
    """S_B/N = ln(W)/N donde W = C(M+N-1, N-1)"""
    log_W = gammaln(M_discreto + N) - gammaln(M_discreto + 1) - gammaln(N)
    return log_W / N

# =============================================================================
# SIMULACIÓN
# =============================================================================

@njit
def simular_equilibrio(N, M, n_equil, n_muestras, pasos_entre):
    T = M / N
    dinero = np.full(N, T, dtype=np.float64)
    
    for _ in range(n_equil):
        i = np.random.randint(0, N)
        j = np.random.randint(0, N)
        while i == j:
            j = np.random.randint(0, N)
        delta_m = np.random.random() * T
        if dinero[i] >= delta_m:
            dinero[i] -= delta_m
            dinero[j] += delta_m
    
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

def calcular_entropia(muestras, n_bins, m_max):
    hist, _ = np.histogram(muestras, bins=n_bins, range=(0, m_max))
    P = hist / np.sum(hist)
    P_valid = P[P > 0]
    return -np.sum(P_valid * np.log(P_valid))

# =============================================================================
# EJECUCIÓN
# =============================================================================

if __name__ == "__main__":
    print("="*60)
    print("ANÁLISIS DE FACTORES QUE AFECTAN LA ENTROPÍA")
    print("="*60)
    
    T = 100
    S_limite = entropia_diferencial_exponencial(T)  # 1 + ln(100) ≈ 5.605
    
    # =========================================================================
    # FIGURA 1: Efecto del número de bins
    # =========================================================================
    print("\n[FIGURA 1] Efecto del número de bins...")
    
    N_ref = 500
    M_ref = N_ref * T
    m_max = 6 * T
    
    bins_array = np.array([20, 50, 100, 200, 500, 1000])
    
    print("  Simulando equilibrio...")
    muestras = simular_equilibrio(N_ref, M_ref, N_ref*500, 100, N_ref*10)
    
    S_sim_bins = []
    for n_bins in bins_array:
        S = calcular_entropia(muestras, n_bins, m_max)
        S_sim_bins.append(S)
        print(f"    n_bins={n_bins}: S={S:.3f}")
    
    # Ajuste teórico: S ≈ ln(n_bins) + constante
    # Para exponencial discreta: S_Shannon ≈ S_diff + ln(n_bins * Δm_eff / m_max)
    log_bins = np.log(bins_array)
    coef = np.polyfit(log_bins, S_sim_bins, 1)
    S_ajuste = coef[0] * log_bins + coef[1]
    
    fig1, ax1 = plt.subplots(figsize=(7, 5))
    ax1.plot(bins_array, S_sim_bins, 'o', color='#1f77b4', ms=10, label='Simulación')
    ax1.plot(bins_array, S_ajuste, '--', color='#1f77b4', lw=2, 
             label=rf'Ajuste: $S \approx {coef[0]:.2f} \ln(n_{{bins}}) + {coef[1]:.2f}$')
    
    ax1.set_xlabel('Número de bins', fontsize=13)
    ax1.set_ylabel(r'Entropía de Shannon $S$', fontsize=13)
    ax1.set_title(r'Efecto de la discretización ($N=500$, $T=100$)', fontsize=14, fontweight='bold')
    ax1.set_xscale('log')
    ax1.legend(fontsize=10, frameon=False, loc='lower right')
    ax1.grid(True, color='gray', ls=':', lw=0.5, alpha=0.4)
    fig1.tight_layout()
    
    # =========================================================================
    # FIGURA 2: Efecto del tamaño N - COMPARACIÓN JUSTA
    # =========================================================================
    print("\n[FIGURA 2] Efecto del tamaño del sistema N...")
    
    N_array = np.array([10, 20, 50, 100, 200, 500, 1000])
    n_bins_fijo = 200
    m_max_fijo = 6 * T
    
    S_teorica_discreta = []
    S_sim_N = []
    
    for N in N_array:
        M = N * T
        
        S_teo = entropia_shannon_teorica_discretizada(N, M, n_bins_fijo, m_max_fijo)
        S_teorica_discreta.append(S_teo)
        
        print(f"    N={N}...")
        muestras_N = simular_equilibrio(N, M, N*500, 100, N*5)
        S_sim = calcular_entropia(muestras_N, n_bins_fijo, m_max_fijo)
        S_sim_N.append(S_sim)
        
        print(f"      Teórica={S_teo:.3f}, Simulación={S_sim:.3f}")
    
    # Calcular límite termodinámico discretizado (N→∞, exponencial)
    S_limite_discretizado = entropia_shannon_teorica_discretizada(10000, 10000*T, n_bins_fijo, m_max_fijo)
    
    fig2, ax2 = plt.subplots(figsize=(7, 5))
    ax2.plot(N_array, S_teorica_discreta, '^-', color='#2ca02c', lw=2, ms=8, 
             label='Teoría exacta (tamaño finito)')
    ax2.plot(N_array, S_sim_N, 's--', color='#d62728', lw=2, ms=8, 
             label='Simulación Monte Carlo')
    ax2.axhline(S_limite_discretizado, color='k', ls=':', lw=2, 
                label=rf'Límite $N\to\infty$ (discretizado): ${S_limite_discretizado:.2f}$')
    
    ax2.set_xlabel('Número de agentes $N$', fontsize=13)
    ax2.set_ylabel(r'Entropía de Shannon $S$', fontsize=13)
    ax2.set_title(rf'Efectos de tamaño finito ($n_{{bins}}={n_bins_fijo}$, $T={int(T)}$)', 
                  fontsize=14, fontweight='bold')
    ax2.set_xscale('log')
    ax2.legend(fontsize=10, frameon=False, loc='lower right')
    ax2.grid(True, color='gray', ls=':', lw=0.5, alpha=0.4)
    fig2.tight_layout()
    
    # =========================================================================
    # FIGURA 3: Convergencia al límite termodinámico (Boltzmann)
    # =========================================================================
    print("\n[FIGURA 3] Convergencia al límite termodinámico...")
    
    N_array_large = np.array([10, 50, 100, 500, 1000, 5000])
    
    S_boltz_por_N = []
    
    for N in N_array_large:
        M_disc = int(N * T)
        S_B_N = entropia_boltzmann_por_agente(N, M_disc)
        S_boltz_por_N.append(S_B_N)
        print(f"    N={N}: S_B/N={S_B_N:.4f}")
    
    fig3, ax3 = plt.subplots(figsize=(7, 5))
    ax3.plot(N_array_large, S_boltz_por_N, 'o-', color='#1f77b4', lw=2, ms=8,
             label=r'$S_B/N = \ln W / N$')
    ax3.axhline(S_limite, color='k', ls=':', lw=2,
                label=rf'Límite $N\to\infty$: $1 + \ln T = {S_limite:.2f}$')
    
    ax3.set_xlabel('Número de agentes $N$', fontsize=13)
    ax3.set_ylabel(r'Entropía por agente $S_B/N$', fontsize=13)
    ax3.set_title('Convergencia al límite termodinámico', fontsize=14, fontweight='bold')
    ax3.set_xscale('log')
    ax3.legend(fontsize=11, frameon=False, loc='lower right')
    ax3.grid(True, color='gray', ls=':', lw=0.5, alpha=0.4)
    fig3.tight_layout()
    
    plt.show()
    
    print("\n" + "="*60)
    print("GUARDAR COMO:")
    print("  Figura 1: entropy_efecto_bins.pdf")
    print("  Figura 2: entropy_efecto_N.pdf")
    print("  Figura 3: entropy_limite_termodinamico.pdf")
    print("UBICACIÓN: results/plots/modelos_aditivos/entropy_evolution/")
    print("="*60)
    
    print("\n" + "="*60)
    print("EXPLICACIÓN DE LOS RESULTADOS:")
    print("="*60)
    print(f"""
FIGURA 1 - ¿Por qué S crece sin límite con n_bins?
-------------------------------------------------
La entropía de Shannon discreta S = -Σ P_k ln(P_k) NO converge
a la entropía diferencial cuando n_bins → ∞.

Matemáticamente: S_Shannon ≈ S_diferencial + ln(n_bins/n_eff)

donde n_eff es el número efectivo de bins ocupados.
El ajuste muestra S ≈ {coef[0]:.2f}·ln(n_bins) + {coef[1]:.2f}
(pendiente ≈ 1 confirma el comportamiento logarítmico)

FIGURA 2 - Efectos de tamaño finito
-----------------------------------
Para N pequeño, la distribución exacta P(m) = (N-1)/M·(1-m/M)^(N-2)
difiere de la exponencial. Pero cuando discretizamos con los mismos
bins, teoría y simulación COINCIDEN (verificación del código).

FIGURA 3 - Entropía de Boltzmann
--------------------------------
S_B = ln(W) donde W = C(M+N-1, N-1) es el número de microestados.
S_B/N → 1 + ln(T) = {S_limite:.3f} cuando N → ∞.
""")
