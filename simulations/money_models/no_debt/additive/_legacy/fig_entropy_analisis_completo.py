# fig_entropy_analisis_completo.py
# Análisis de los factores que afectan la entropía calculada:
# 1. Número de bins
# 2. Tamaño del sistema N (efectos de tamaño finito)
# 3. Convergencia al límite termodinámico
#
# Incluye fórmulas teóricas exactas para comparación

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
    """
    Entropía diferencial de P(m) = (1/T)exp(-m/T): S_diff = 1 + ln(T)
    Este es el límite N→∞.
    """
    return 1 + np.log(T)

def entropia_diferencial_exacta(N, M):
    """
    Entropía diferencial EXACTA para la distribución de tamaño finito:
    P(m) = (N-1)/M * (1 - m/M)^(N-2)
    
    S_diff = ln(M/(N-1)) + (N-2)/(N-1)
    
    Derivación: ver Anexo de la memoria.
    """
    if N <= 1:
        return 0
    return np.log(M / (N - 1)) + (N - 2) / (N - 1)

def entropia_boltzmann_microcanonica(N, M_discreto):
    """
    Entropía de Boltzmann: S_B = ln(W) donde W = C(M+N-1, N-1)
    (número de formas de distribuir M unidades entre N agentes)
    """
    log_W = gammaln(M_discreto + N) - gammaln(M_discreto + 1) - gammaln(N)
    return log_W

# =============================================================================
# SIMULACIÓN
# =============================================================================

@njit
def simular_equilibrio(N, M, n_equil, n_muestras, pasos_entre):
    """Simula equilibrio con Regla 3 y devuelve todas las muestras."""
    T = M / N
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

def calcular_entropia(muestras, n_bins, m_max):
    """Calcula entropía de Shannon del histograma."""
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
    
    T = 100  # Temperatura fija para todos los análisis
    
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
    
    fig1, ax1 = plt.subplots(figsize=(7, 5))
    ax1.plot(bins_array, S_sim_bins, 'o-', color='#1f77b4', lw=2, ms=8)
    ax1.set_xlabel('Número de bins', fontsize=13)
    ax1.set_ylabel(r'Entropía de Shannon $S$', fontsize=13)
    ax1.set_title('Dependencia de $S$ con la discretización', fontsize=14, fontweight='bold')
    ax1.set_xscale('log')
    ax1.grid(True, color='gray', ls=':', lw=0.5, alpha=0.4)
    fig1.tight_layout()
    
    # =========================================================================
    # FIGURA 2: Efecto del tamaño del sistema N
    # =========================================================================
    print("\n[FIGURA 2] Efecto del tamaño del sistema N...")
    
    N_array = np.array([10, 20, 50, 100, 200, 500, 1000])
    n_bins_fijo = 200
    m_max_fijo = 6 * T
    
    S_exacta_diff = []  # Entropía diferencial exacta (teórica)
    S_sim_N = []        # Simulación
    
    for N in N_array:
        M = N * T
        
        # Teórica exacta
        S_ex = entropia_diferencial_exacta(N, M)
        S_exacta_diff.append(S_ex)
        
        # Simulación
        print(f"    N={N}...")
        muestras_N = simular_equilibrio(N, M, N*500, 100, N*5)
        S_sim = calcular_entropia(muestras_N, n_bins_fijo, m_max_fijo)
        S_sim_N.append(S_sim)
    
    S_limite = entropia_diferencial_exponencial(T)
    
    fig2, ax2 = plt.subplots(figsize=(7, 5))
    ax2.plot(N_array, S_exacta_diff, '^-', color='#2ca02c', lw=2, ms=8, 
             label=r'Diferencial exacta')
    ax2.plot(N_array, S_sim_N, 's--', color='#d62728', lw=2, ms=8, 
             label=f'Shannon (simulación, {n_bins_fijo} bins)')
    ax2.axhline(S_limite, color='k', ls=':', lw=2, 
                label=rf'Límite $N\to\infty$: ${S_limite:.2f}$')
    
    ax2.set_xlabel('Número de agentes $N$', fontsize=13)
    ax2.set_ylabel('Entropía $S$', fontsize=13)
    ax2.set_title('Comparación: Entropía diferencial vs Shannon', fontsize=14, fontweight='bold')
    ax2.set_xscale('log')
    ax2.legend(fontsize=10, frameon=False, loc='upper left')
    ax2.grid(True, color='gray', ls=':', lw=0.5, alpha=0.4)
    fig2.tight_layout()
    
    # =========================================================================
    # FIGURA 3: Convergencia al límite termodinámico (Boltzmann)
    # =========================================================================
    print("\n[FIGURA 3] Convergencia al límite termodinámico...")
    
    N_array_large = np.array([10, 50, 100, 500, 1000, 5000])
    
    S_boltz_por_N = []
    S_exacta_por_N = []
    
    for N in N_array_large:
        M_disc = int(N * T)
        
        # Entropía de Boltzmann por agente
        S_B = entropia_boltzmann_microcanonica(N, M_disc)
        S_boltz_por_N.append(S_B / N)
        
        # Entropía diferencial exacta
        S_ex = entropia_diferencial_exacta(N, N * T)
        S_exacta_por_N.append(S_ex)
        
        print(f"    N={N}: S_B/N={S_B/N:.3f}, S_exacta={S_ex:.3f}")
    
    fig3, ax3 = plt.subplots(figsize=(7, 5))
    ax3.plot(N_array_large, S_boltz_por_N, 'o-', color='#1f77b4', lw=2, ms=8,
             label=r'$S_B/N = \ln W / N$')
    ax3.plot(N_array_large, S_exacta_por_N, '^-', color='#2ca02c', lw=2, ms=8,
             label=r'Exacta continua')
    ax3.axhline(S_limite, color='k', ls=':', lw=2,
                label=rf'$1 + \ln T = {S_limite:.2f}$')
    
    ax3.set_xlabel('Número de agentes $N$', fontsize=13)
    ax3.set_ylabel('Entropía por agente $S/N$', fontsize=13)
    ax3.set_title('Convergencia al límite termodinámico', fontsize=14, fontweight='bold')
    ax3.set_xscale('log')
    ax3.legend(fontsize=10, frameon=False, loc='lower right')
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
    print("FÓRMULAS TEÓRICAS CLAVE (para la memoria):")
    print("="*60)
    print(f"""
1. ENTROPÍA DIFERENCIAL (límite N→∞):
   S_diff = 1 + ln(T) = {S_limite:.4f}  (con T={T})

2. ENTROPÍA EXACTA TAMAÑO FINITO:
   S_exacta(N,M) = ln(M/(N-1)) + (N-2)/(N-1)
   
   Ejemplos:
   - N=10:  S = {entropia_diferencial_exacta(10, 10*T):.4f}
   - N=100: S = {entropia_diferencial_exacta(100, 100*T):.4f}
   - N=500: S = {entropia_diferencial_exacta(500, 500*T):.4f}

3. ENTROPÍA DE BOLTZMANN (microcanónica):
   S_B = ln(W) donde W = C(M+N-1, N-1)
   
   En el límite termodinámico: S_B/N → 1 + ln(T)
""")
