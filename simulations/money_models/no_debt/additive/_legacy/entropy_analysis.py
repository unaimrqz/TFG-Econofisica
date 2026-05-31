# entropy_analysis.py
# Análisis completo de la entropía: efectos de discretización, tamaño finito y teoría exacta
# 
# Este script investiga:
# 1. Entropía de Shannon discreta vs entropía diferencial continua
# 2. Efecto del número de bins en el valor de saturación
# 3. Efecto del rango del histograma
# 4. Entropía teórica exacta para distribución de tamaño finito
# 5. Conexión con el formalismo de Boltzmann (multiplicidad W)

import numpy as np
import matplotlib.pyplot as plt
from numba import njit
from scipy.special import gammaln

# --- ESTILO GRÁFICO CIENTÍFICO ---
import matplotlib
matplotlib.rcParams['text.usetex'] = False
plt.rc('font', family='serif', size=12)
plt.rc('mathtext', fontset='cm')

# =============================================================================
# PARTE 1: TEORÍA DE LA ENTROPÍA
# =============================================================================

def entropia_diferencial_exponencial(T):
    """
    Entropía diferencial de una distribución exponencial P(m) = (1/T)exp(-m/T).
    
    S_diff = -∫ P(m) ln P(m) dm = 1 + ln(T)
    
    Nota: Esta es la entropía continua, NO es directamente comparable con
    la entropía de Shannon discreta calculada en simulaciones.
    """
    return 1 + np.log(T)


def entropia_shannon_exponencial_discretizada(T, n_bins, m_max):
    """
    Entropía de Shannon para una exponencial discretizada en bins.
    
    Si dividimos [0, m_max] en n_bins de ancho Δm = m_max/n_bins,
    la probabilidad en cada bin es:
    
    P_k = ∫_{m_k}^{m_k + Δm} (1/T)exp(-m/T) dm = exp(-m_k/T) - exp(-(m_k+Δm)/T)
        = exp(-m_k/T) * (1 - exp(-Δm/T))
    
    La entropía de Shannon es: S = -Σ P_k ln(P_k)
    """
    dm = m_max / n_bins
    m_k = np.arange(n_bins) * dm  # Bordes inferiores de los bins
    
    # Probabilidad en cada bin (integral de la exponencial)
    P_k = np.exp(-m_k / T) * (1 - np.exp(-dm / T))
    
    # Normalizar (puede no sumar 1 si m_max es finito)
    P_k = P_k / np.sum(P_k)
    
    # Entropía de Shannon
    P_valid = P_k[P_k > 0]
    S = -np.sum(P_valid * np.log(P_valid))
    
    return S


def entropia_tamanio_finito_exacta(N, M):
    """
    Entropía teórica EXACTA para la distribución de tamaño finito.
    
    La distribución exacta es: P(m) = (N-1)/M * (1 - m/M)^(N-2)
    
    La entropía diferencial de esta distribución es:
    S_diff = -∫_0^M P(m) ln P(m) dm
    
    Usando el cambio u = 1 - m/M:
    S_diff = -∫_0^1 (N-1)(u)^(N-2) * ln[(N-1)/M * u^(N-2)] * M du
           = -ln[(N-1)/M] - (N-2) * ∫_0^1 (N-1) u^(N-2) ln(u) du
    
    La integral ∫_0^1 u^(N-2) ln(u) du = -1/(N-1)^2 (para N > 1)
    
    Por tanto:
    S_diff = ln(M/(N-1)) + (N-2)/(N-1)
    
    En el límite N→∞ con T=M/N fijo:
    S_diff → ln(T) + 1 (que es la entropía de la exponencial)
    """
    if N <= 1:
        return 0
    return np.log(M / (N - 1)) + (N - 2) / (N - 1)


def entropia_tamanio_finito_discretizada(N, M, n_bins, m_max):
    """
    Entropía de Shannon para la distribución exacta de tamaño finito,
    discretizada en bins.
    
    P(m) = (N-1)/M * (1 - m/M)^(N-2) para m ∈ [0, M]
    """
    dm = m_max / n_bins
    m_centers = (np.arange(n_bins) + 0.5) * dm
    
    # Distribución exacta evaluada en centros de bins
    mask = m_centers < M
    P_density = np.zeros(n_bins)
    P_density[mask] = (N - 1) / M * (1 - m_centers[mask] / M) ** (N - 2)
    
    # Probabilidad en cada bin (aproximación: densidad * ancho)
    P_k = P_density * dm
    P_k = P_k / np.sum(P_k)  # Normalizar
    
    # Entropía de Shannon
    P_valid = P_k[P_k > 0]
    S = -np.sum(P_valid * np.log(P_valid))
    
    return S


# =============================================================================
# PARTE 2: SIMULACIÓN
# =============================================================================

@njit
def simular_equilibrio(N, M, n_equil, n_muestras, pasos_entre):
    """
    Simula el modelo con Regla 3 y devuelve distribución en equilibrio.
    """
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


def calcular_entropia_simulacion(muestras, n_bins, m_max):
    """
    Calcula entropía de Shannon de las muestras usando histograma.
    """
    hist, _ = np.histogram(muestras, bins=n_bins, range=(0, m_max))
    P_k = hist / np.sum(hist)
    P_valid = P_k[P_k > 0]
    S = -np.sum(P_valid * np.log(P_valid))
    return S


# =============================================================================
# PARTE 3: ANÁLISIS Y GRÁFICAS
# =============================================================================

if __name__ == "__main__":
    print("="*60)
    print("ANÁLISIS COMPLETO DE LA ENTROPÍA EN MODELOS DE DINERO")
    print("="*60)
    
    # Parámetros base
    T = 100  # Temperatura (dinero medio por agente)
    N_ref = 500
    M_ref = N_ref * T
    
    # --- FIGURA 1: Efecto del número de bins ---
    print("\n[1] Efecto del número de bins...")
    
    bins_array = np.array([10, 20, 50, 100, 200, 500, 1000])
    m_max_fijo = 6 * T  # Rango fijo = 6T
    
    S_teorica_bins = []
    S_sim_bins = []
    
    # Simular una vez y usar para diferentes bins
    print("    Simulando equilibrio...")
    muestras = simular_equilibrio(N_ref, M_ref, N_ref*1000, 100, N_ref*10)
    
    for n_bins in bins_array:
        # Teórica (exponencial discretizada)
        S_teo = entropia_shannon_exponencial_discretizada(T, n_bins, m_max_fijo)
        S_teorica_bins.append(S_teo)
        
        # Simulación
        S_sim = calcular_entropia_simulacion(muestras, n_bins, m_max_fijo)
        S_sim_bins.append(S_sim)
    
    fig1, ax1 = plt.subplots(figsize=(8, 6))
    ax1.plot(bins_array, S_teorica_bins, 'b-o', lw=2, ms=8, label='Teórica (exponencial)')
    ax1.plot(bins_array, S_sim_bins, 'r--s', lw=2, ms=8, label='Simulación')
    ax1.axhline(entropia_diferencial_exponencial(T), color='k', ls=':', lw=2, 
                label=f'Diferencial: $1 + \\ln T = {entropia_diferencial_exponencial(T):.2f}$')
    
    ax1.set_xlabel('Número de bins', fontsize=14)
    ax1.set_ylabel('Entropía $S$', fontsize=14)
    ax1.set_title('Efecto del Número de Bins en la Entropía', fontsize=16, fontweight='bold')
    ax1.set_xscale('log')
    ax1.legend(fontsize=11, frameon=False)
    ax1.grid(True, color='gray', ls=':', lw=0.5, alpha=0.4)
    fig1.tight_layout()
    
    # --- FIGURA 2: Efecto del rango m_max ---
    print("\n[2] Efecto del rango del histograma...")
    
    m_max_array = np.array([2, 3, 4, 5, 6, 8, 10]) * T
    n_bins_fijo = 200
    
    S_teorica_rango = []
    S_sim_rango = []
    
    for m_max in m_max_array:
        S_teo = entropia_shannon_exponencial_discretizada(T, n_bins_fijo, m_max)
        S_teorica_rango.append(S_teo)
        
        S_sim = calcular_entropia_simulacion(muestras, n_bins_fijo, m_max)
        S_sim_rango.append(S_sim)
    
    fig2, ax2 = plt.subplots(figsize=(8, 6))
    ax2.plot(m_max_array/T, S_teorica_rango, 'b-o', lw=2, ms=8, label='Teórica (exponencial)')
    ax2.plot(m_max_array/T, S_sim_rango, 'r--s', lw=2, ms=8, label='Simulación')
    ax2.axhline(entropia_diferencial_exponencial(T), color='k', ls=':', lw=2,
                label=f'Diferencial: $1 + \\ln T$')
    
    ax2.set_xlabel(r'Rango del histograma ($m_{max}/T$)', fontsize=14)
    ax2.set_ylabel('Entropía $S$', fontsize=14)
    ax2.set_title('Efecto del Rango del Histograma en la Entropía', fontsize=16, fontweight='bold')
    ax2.legend(fontsize=11, frameon=False)
    ax2.grid(True, color='gray', ls=':', lw=0.5, alpha=0.4)
    fig2.tight_layout()
    
    # --- FIGURA 3: Efecto del tamaño del sistema N ---
    print("\n[3] Efecto del tamaño finito N...")
    
    N_array = np.array([5, 10, 20, 50, 100, 200, 500, 1000])
    n_bins_fijo = 200
    m_max_fijo = 6 * T
    
    S_exacta_N = []
    S_exacta_discreta_N = []
    S_sim_N = []
    
    for N in N_array:
        M = N * T
        
        # Entropía diferencial exacta (fórmula analítica)
        S_exacta = entropia_tamanio_finito_exacta(N, M)
        S_exacta_N.append(S_exacta)
        
        # Entropía exacta discretizada
        S_exacta_disc = entropia_tamanio_finito_discretizada(N, M, n_bins_fijo, m_max_fijo)
        S_exacta_discreta_N.append(S_exacta_disc)
        
        # Simulación
        print(f"    N={N}...")
        muestras_N = simular_equilibrio(N, M, N*500, 200, N*5)
        S_sim = calcular_entropia_simulacion(muestras_N, n_bins_fijo, m_max_fijo)
        S_sim_N.append(S_sim)
    
    fig3, ax3 = plt.subplots(figsize=(8, 6))
    ax3.plot(N_array, S_exacta_N, 'g-^', lw=2, ms=8, label='Exacta continua: $\\ln(M/(N-1)) + (N-2)/(N-1)$')
    ax3.plot(N_array, S_exacta_discreta_N, 'b-o', lw=2, ms=8, label='Exacta discretizada')
    ax3.plot(N_array, S_sim_N, 'r--s', lw=2, ms=8, label='Simulación')
    ax3.axhline(entropia_diferencial_exponencial(T), color='k', ls=':', lw=2,
                label=f'Límite $N\\to\\infty$: $1 + \\ln T$')
    
    ax3.set_xlabel('Número de agentes $N$', fontsize=14)
    ax3.set_ylabel('Entropía $S$', fontsize=14)
    ax3.set_title('Efectos de Tamaño Finito en la Entropía', fontsize=16, fontweight='bold')
    ax3.set_xscale('log')
    ax3.legend(fontsize=10, frameon=False, loc='lower right')
    ax3.grid(True, color='gray', ls=':', lw=0.5, alpha=0.4)
    fig3.tight_layout()
    
    # --- FIGURA 4: Comparación con multiplicidad de Boltzmann ---
    print("\n[4] Conexión con la multiplicidad de Boltzmann...")
    
    # Para un sistema con N agentes y M unidades discretas de dinero,
    # la multiplicidad (número de microestados) es:
    # W = C(M + N - 1, N - 1) = (M + N - 1)! / (M! (N-1)!)
    # 
    # La entropía de Boltzmann es S_B = ln(W)
    # Usando Stirling: ln(n!) ≈ n ln(n) - n
    
    def entropia_boltzmann_microcanonica(N, M_discreto):
        """
        Entropía de Boltzmann para M unidades discretas entre N agentes.
        S_B = ln(W) donde W = C(M+N-1, N-1)
        """
        # Usando logaritmo de gamma para evitar overflow
        log_W = gammaln(M_discreto + N) - gammaln(M_discreto + 1) - gammaln(N)
        return log_W
    
    # Comparar para diferentes N con M = N*T (T fijo)
    N_array_boltz = np.array([10, 50, 100, 500, 1000, 5000])
    S_boltz = []
    S_boltz_por_agente = []
    S_exacta_continua = []
    
    for N in N_array_boltz:
        M_disc = int(N * T)  # M discreto
        S_B = entropia_boltzmann_microcanonica(N, M_disc)
        S_boltz.append(S_B)
        S_boltz_por_agente.append(S_B / N)
        
        S_ex = entropia_tamanio_finito_exacta(N, N * T)
        S_exacta_continua.append(S_ex)
    
    fig4, (ax4a, ax4b) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Panel izquierdo: Entropía total
    ax4a.plot(N_array_boltz, S_boltz, 'b-o', lw=2, ms=8, label='$S_B = \\ln W$ (Boltzmann)')
    ax4a.plot(N_array_boltz, np.array(N_array_boltz) * (1 + np.log(T)), 'k--', lw=2,
              label=f'$N(1 + \\ln T)$ (límite termod.)')
    ax4a.set_xlabel('Número de agentes $N$', fontsize=14)
    ax4a.set_ylabel('Entropía total $S$', fontsize=14)
    ax4a.set_title('Entropía de Boltzmann', fontsize=14, fontweight='bold')
    ax4a.legend(fontsize=11, frameon=False)
    ax4a.grid(True, color='gray', ls=':', lw=0.5, alpha=0.4)
    
    # Panel derecho: Entropía por agente
    ax4b.plot(N_array_boltz, S_boltz_por_agente, 'b-o', lw=2, ms=8, label='$S_B/N$')
    ax4b.plot(N_array_boltz, S_exacta_continua, 'g-^', lw=2, ms=8, label='Exacta continua')
    ax4b.axhline(1 + np.log(T), color='k', ls=':', lw=2, label=f'$1 + \\ln T = {1+np.log(T):.2f}$')
    ax4b.set_xlabel('Número de agentes $N$', fontsize=14)
    ax4b.set_ylabel('Entropía por agente $S/N$', fontsize=14)
    ax4b.set_title('Convergencia al Límite Termodinámico', fontsize=14, fontweight='bold')
    ax4b.set_xscale('log')
    ax4b.legend(fontsize=11, frameon=False)
    ax4b.grid(True, color='gray', ls=':', lw=0.5, alpha=0.4)
    
    fig4.tight_layout()
    
    # --- RESUMEN NUMÉRICO ---
    print("\n" + "="*60)
    print("RESUMEN DE RESULTADOS")
    print("="*60)
    print(f"\nParámetros base: T = {T}, N_ref = {N_ref}")
    print(f"\nEntropía diferencial (N→∞): S_diff = 1 + ln(T) = {entropia_diferencial_exponencial(T):.4f}")
    print(f"\nEfecto de discretización (n_bins={n_bins_fijo}, m_max={m_max_fijo}):")
    print(f"  - S_Shannon(exponencial) = {entropia_shannon_exponencial_discretizada(T, n_bins_fijo, m_max_fijo):.4f}")
    print(f"\nEfecto de tamaño finito (N={N_ref}):")
    print(f"  - S_exacta_continua = ln(M/(N-1)) + (N-2)/(N-1) = {entropia_tamanio_finito_exacta(N_ref, M_ref):.4f}")
    print(f"  - S_exacta_discretizada = {entropia_tamanio_finito_discretizada(N_ref, M_ref, n_bins_fijo, m_max_fijo):.4f}")
    
    plt.show()
    print("\nListo.")
