"""Script analítico para simular un modelo termodinámico de Ahorro Fijo (Fixed Saving)."""

import sys
from pathlib import Path

# njit: Compilador "Just-In-Time" para aceleración extrema C++.
from numba import njit
import numpy as np

try:
    import utils.figure_style as fs
except ModuleNotFoundError:
    repo_root = Path(__file__).resolve().parent
    while not (repo_root / "utils").exists() and repo_root.parent != repo_root:
        repo_root = repo_root.parent
    sys.path.insert(0, str(repo_root))
    import utils.figure_style as fs

# --- LOCALIZACION ---
CARPETA_ACTUAL = Path(__file__).resolve().parent

# --- FÍSICA DEL MODELO ---
NUMERO_AGENTES = 1000    # Alineado con Deuda Fija (1000 agentes)
DINERO_TOTAL = 1e6       # 1 Millon (T = 1000)
M_LIMITE = 300.0         # Colchón de Ahorro = 300

# --- PARAMETROS DE SIMULACION ---
TRANSACCIONES_EQUILIBRIO = 500_000   
N_MUESTRAS = 2000        
PASOS = 500              
N_BINS = 100             
FACTOR_M_MAX = 5.0       

def temperatura_media(dinero_total: float, n_agentes: int) -> float:
    return dinero_total / n_agentes

@njit
def simular_ahorro_fijo(
    n_agentes: int,
    dinero_total: float,
    m_limite: float,
    trans_eq: int,
    n_muestras: int,
    pasos: int,
    n_bins: int,
    m_max: float,
):
    dinero = np.full(n_agentes, dinero_total / n_agentes, dtype=np.float64)
    bordes = np.linspace(0, m_max, n_bins + 1)
    hist_acum = np.zeros(n_bins, dtype=np.float64)

    for t in range(trans_eq + n_muestras * pasos):
        i = np.random.randint(0, n_agentes)
        j = np.random.randint(0, n_agentes)
        while i == j: 
            j = np.random.randint(0, n_agentes)

        dinero_juego_i = max(0.0, dinero[i] - m_limite)
        dinero_juego_j = max(0.0, dinero[j] - m_limite)

        bote = dinero_juego_i + dinero_juego_j

        if bote > 0: 
            eps = np.random.rand()
            dinero[i] = (dinero[i] - dinero_juego_i) + eps * bote
            dinero[j] = (dinero[j] - dinero_juego_j) + (1 - eps) * bote

        if t >= trans_eq and (t - trans_eq) % pasos == 0:
            h, _ = np.histogram(dinero, bins=bordes)
            hist_acum += h 

    return hist_acum, bordes

def densidad_histograma(hist: np.ndarray, n_agentes: int, n_muestras: int, ancho_bin: float) -> np.ndarray:
    return hist / (n_agentes * n_muestras * ancho_bin)

def exponencial_desplazada_teorica(
    centros: np.ndarray,
    dinero_total: float,
    n_agentes: int,
    m_limite: float,
) -> tuple[np.ndarray, float]:
    dinero_libre_total = max(0.0, dinero_total - n_agentes * m_limite)
    t_efectiva = dinero_libre_total / n_agentes

    p_teo = np.zeros_like(centros)
    if t_efectiva > 0:
        mask = centros >= m_limite
        p_teo[mask] = (1.0 / t_efectiva) * np.exp(-(centros[mask] - m_limite) / t_efectiva)

    return p_teo, t_efectiva

def main() -> None:
    t_media = temperatura_media(DINERO_TOTAL, NUMERO_AGENTES)
    m_max = t_media * FACTOR_M_MAX

    print('Iniciando Monte Carlo de Ahorro Fijo...')
    
    hist, bordes = simular_ahorro_fijo(
        NUMERO_AGENTES, DINERO_TOTAL, M_LIMITE,
        TRANSACCIONES_EQUILIBRIO, N_MUESTRAS,
        PASOS, N_BINS, m_max,
    )

    centros = 0.5 * (bordes[:-1] + bordes[1:])
    ancho_bin = bordes[1] - bordes[0]
    
    densidad = densidad_histograma(hist, NUMERO_AGENTES, N_MUESTRAS, ancho_bin)
    p_teo, t_efectiva = exponencial_desplazada_teorica(centros, DINERO_TOTAL, NUMERO_AGENTES, M_LIMITE)

    fig, ax = fs.make_figure(size='single_tall', font_scale=1.05)

    ax.step(
        centros, densidad,
        where='mid',
        color=fs.COLORS['blue'],
        lw=2,                 
        label='Simulación (Monte Carlo)',
    )
    
    ax.fill_between(centros, densidad, step='mid', color=fs.COLORS['blue'], alpha=0.2)
    
    ax.axvline(
        M_LIMITE,
        color=fs.COLORS['red'],
        linestyle='--',       
        label=rf'Ahorro fijo ($m_{{\mathrm{{lim}}}}={M_LIMITE:.0f}$)',
    )
    
    ax.plot(
        centros, p_teo,
        linestyle='--',  
        color=fs.COLORS['black'],
        lw=2,
        label=rf'Teoría ($T_{{\mathrm{{eff}}}} = T - m_{{\mathrm{{lim}}}} = {t_efectiva:.0f}$)',
    )

    ax.set_xlim(0, t_media * FACTOR_M_MAX)

    ax.set_xlabel(r'Dinero ($m$)')
    ax.set_ylabel(r'Densidad de Probabilidad empírica $P(m)$')
    
    ax.legend(frameon=False, loc='upper right')
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()

    fs.save_figure(
        fig,
        base_name='fixed_saving_paper',
        folder=str(CARPETA_ACTUAL),
        save_svg=True,
        save_pdf=True, 
        save_png=False,
        close=True  
    )
    print(f"-> Guardado exitosamente: fixed_saving_paper (pdf/svg) en {CARPETA_ACTUAL}")

if __name__ == '__main__':
    main()