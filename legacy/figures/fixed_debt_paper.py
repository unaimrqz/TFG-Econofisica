"""Script analítico para simular un modelo termodinámico de Deuda Fija (Fixed Debt)."""

import sys
from pathlib import Path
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
NUMERO_AGENTES = 1000      # Población (Simétrico al de ahorro)
DINERO_TOTAL = 1e6         # 1 Millon (Temperatura termodinámica T = 1000)
DEUDA_MAXIMA = 500.0       # El banco permite estar en números rojos (-$500)

# --- PARAMETROS DE SIMULACION ---
TRANSACCIONES_EQUILIBRIO = 500_000   
N_MUESTRAS = 2000        
PASOS = 500              
N_BINS = 110             

def temperatura_media(dinero_total: float, n_agentes: int) -> float:
    return dinero_total / n_agentes

@njit
def simular_deuda_fija(
    n_agentes: int,
    dinero_total: float,
    deuda_max: float,
    trans_eq: int,
    n_muestras: int,
    pasos: int,
    n_bins: int,
):
    dinero = np.full(n_agentes, dinero_total / n_agentes, dtype=np.float64)
    dinero_max_esperado = (dinero_total / n_agentes) * 5.0
    bordes = np.linspace(-deuda_max, dinero_max_esperado, n_bins + 1)
    hist_acum = np.zeros(n_bins, dtype=np.float64)
    delta_max = dinero_total / n_agentes  
    
    for t in range(trans_eq + n_muestras * pasos):
        i = np.random.randint(0, n_agentes)
        j = np.random.randint(0, n_agentes)
        while i == j:
            j = np.random.randint(0, n_agentes)
        
        delta = np.random.rand() * delta_max
        
        if dinero[i] - delta >= -deuda_max:
            dinero[i] -= delta
            dinero[j] += delta
        
        if t >= trans_eq and (t - trans_eq) % pasos == 0:
            h, _ = np.histogram(dinero, bins=bordes)
            hist_acum += h

    return hist_acum, bordes

def densidad_histograma(hist: np.ndarray, n_agentes: int, n_muestras: int, ancho_bin: float) -> np.ndarray:
    return hist / (n_agentes * n_muestras * ancho_bin)

def main() -> None:
    t_media = temperatura_media(DINERO_TOTAL, NUMERO_AGENTES)

    print('Iniciando Monte Carlo de Deuda Fija...')
    hist, bordes = simular_deuda_fija(
        NUMERO_AGENTES, DINERO_TOTAL, DEUDA_MAXIMA,
        TRANSACCIONES_EQUILIBRIO, N_MUESTRAS,
        PASOS, N_BINS,
    )

    centros = 0.5 * (bordes[:-1] + bordes[1:])
    ancho_bin = bordes[1] - bordes[0]
    densidad = densidad_histograma(hist, NUMERO_AGENTES, N_MUESTRAS, ancho_bin)
    
    t_efectiva = t_media + DEUDA_MAXIMA
    mask = centros >= -DEUDA_MAXIMA
    p_teo = np.zeros_like(centros)
    p_teo[mask] = (1.0 / t_efectiva) * np.exp(-(centros[mask] + DEUDA_MAXIMA) / t_efectiva)

    fig, ax = fs.make_figure(size='single_tall', font_scale=1.05)

    ax.step(
        centros, densidad,
        where='mid',          
        color=fs.COLORS['blue'], 
        lw=2,                 
        label='Simulación (Monte Carlo)',
    )
    
    ax.fill_between(centros, densidad, step='mid', color=fs.COLORS['blue'], alpha=0.2)
    
    ax.axvline(0, color='gray', linestyle=':', lw=1, label=r'Cero Absoluto ($m=0$)')
    ax.axvline(-DEUDA_MAXIMA, color=fs.COLORS['red'], linestyle='--', label=rf'Crédito Límite ($m_{{\mathrm{{d}}}}={DEUDA_MAXIMA:.0f}$)')

    ax.plot(
        centros, p_teo,
        linestyle='--',  
        color=fs.COLORS['black'],
        lw=2,
        label=rf'Teoría ($T_{{\mathrm{{eff}}}} = T + m_{{\mathrm{{d}}}} = {t_efectiva:.0f}$)',
    )

    ax.set_xlim(-DEUDA_MAXIMA, bordes[-1] * 0.95)
    ax.set_xlabel(r'Dinero ($m$)')
    ax.set_ylabel(r'Densidad de Probabilidad empírica $P(m)$')
    
    ax.legend(frameon=False, loc='upper right')
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()

    fs.save_figure(
        fig,
        base_name='fixed_debt_paper',
        folder=str(CARPETA_ACTUAL),
        save_svg=True,
        save_pdf=True, 
        save_png=False,
        close=True  
    )
    print(f"-> Guardado exitosamente: fixed_debt_paper (pdf/svg) en {CARPETA_ACTUAL}")

if __name__ == '__main__':
    main()