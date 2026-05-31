# fig_distribucion_equilibrio_gif_word.py
# Generación de GIF de la simulación de equilibrio basado en versión Word

import numpy as np
import matplotlib.pyplot as plt
from numba import njit
import os
import imageio.v3 as iio

# --- ESTILO WORD ---
plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'Times'],
    'text.usetex': False,
    'mathtext.fontset': 'stix',
    'font.size': 24,
    'axes.labelsize': 28,
    'axes.titlesize': 26,
    'legend.fontsize': 24,
    'xtick.labelsize': 22,
    'ytick.labelsize': 22,
    'figure.figsize': (8.0, 6.0), # Ampliado ligeramente para dar cabida al texto más grande
    'figure.dpi': 150, # Reducido un poco para que el GIF no sea inmenso
    'savefig.dpi': 150,
    'savefig.bbox': 'tight',
    'svg.fonttype': 'path',
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.linewidth': 0.8,
    'lines.linewidth': 1.5,
})

# =============================================================================
# PARÁMETROS
# =============================================================================
N = 1000          # Número de agentes
T = 100           # Temperatura (dinero medio)
M = N * T         # Dinero total

n_equil = N * 500        # Pasos de termalización
n_muestras = 50          # Reducido para no hacer un GIF excesivamente largo
pasos_entre = N * 50     # Pasos entre muestras

# =============================================================================
# SIMULACIÓN CON REGLA 3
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
    muestras = np.zeros((n_muestras, N), dtype=np.float64)
    for k in range(n_muestras):
        for _ in range(pasos_entre):
            i = np.random.randint(0, N)
            j = np.random.randint(0, N)
            while i == j:
                j = np.random.randint(0, N)
            delta_m = np.random.random() * T
            if dinero[i] >= delta_m:
                dinero[i] -= delta_m
                dinero[j] += delta_m
        muestras[k] = dinero.copy()
    
    return muestras

# =============================================================================
# EJECUCIÓN
# =============================================================================
print("="*60)
print("GIF DISTRIBUCIÓN DE EQUILIBRIO - MODELO CONSERVATIVO")
print("="*60)
print(f"  N = {N} agentes")
print(f"  T = {T} (dinero medio)")
print(f"  Muestras (frames): {n_muestras}")
print()

print("Simulando...")
muestras_matriz = simular_equilibrio(N, M, T, n_equil, n_muestras, pasos_entre)

# =============================================================================
# CÁLCULOS GLOBALES PARA EL FONDO DEL GRÁFICO
# =============================================================================
muestras_flat = muestras_matriz.flatten()

n_bins = 50
m_max = 6 * T
hist_total, bin_edges = np.histogram(muestras_flat, bins=n_bins, range=(0, m_max), density=True)
bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

# Teoría
m_teo = np.linspace(0, m_max, 500)
P_boltzmann = (1/T) * np.exp(-m_teo/T)

# =============================================================================
# GENERACIÓN DE LA ANIMACIÓN GIF
# =============================================================================
print("\n--- Generando Animación GIF ---")

temp_dir = "temp_gif_frames_equilibrio"
os.makedirs(temp_dir, exist_ok=True)
filenames = []

max_y = np.max(P_boltzmann) * 1.3

for frame in range(n_muestras):
    fig, ax = plt.subplots(figsize=(8.0, 6.0))
    
    # Promedio temporal de fondo
    ax.bar(bin_centers, hist_total, width=bin_edges[1]-bin_edges[0], 
           color='gray', alpha=0.3, edgecolor='none', label='Promedio Temporal')
    
    # Histograma del frame actual
    hist_frame, _ = np.histogram(muestras_matriz[frame], bins=n_bins, range=(0, m_max), density=True)
    ax.bar(bin_centers, hist_frame, width=bin_edges[1]-bin_edges[0], 
           color='#1f77b4', alpha=0.8, edgecolor='none', label=f'Muestra {frame+1}')
    
    # Teórico
    ax.plot(m_teo, P_boltzmann, 'r-', lw=2.5, label='Boltzmann-Gibbs')

    ax.set_xlabel(r'Dinero $m$')
    ax.set_ylabel(r'$P(m)$ (lineal)')
    ax.set_xlim(0, m_max)
    ax.set_ylim(0, max_y)
    ax.legend(frameon=False, loc='upper right')
    ax.grid(True, color='gray', ls=':', lw=0.5, alpha=0.4)
    
    fig.tight_layout()

    filepath = os.path.join(temp_dir, f"frame_{frame:03d}.png")
    filenames.append(filepath)
    fig.savefig(filepath, dpi=plt.rcParams['savefig.dpi'])
    plt.close(fig)

# RUTAS DE GUARDADO
script_dir = os.path.dirname(os.path.abspath(__file__))
repo_root = os.path.abspath(os.path.join(script_dir, '..'))
rutas_salida = [
    script_dir,
    os.path.join(repo_root, 'results', 'plots', 'modelos_aditivos'),
    os.path.join(repo_root, 'docs', 'Memoria_TFG_v2', 'figures'),
]

for ruta in rutas_salida:
    os.makedirs(ruta, exist_ok=True)

gif_filename = "distribucion_equilibrio_word.gif"
print(f"Creando GIF: {gif_filename} ...")
images = [iio.imread(filename) for filename in filenames]

for ruta in rutas_salida:
    output_path = os.path.join(ruta, gif_filename)
    iio.imwrite(output_path, images, duration=100, loop=0)
    print(f"Guardado en: {output_path}")

# Limpiar archivos temporales
try:
    for filename in filenames:
        os.remove(filename)
    os.rmdir(temp_dir)
except Exception as e:
    print(f"Nota: No se pudo eliminar la carpeta temporal: {e}")

print("Proceso completado.")