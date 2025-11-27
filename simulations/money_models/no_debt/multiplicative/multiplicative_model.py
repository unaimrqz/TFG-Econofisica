#multiplicative_model.py
# Modelo Multiplicativo Simple de Distribución de Dinero

import numpy as np
import matplotlib.pyplot as plt
from numba import njit
import time # para medir tiempos de ejecución
import imageio.v3 as iio #para crear un gif de las muestras promediadas
import os # para trabajar con el sistema y preparar imagenes temporales

# --- PARÁMETROS DE LA SIMULACIÓN ---
# Replicando los parámetros de la Figura 4 del paper EPJB (2000), pág 727.
numero_agentes = 500
dinero_total = 5e5
temperatura_teorica = dinero_total / numero_agentes

# El paper usa gamma = 1/3 en la Fig. 4 (aquí lo llamo alpha).

alpha = 1.0 / 3.0 

# --- PARÁMETROS DE MUESTREO ---
# Este modelo converge rápido, pero mantenemos la estructura de promediado para suavizar el histograma.
transacciones_equilibrio = 5_000_000 
n_muestras = 2000
pasos_entre_muestras = 1000
transacciones_totales = transacciones_equilibrio + (n_muestras * pasos_entre_muestras)

# --- MODELO TEÓRICO DE REFERENCIA ---
def funcion_boltzmann(m, temperatura_monetaria):
    """Función exponencial de Boltzmann-Gibbs (P(m) = (1/T) * exp(-m/T))."""
    return (1 / temperatura_monetaria) * np.exp(-m / temperatura_monetaria)

# --- SIMULACIÓN ---
@njit
def ejecutar_simulacion_multiplicativa(
    numero_agentes, dinero_total, transacciones_totales, 
    transacciones_equilibrio, pasos_entre_muestras, n_muestras, 
    alpha
):
    # --- Inicialización del sistema ---
    dinero = np.full(numero_agentes, dinero_total / numero_agentes, dtype=np.float64)
    
    # --- Preparación para el promediado ---
    # Aumento el rango porque la cola multiplicativa suele ser más larga que la exponencial
    dinero_maximo_esperado = (dinero_total / numero_agentes) * 8
    numero_de_bins = 200
    bordes_bins = np.linspace(0, dinero_maximo_esperado, numero_de_bins + 1)
    
    almacen_de_histogramas = np.zeros((n_muestras, numero_de_bins), dtype=np.float64)
    muestras_guardadas = 0

    # --- Bucle principal de la simulación ---
    for i in range(transacciones_totales):
        idx1, idx2 = np.random.randint(0, numero_agentes), np.random.randint(0, numero_agentes) 
        while idx1 == idx2:
            idx2 = np.random.randint(0, numero_agentes)

        pagador, receptor = idx1, idx2

        # --- REGLA MULTIPLICATIVA ---
        # El pagador entrega una fracción fija 'alpha' de SU dinero.
        # Ref: Eq (8) RevModPhys 2009 / Sec 7 EPJB 2000
        delta_dinero = alpha * dinero[pagador]

        # En este modelo, al pagar una fracción, nunca te quedas en negativo.
        # (Si tienes 0, pagas 0). Pero mantengo el if por seguridad.
        if dinero[pagador] >= delta_dinero:
            dinero[pagador] -= delta_dinero
            dinero[receptor] += delta_dinero

        # --- Muestreo  ---
        if i >= transacciones_equilibrio and (i - transacciones_equilibrio) % pasos_entre_muestras == 0:
            if muestras_guardadas < n_muestras:
                alturas_actuales, _ = np.histogram(dinero, bins=bordes_bins)
                almacen_de_histogramas[muestras_guardadas] = alturas_actuales 
                muestras_guardadas += 1

    return almacen_de_histogramas, bordes_bins

# --- EJECUCIÓN ---
print("--- Simulación Modelo Multiplicativo (Fig. 4) ---")
print(f"Agentes: {numero_agentes}, Dinero Total: {dinero_total:,}")
print(f"Alpha (fracción de intercambio): {alpha:.2f}")

start_time = time.time() 

todos_los_histogramas, bordes_barras = ejecutar_simulacion_multiplicativa(
    numero_agentes, dinero_total, transacciones_totales, 
    transacciones_equilibrio, pasos_entre_muestras, n_muestras,
    alpha
)

end_time = time.time() 
print(f"Simulación completada en {end_time - start_time:.2f} segundos.")

# --- ANÁLISIS ---
conteos_promediados = np.mean(todos_los_histogramas, axis=0)
ancho_barra = bordes_barras[1] - bordes_barras[0]
densidad_probabilidad = conteos_promediados / (numero_agentes * ancho_barra)
centros_barras = (bordes_barras[:-1] + bordes_barras[1:]) / 2

# --- GRÁFICO ---
plt.figure(figsize=(12, 7))

# 1. Datos de la simulación (Barras)
plt.bar(centros_barras, densidad_probabilidad, width=ancho_barra, edgecolor='blue', facecolor='royalblue', alpha=0.6, label='Simulación Multiplicativa')

# 2. Curva de Boltzmann (Roja) - Para comparar y ver que NO ajusta
valores_m = np.linspace(0, np.max(bordes_barras), 1000)
P_boltzmann = funcion_boltzmann(valores_m, temperatura_teorica)
plt.plot(valores_m, P_boltzmann, 'r-', linewidth=2.5, label='Boltzmann-Gibbs (Referencia)')

# Configuración del gráfico
plt.title(f'Distribución de Dinero - Regla Multiplicativa (alpha={alpha:.2f})')
plt.xlabel('Dinero (m)')
plt.ylabel('Densidad de Probabilidad P(m)')
plt.legend()
plt.grid(True, alpha=0.3)
plt.xlim(0, 6000) # Ajustado para ver bien la cola
plt.ylim(0, 0.0011) # Ajustado para que se vea bien el pico y el cruce

# Cuadro de parámetros
texto_simulacion = ( 
    f"Parámetros:\n" 
    f"Nº agentes: {numero_agentes}\n" 
    f"Dinero Total: {dinero_total:,.0f}\n"
    f"Alpha: {alpha:.2f}\n"
    f"Transacciones: {transacciones_totales:,}"
)
plt.text(0.95, 0.95, texto_simulacion, transform=plt.gca().transAxes, fontsize=10,
         verticalalignment='top', horizontalalignment='right',
         bbox=dict(boxstyle='square,pad=0.5', facecolor='lightgrey', alpha=0.5, edgecolor='black'))

plt.show()

# # --- GENERACIÓN DE LA ANIMACIÓN GIF ---
# print("\n--- Generando Animación de Variabilidad ---")

# frames = 50
# indices_frames = np.linspace(0, n_muestras - 1, frames, dtype=int)
# max_y = np.max(densidad_probabilidad) * 1.2 # Un poco más alto que el pico para que quepa bien

# temp_dir = "temp_gif_frames_mult"
# os.makedirs(temp_dir, exist_ok=True)
# filenames = []

# for idx, frame in enumerate(indices_frames):
#     plt.figure(figsize=(10, 6))
    
#     # Calculamos densidad del frame actual
#     densidad_frame = todos_los_histogramas[frame] / (numero_agentes * ancho_barra)
    
#     # Dibujo
#     plt.bar(centros_barras, densidad_probabilidad, width=ancho_barra, color='gray', alpha=0.3, label='Promedio Temporal')
#     plt.bar(centros_barras, densidad_frame, width=ancho_barra, color='royalblue', alpha=0.7, label=f'Muestra {(frame+1)}')
#     plt.plot(valores_m, P_boltzmann, 'r-', linewidth=2, label='Boltzmann (Ref)')

#     plt.title(f'Dinámica del Modelo Multiplicativo - Muestra {frame+1}')
#     plt.xlabel('Dinero (m)')
#     plt.ylabel('P(m)')
#     plt.ylim(0, max_y)
#     plt.xlim(0, 6000)
#     plt.legend(loc='upper right')
#     plt.grid(True, alpha=0.2)

#     filepath = os.path.join(temp_dir, f"frame_{idx:03d}.png")
#     filenames.append(filepath)
#     plt.savefig(filepath)
#     plt.close()

# # Crear GIF
# gif_filename = "GIF_Multiplicative_Model.gif"
# print(f"Creando GIF: {gif_filename} ...")
# images = [iio.imread(filename) for filename in filenames]
# iio.imwrite(gif_filename, images, duration=100, loop=0)

# # Limpiar
# for filename in filenames:
#     os.remove(filename)
# os.rmdir(temp_dir)

# print("GIF creado exitosamente.")