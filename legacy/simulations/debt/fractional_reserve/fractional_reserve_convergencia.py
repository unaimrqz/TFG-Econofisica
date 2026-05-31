# fractional_reserve_convergencia.py
# Estudio de la convergencia del modelo de reserva fraccionaria
# Basado en Fig. 1 y Fig. 3 (AÑADIENDO PROMEDIADO TEMPORAL) de Xi et al. (2005)

import numpy as np
import matplotlib.pyplot as plt
from numba import njit
import time
import imageio.v3 as iio
import os


# --- PARÁMETROS DE LA SIMULACIÓN ---
numero_agentes = 5000
dinero_base = 50000         # M0 (promedio = 10 por agente)
coeficiente_reserva = 0.8   # r = 0.8

deuda_maxima_sistema = dinero_base * ((1.0/coeficiente_reserva) - 1.0)
M_teorico = dinero_base / coeficiente_reserva  # Agregado monetario en equilibrio

# --- PARÁMETROS TEMPORALES ---
# En el paper, 1 round = N transacciones (cada agente interactúa una vez de media)
# Primero fijamos los rounds y luego calculamos transacciones

rounds_tracking = 500          # rounds iniciales donde trackeamos M(t) para ver convergencia
rounds_termalizacion = 100000   # rounds totales para que el sistema llegue al equilibrio
rounds_muestreo = 10000        # rounds adicionales para tomar muestras
rounds_totales = rounds_termalizacion + rounds_muestreo

# Lo paso a transacciones (que es lo que usa el bucle)
transacciones_tracking = rounds_tracking * numero_agentes      # solo para la figura de convergencia
transacciones_equilibrio = rounds_termalizacion * numero_agentes
transacciones_muestreo = rounds_muestreo * numero_agentes
transacciones_totales = transacciones_equilibrio + transacciones_muestreo

# --- PARÁMETROS DE MUESTREO ---
n_muestras = 5000
pasos_entre_muestras = transacciones_muestreo // n_muestras  # se reparten uniformemente

# Para el tracking de M(t) solo en la zona inicial
intervalo_tracking = 5  # guardar M cada 5 rounds (para ver bien la curva de convergencia)


# --- SIMULACIÓN CON TRACKING Y PROMEDIADO ---
@njit
def ejecutar_simulacion_con_tracking(
    numero_agentes, dinero_base, deuda_maxima, 
    transacciones_totales, transacciones_equilibrio, pasos_entre_muestras, n_muestras,
    transacciones_tracking, intervalo_tracking
):
    # --- Inicialización del sistema ---
    dinero = np.full(numero_agentes, dinero_base / numero_agentes, dtype=np.float64)
    deuda_total = 0.0
    
    # --- Preparación para el tracking de M(t) (solo al principio) ---
    n_puntos_tracking = transacciones_tracking // (numero_agentes * intervalo_tracking)
    historial_M = np.zeros(n_puntos_tracking)
    historial_deuda = np.zeros(n_puntos_tracking)
    idx_tracking = 0
    
    # --- Preparación para el promediado (como en mis otros scripts) ---
    # OJO: Como delta=1, los valores de dinero son enteros. Hay que centrar los bins en enteros
    promedio_dinero = dinero_base / numero_agentes
    dinero_minimo_esperado = int(-promedio_dinero * 5)  # rango para deudas
    dinero_maximo_esperado = int(promedio_dinero * 12)  # rango para positivos
    # Bordes en los .5 para que cada entero caiga en su propio bin
    bordes_bins = np.arange(dinero_minimo_esperado - 0.5, dinero_maximo_esperado + 1.5, 1.0)
    numero_de_bins = len(bordes_bins) - 1
    
    almacen_de_histogramas = np.zeros((n_muestras, numero_de_bins), dtype=np.float64)
    muestras_guardadas = 0
    
    # --- Bucle principal de la simulación ---
    for i in range(transacciones_totales):
        # Elegir pareja
        pagador = np.random.randint(0, numero_agentes)
        receptor = np.random.randint(0, numero_agentes)
        while pagador == receptor:
            receptor = np.random.randint(0, numero_agentes)
        
        # Regla 1: Δm = 1
        delta = 1.0
        
        # Calcular cambio de deuda (tratamos deuda como valor positivo)
        deuda_antes = 0.0
        if dinero[pagador] < 0:
            deuda_antes -= dinero[pagador]
        if dinero[receptor] < 0:
            deuda_antes -= dinero[receptor]
        
        m_pag_nuevo = dinero[pagador] - delta
        m_rec_nuevo = dinero[receptor] + delta
        
        deuda_despues = 0.0
        if m_pag_nuevo < 0:
            deuda_despues -= m_pag_nuevo
        if m_rec_nuevo < 0:
            deuda_despues -= m_rec_nuevo
        
        cambio = deuda_despues - deuda_antes
        
        # Verificar restricción de reserva fraccionaria
        if (deuda_total + cambio) <= deuda_maxima:
            dinero[pagador] = m_pag_nuevo
            dinero[receptor] = m_rec_nuevo
            deuda_total += cambio
        
        # --- Tracking de M(t) solo al principio (para ver la convergencia) ---
        if i < transacciones_tracking:
            if (i + 1) % numero_agentes == 0:  # fin de un round
                round_actual = (i + 1) // numero_agentes
                if round_actual % intervalo_tracking == 0 and idx_tracking < n_puntos_tracking:
                    historial_M[idx_tracking] = dinero_base + deuda_total
                    historial_deuda[idx_tracking] = deuda_total
                    idx_tracking += 1
        
        # --- Muestreo para promediado (solo después de termalizar) ---
        if i >= transacciones_equilibrio and (i - transacciones_equilibrio) % pasos_entre_muestras == 0:
            if muestras_guardadas < n_muestras:
                alturas_actuales, _ = np.histogram(dinero, bins=bordes_bins)
                almacen_de_histogramas[muestras_guardadas] = alturas_actuales
                muestras_guardadas += 1
    
    return historial_M, historial_deuda, almacen_de_histogramas, bordes_bins


# --- EJECUCIÓN ---
print("--- Estudio de Convergencia (Xi et al. 2005) ---")
print(f"Agentes: {numero_agentes}")
print(f"Dinero Base M0: {dinero_base:,}")
print(f"Coef. Reserva r: {coeficiente_reserva}")
print(f"Deuda Máxima: {deuda_maxima_sistema:,.0f}")
print(f"Agregado Monetario Teórico (M0/r): {M_teorico:,.0f}")
print(f"Rounds tracking (para gráfica): {rounds_tracking:,}")
print(f"Rounds termalización: {rounds_termalizacion:,}")
print(f"Rounds muestreo: {rounds_muestreo:,}")
print(f"Muestras: {n_muestras:,} (una cada {pasos_entre_muestras:,} transacciones)")

start_time = time.time()

historial_M, historial_deuda, todos_los_histogramas, bordes_barras = ejecutar_simulacion_con_tracking(
    numero_agentes, dinero_base, deuda_maxima_sistema,
    transacciones_totales, transacciones_equilibrio, pasos_entre_muestras, n_muestras,
    transacciones_tracking, intervalo_tracking
)

end_time = time.time()
print(f"\nSimulación completada en {end_time - start_time:.2f} segundos.")
print(f"Agregado Monetario en round {rounds_tracking}: {historial_M[-1]:,.0f} (teórico: {M_teorico:,.0f})")


# --- ANÁLISIS Y NORMALIZACIÓN ---
conteos_promediados = np.mean(todos_los_histogramas, axis=0)
ancho_barra = bordes_barras[1] - bordes_barras[0]
densidad_probabilidad = conteos_promediados / (numero_agentes * ancho_barra)
centros_barras = (bordes_barras[:-1] + bordes_barras[1:]) / 2


# --- GRÁFICO 1: EVOLUCIÓN TEMPORAL DE M(t) y DEUDA ---
plt.figure(1, figsize=(12, 5))

# El eje X son los rounds donde hicimos tracking
eje_tiempo = np.arange(1, len(historial_M) + 1) * intervalo_tracking

plt.subplot(1, 2, 1)
plt.plot(eje_tiempo, historial_M, 'b-', linewidth=1.5, label='M(t) simulado')
plt.axhline(M_teorico, color='r', linestyle='--', linewidth=2, label=f'M teórico = {M_teorico:,.0f}')
plt.axhline(dinero_base, color='gray', linestyle=':', label=f'M0 = {dinero_base:,}')

plt.xlabel('Rounds (1 round = N transacciones)')
plt.ylabel('Agregado Monetario M(t)')
plt.title(f'Evolución del Agregado Monetario (r = {coeficiente_reserva})')
plt.legend()
plt.grid(True, alpha=0.3)

texto = (f"N = {numero_agentes:,}\n"
         f"M0 = {dinero_base:,}\n"
         f"r = {coeficiente_reserva}\n"
         f"M final = {historial_M[-1]:,.0f}")
plt.text(0.98, 0.05, texto, transform=plt.gca().transAxes,
         fontsize=9, verticalalignment='bottom', horizontalalignment='right',
         bbox=dict(boxstyle='square', facecolor='white', alpha=0.8))

plt.subplot(1, 2, 2)
plt.plot(eje_tiempo, historial_deuda, 'g-', linewidth=1.5, label='Deuda(t)')
plt.axhline(deuda_maxima_sistema, color='r', linestyle='--', linewidth=2, 
            label=f'Deuda máx = {deuda_maxima_sistema:,.0f}')

plt.xlabel('Rounds (1 round = N transacciones)')
plt.ylabel('Deuda Total del Sistema')
plt.title('Evolución de la Deuda Total')
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()


# --- GRÁFICO 2: DISTRIBUCIÓN PROMEDIADA ---
plt.figure(2, figsize=(10, 6))

plt.bar(centros_barras, densidad_probabilidad, width=ancho_barra, 
        edgecolor='blue', facecolor='royalblue', alpha=0.7, label='Simulación Promediada')

# Temperatura efectiva (media de los datos positivos y negativos)
indices_positivos = (centros_barras > 0) & (densidad_probabilidad > 0) 
indices_negativos = (centros_barras < 0) & (densidad_probabilidad > 0)

if np.sum(indices_positivos) > 0:
    T_positiva = np.sum(centros_barras[indices_positivos] * densidad_probabilidad[indices_positivos]) / np.sum(densidad_probabilidad[indices_positivos])
else:
    T_positiva = 1.0
if np.sum(indices_negativos) > 0:
    T_negativa = np.sum(np.abs(centros_barras[indices_negativos]) * densidad_probabilidad[indices_negativos]) / np.sum(densidad_probabilidad[indices_negativos])
else:
    T_negativa = 1.0

# Curvas teóricas
A = np.max(densidad_probabilidad)
m_positivo = np.linspace(0, np.max(centros_barras), 200)
teoria_positiva = A * np.exp(-m_positivo / T_positiva)
plt.plot(m_positivo, teoria_positiva, 'r-', linewidth=2.5, label=f'Teoría T+ = {T_positiva:.2f}')

m_negativo = np.linspace(np.min(centros_barras), 0, 200)
teoria_negativa = A * np.exp(m_negativo / T_negativa)
plt.plot(m_negativo, teoria_negativa, 'r--', linewidth=2.5, label=f'Teoría T- = {T_negativa:.2f}')

plt.axvline(0, color='gray', linestyle=':', alpha=0.5)
plt.xlabel('Dinero (m)')
plt.ylabel('Densidad de Probabilidad P(m)')
plt.title(f'Distribución Promediada (r = {coeficiente_reserva}) - {n_muestras} muestras')
plt.legend()
plt.grid(True, alpha=0.3)

texto_params = (f"N = {numero_agentes:,}\n"
                f"M0 = {dinero_base:,}\n"
                f"r = {coeficiente_reserva}\n"
                f"Muestreo: {rounds_muestreo:,} rounds")
plt.text(0.98, 0.98, texto_params, transform=plt.gca().transAxes,
         fontsize=9, verticalalignment='top', horizontalalignment='right',
         bbox=dict(boxstyle='square,pad=0.5', facecolor='lightgrey', alpha=0.5, edgecolor='black'))

plt.tight_layout()
plt.show()


#######################################################################################

# GENERACIÓN DE LA ANIMACIÓN GIF 
print("\n--- Generando Animación de Variabilidad ---")

frames = 50
indices_frames = np.linspace(0, n_muestras - 1, frames, dtype=int)

print(f"Generando {frames} frames para la animación...")

# Cálculo de las densidades de probabilidad para cada frame
todas_las_densidades = todos_los_histogramas / (numero_agentes * ancho_barra)
max_y = np.max(densidad_probabilidad) * 1.2

# Intervalo entre muestras en rounds (para saber a qué round corresponde cada muestra)
rounds_entre_muestras = rounds_muestreo / n_muestras

# Crear carpeta temporal para guardar las imágenes
temp_dir = "temp_gif_frames_reserva"
os.makedirs(temp_dir, exist_ok=True)
filenames = []

# Bucle para crear y guardar cada frame
for idx, frame in enumerate(indices_frames):
    plt.figure(figsize=(10, 6))
    
    # Calcular el round correspondiente a esta muestra
    round_actual = rounds_termalizacion + int(frame * rounds_entre_muestras)
    
    # Dibujo del promedio y la muestra actual
    plt.bar(centros_barras, densidad_probabilidad, width=ancho_barra, color='gray', alpha=0.3, label='Promedio Temporal')
    plt.bar(centros_barras, todas_las_densidades[frame], width=ancho_barra, color='royalblue', alpha=0.7, label=f'Round {round_actual:,}')
    
    # Curvas teóricas
    plt.plot(m_positivo, teoria_positiva, 'r-', linewidth=2, label=f'T+ = {T_positiva:.1f}')
    plt.plot(m_negativo, teoria_negativa, 'r--', linewidth=2, label=f'T- = {T_negativa:.1f}')
    
    plt.axvline(0, color='gray', linestyle=':', alpha=0.5)
    plt.title(f'Distribución de Dinero - Round {round_actual:,} (post-termalización)')
    plt.xlabel('Dinero (m)')
    plt.ylabel('Densidad de Probabilidad P(m)')
    plt.ylim(0, max_y)
    plt.legend(loc='upper right')
    plt.grid(True, alpha=0.2)
    
    filepath = os.path.join(temp_dir, f"frame_{idx:03d}.png")
    filenames.append(filepath)
    plt.savefig(filepath)
    plt.close()

# Crear el GIF usando imageio
gif_filename = "GIF_reserva_fraccionaria.gif"
print(f"Creando GIF: {gif_filename} ...")
images = [iio.imread(filename) for filename in filenames]
iio.imwrite(gif_filename, images, duration=100, loop=0)

# Limpiar archivos temporales
for filename in filenames:
    os.remove(filename)
os.rmdir(temp_dir)

print("GIF creado exitosamente.")
print("\n--- Análisis completado ---")
