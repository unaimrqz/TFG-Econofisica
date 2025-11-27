# Fixed Debt Model con Regla 3 de intercambio de dinero, OJO! porque si se aplica la Regla 2 tal cual, un agente puede endeudarse infinitamente
# Basado en el código de Rule3_simple_model.py pero incorporando deuda fija (dinero negativo permitido hasta un límite)

import numpy as np
import matplotlib.pyplot as plt
from numba import njit
import time # para medir tiempos de ejecución

import imageio.v3 as iio #para crear un gif de las muestras promediadas
import os # para trabajar con el sistema y preparar imagenes temporales


# --- PARÁMETROS DE LA SIMULACIÓN ---
numero_agentes = 500
dinero_total = 5e5
tiempo_equilibrio = 4e5
deuda_maxima = 500  # Límite de deuda fija permitida por agente
# Dejaremos la Regla 3: Ahora el dinero intercambiado es una fracción aleatoria del dinero promedio entre los dos agentes

# --- PARÁMETROS DE MUESTREO ---
#transacciones_equilibrio = tiempo_equilibrio*numero_agentes # Supongo que en una unidad de tiempo cada agente realiza una transacción
transacciones_equilibrio=tiempo_equilibrio # EN EL PAPER USABAN ESTE VALOR DIRECTO, LA CLAVE DE LA CONVERGENCIA ERA LA REGLA DE INTERCAMBIO
n_muestras = 1000
pasos_entre_muestras = 1000
transacciones_totales = transacciones_equilibrio + (n_muestras * pasos_entre_muestras)

# --- MODELO TEÓRICO ---
def funcion_boltzmann__deuda(m, temperatura_monetaria, deuda_maxima):
    """Función exponencial de Boltzmann-Gibbs (P(m) = (1/T) * exp(-(m+deuda_maxima)/T))."""  # No olvidar que es una densidad de probabilidad 
    return (1 / temperatura_monetaria) * np.exp(-(m + deuda_maxima) / temperatura_monetaria)

# --- SIMULACIÓN CON PROMEDIADO DESDE EQUILIBRIO ---
@njit
def ejecutar_simulacion_con_promedio(
    numero_agentes, dinero_total,transacciones_totales, 
    transacciones_equilibrio, pasos_entre_muestras, n_muestras, deuda_maxima
):
    # --- Inicialización del sistema ---
    dinero = np.full(numero_agentes, dinero_total / numero_agentes, dtype=np.float64) #Según ví, definirla double es optimo para numba
    
    # --- Preparación para el promediado ---
    dinero_maximo_esperado = (dinero_total / numero_agentes) * 6 
    numero_de_bins = 100
    bordes_bins = np.linspace(-deuda_maxima, dinero_maximo_esperado, numero_de_bins + 1)
    
    almacen_de_histogramas = np.zeros((n_muestras, numero_de_bins), dtype=np.float64) #matriz 2d: n_muestras x numero_de_bins
    muestras_guardadas = 0 #para ir indexando cada histograma en las filas de almacen_de_histogramas

    # --- Bucle principal de la simulación ---
    for i in range(transacciones_totales):
        # Lógica de la transacción
        idx1, idx2 = np.random.randint(0, numero_agentes), np.random.randint(0, numero_agentes) 
        while idx1 == idx2:
            idx2 = np.random.randint(0, numero_agentes)

        pagador, receptor = idx1, idx2

        #Aplicamos la Regla 3, EPJB (2000) pag 724
        v= np.random.rand() # número aleatorio entre 0 y 1
        delta_dinero = v * dinero_total / numero_agentes


        if (dinero[pagador] - delta_dinero)>= -deuda_maxima:
            dinero[pagador] -= delta_dinero
            dinero[receptor] += delta_dinero

        # --- Muestreo  ---
        if i >= transacciones_equilibrio and (i - transacciones_equilibrio) % pasos_entre_muestras == 0: # Usando cuando el resto (%) es 0 para mayor eficiencia
            alturas_actuales, _ = np.histogram(dinero, bins=bordes_bins)
            if muestras_guardadas < n_muestras:
                almacen_de_histogramas[muestras_guardadas] = alturas_actuales 


                muestras_guardadas += 1

    return almacen_de_histogramas, bordes_bins

# --- EJECUCIÓN ---
print("--- Simulación con Deuda Fija ---")
print(f"Agentes: {numero_agentes}, Dinero Total: {dinero_total:,}, Δm: {'Cantidad variable aleatoria (Regla 3)'}")
print(f"Deuda Máxima por Agente: {deuda_maxima:,}")
print(f"Transacciones equilibrio: {transacciones_equilibrio:,}")
print(f"Muestras promediadas: {n_muestras:,} cada {pasos_entre_muestras:,} pasos")

start_time = time.time() # Tomamos el tiempo inicial

todos_los_histogramas, bordes_barras = ejecutar_simulacion_con_promedio(
    numero_agentes, dinero_total, transacciones_totales, 
    transacciones_equilibrio, pasos_entre_muestras, n_muestras, deuda_maxima
)

end_time = time.time() # Tomamos el tiempo final
print(f"Simulación completada en {end_time - start_time:.2f} segundos.")

# --- ANÁLISIS Y NORMALIZACIÓN ---
conteos_promediados = np.mean(todos_los_histogramas, axis=0) #El axis=0 promedia las filas (muestras), axis=1 promedia columnas
ancho_barra = bordes_barras[1] - bordes_barras[0]
densidad_probabilidad = conteos_promediados / (numero_agentes* ancho_barra) # Ojo, no olvidar el ancho de barra para que sea densidad

# --- GRÁFICOS ---
temperatura_teorica = dinero_total / numero_agentes + deuda_maxima
centros_barras = (bordes_barras[:-1] + bordes_barras[1:]) / 2


# --- TEXTOS PARA LOS RECUADROS INDICATIVOS ---

texto_simulacion = ( 
    f"Parámetros de Simulación\n" 
    f"Nºagentes: {numero_agentes:,}\n" 
    f"Dinero Total: {dinero_total:,}\n"
    f"Deuda Máxima por Agente: {deuda_maxima:,}\n" 
    f"Δm: Cantidad variable aleatoria (Regla 3)\n"
    f"Tiempo equilibrio: {tiempo_equilibrio:,}\n" 
    f"Transacciones equilibrio: {transacciones_equilibrio:,}\n" 
    f"Muestras promediadas: {n_muestras:,} cada {pasos_entre_muestras:,} pasos\n")

# --- GRÁFICO 1: Histograma Lineal ---
plt.figure(1, figsize=(12, 7))
plt.bar(centros_barras, densidad_probabilidad, width=ancho_barra, edgecolor='blue', facecolor='royalblue', alpha=0.8, label='Simulación Promediada')
valores_m_para_grafico = np.linspace(-deuda_maxima, np.max(bordes_barras), 1000)
plt.plot(valores_m_para_grafico, funcion_boltzmann__deuda(valores_m_para_grafico, temperatura_teorica, deuda_maxima), 'r-', linewidth=2.5, label=f'Modelo Teórico (T={temperatura_teorica:.2f})')
plt.title('Distribución Promediada (Escala Lineal) - Regla 3 de intercambio de Dinero')
plt.legend()
plt.grid(True, alpha=0.3)
plt.xlabel('Dinero (m)')
plt.ylabel('Densidad de Probabilidad (P(m))')

# Cuadro de parámetros

plt.text(
    0.98,0.98,
    texto_simulacion,
    transform=plt.gca().transAxes,
    fontsize=9,
    verticalalignment='top',
    horizontalalignment='right',
    bbox=dict(boxstyle='square,pad=0.5', facecolor='lightgrey', alpha=0.5, edgecolor='black')

)

plt.show()



# --- GRÁFICO 2: Comprobación Semi-Log ---
plt.figure(2, figsize=(12, 7))
indices_validos = densidad_probabilidad > 0
plt.plot(centros_barras[indices_validos], densidad_probabilidad[indices_validos], 'bo', label='Datos Simulados (Promediados)')
plt.plot(valores_m_para_grafico, funcion_boltzmann__deuda(valores_m_para_grafico, temperatura_teorica, deuda_maxima), 'r-', linewidth=2.5, label=f'Ajuste Lineal Teórico')
plt.yscale('log')
plt.title('Comprobación Semi-Log de la Distribución Promediada')
plt.legend()
plt.grid(True, which='both', linestyle='--', alpha=0.3)
plt.xlabel('Dinero (m)')
plt.ylabel('Densidad de Probabilidad (P(m)) [Escala Logarítmica]')      
plt.text(
    0.98,0.98,
    texto_simulacion,
    transform=plt.gca().transAxes,
    fontsize=9,
    verticalalignment='top',
    horizontalalignment='right',
    bbox=dict(boxstyle='square,pad=0.5', facecolor='lightgrey', alpha=0.5, edgecolor='black')

)

plt.show()


#######################################################################################


# GENERACIÓN DE LA ANIMACIÓN GIF 
print("\n--- Generando Animación de Variabilidad (Límite de Frames) ---")

# Configuración de la animación
frames=50

# Usamos índices equispaciados
indices_frames = np.linspace(0, n_muestras - 1, frames, dtype=int)

print(f"Generando {frames} frames para la animación...")

#Cálculo de las densidades de probabilidad para cada frame
todas_las_densidades = todos_los_histogramas / (numero_agentes * ancho_barra)
max_y=np.max(funcion_boltzmann__deuda(valores_m_para_grafico, temperatura_teorica, deuda_maxima))*1.1

# Crear carpeta temporal para guardar las imágenes
temp_dir = "temp_gif_frames"
os.makedirs(temp_dir, exist_ok=True) # el exist_ok=True evita error si ya existe
filenames = [] # Lista para almacenar los nombres de los archivos de imagen

#Bucle para crear y guardar cada frame
for idx, frame in enumerate(indices_frames): #da el índice y el elemento
    plt.figure(figsize=(10, 6))
    
    #Dibujo de la actual y el promedio
    plt.bar(centros_barras, densidad_probabilidad, width=ancho_barra, color='gray', alpha=0.3, label='Promedio Temporal')
    plt.bar(centros_barras, todas_las_densidades[frame], width=ancho_barra, color='royalblue', alpha=0.7, label=f'Transacción {(frame+1+transacciones_equilibrio):,}')

    plt.plot(valores_m_para_grafico, funcion_boltzmann__deuda(valores_m_para_grafico, temperatura_teorica, deuda_maxima), 'r-', linewidth=2.5, label='Modelo Teórico')

    #Configuración del gráfico
    plt.title(f'Distribución de Dinero - Transacción: {(frame+1+transacciones_equilibrio):,}')
    plt.xlabel('Dinero (m)')
    plt.ylabel('Densidad de Probabilidad (P(m))')
    plt.ylim(0, max_y)
    plt.legend(loc='upper right')
    plt.grid(True, alpha=0.2)

    filepath = os.path.join(temp_dir, f"frame_{idx:03d}.png") #os path permite crear rutas compatibles con el SO
    filenames.append(filepath) # Añadir el nombre del archivo a la lista para el GIF que usa imageio
    plt.savefig(filepath) # Guardar la figura en la localización temporal
    plt.close() # Cerrar la figura para liberar memoria

# Crear el GIF usando imageio
gif_filename = "GIF_Eq_Fixed_Debt.gif"
print(f"Creando GIF: {gif_filename} ...")
images=[iio.imread(filename) for filename in filenames]
iio.imwrite(gif_filename, images, duration=100, loop=0) #loop=0 para loop infinito

# Limpiar archivos temporales
for filename in filenames:
    os.remove(filename)
os.rmdir(temp_dir) # Eliminar la carpeta temporal

print("GIF creado exitosamente.")

