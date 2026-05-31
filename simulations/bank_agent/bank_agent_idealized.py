# bank_agent_idealized.py
# Modelo con Agente Bancario y Tipos de Interés
# Simulación de un sistema con deuda, depósitos y un banco central que gestiona reservas.

import numpy as np
import matplotlib.pyplot as plt
import time
import imageio.v3 as iio  # Para hacer el GIF
import os                 # Para borrar las fotos temporales
from numba import njit

# --- PARÁMETROS DEL MODELO ---
numero_agentes = 1000
dinero_inicial = 1000
dinero_total_inicial = numero_agentes * dinero_inicial

# --- PARÁMETROS DEL BANCO (IDEALIZADO: SIN INTERESES) ---
# Tipos de interés por periodo de liquidación
# En el modelo idealizado (Boltzmann), no hay intereses ni banco activo.

tipo_interes_depositos = 0.0   # 0% (Idealizado)
tipo_interes_prestamos = 0.0   # 0% (Idealizado)
frecuencia_liquidacion = 100   # Irrelevante

# --- PARÁMETROS DE COMPORTAMIENTO (IDEALIZADO: SIN BANCO) ---
prob_transaccion = 1.0         # Todo son transacciones entre agentes
prob_interactuar_banco = 0.0   # Nadie va al banco a depositar voluntariamente

umbral_ahorro = 0.8 * dinero_inicial      # Irrelevante
umbral_necesidad = 0.2 * dinero_inicial   # Irrelevante
limite_credito = 0.0                      # SIN DEUDA (Hard constraint: si no tienes dinero, no compras)

# --- PARÁMETROS DE SIMULACIÓN ---
pasos_simulacion = 10_000_000

# --- CONFIGURACIÓN DEL GIF/VIDEO ---
NUM_FRAMES = 150  # Número fijo de fotos para el GIF 
pasos_guardado = pasos_simulacion // NUM_FRAMES  # Calculamos cada cuánto guardar


# --- MODELO TEÓRICO (Reciclado de scripts iniciales) ---
def funcion_boltzmann(m, temperatura_monetaria):
    """Función exponencial de Boltzmann-Gibbs (P(m) = (1/T) * exp(-m/T))."""
    return (1 / temperatura_monetaria) * np.exp(-m / temperatura_monetaria)


# --- SIMULACIÓN OPTIMIZADA ---
@njit
def ejecutar_simulacion_banco(
    n_agentes, d_inicial, pasos, freq_liq, 
    r_dep, r_prest, p_trans, p_banco, 
    u_ahorro, u_necesidad, l_credito,
    pasos_guardado # Nuevo parámetro
):
    
    # Inicialización del estado
    efectivo = np.full(n_agentes, d_inicial, dtype=np.float64)
    cuenta_banco = np.zeros(n_agentes, dtype=np.float64) # >0: Depósito, <0: Deuda
    reservas_banco = 0.0
    
    # Arrays para historial (Tamaño fijo basado en NUM_FRAMES)
    # Calculamos el tamaño exacto para que no nos falte sitio.
    n_snapshots = (pasos // pasos_guardado) + 1
    
    hist_M1 = np.zeros(n_snapshots)
    hist_reservas = np.zeros(n_snapshots)
    # Matriz de riqueza para el GIF
    hist_riqueza = np.zeros((n_snapshots, n_agentes), dtype=np.float64)
    
    idx = 0
    
    # Guardamos el estado inicial (t=0) antes de empezar la simulación
    # En t=0, depositos_totales = 0 porque cuenta_banco es todo ceros.
    hist_M1[idx] = np.sum(efectivo)
    hist_reservas[idx] = reservas_banco
    hist_riqueza[idx, :] = efectivo + cuenta_banco
    idx += 1
    
    # Empezamos desde t=1 porque el t=0 ya está guardado
    for t in range(1, pasos + 1): 
        
        # --- 1. DINÁMICA FINANCIERA (Intereses) ---
        # Los intereses se cobran de forma discreta cada 'freq_liq' pasos.
        # Si un agente pide y devuelve el dinero dentro del mismo periodo, no paga intereses.
        if t % freq_liq == 0 and t > 0:
            intereses_pagados = 0.0
            intereses_cobrados = 0.0
            
            for i in range(n_agentes):
                saldo = cuenta_banco[i]
                if saldo > 0:
                    interes = saldo * r_dep
                    cuenta_banco[i] += interes
                    intereses_pagados += interes
                elif saldo < 0:
                    interes = abs(saldo) * r_prest
                    cuenta_banco[i] -= interes # Aumenta la deuda
                    intereses_cobrados += interes
            
            # Actualización de reservas del banco (Spread)
            reservas_banco += (intereses_cobrados - intereses_pagados)

        # --- 2. DINÁMICA DE INTERCAMBIO ---
        agente_i = np.random.randint(0, n_agentes)
        decision = np.random.rand()
        
        # Caso A: Transacción Comercial
        if decision < p_trans:
            agente_j = np.random.randint(0, n_agentes)
            while agente_i == agente_j: 
                agente_j = np.random.randint(0, n_agentes)
            
            monto = np.random.rand() * (np.mean(efectivo)) # Dinero cambiado por la Regla 3
            
            # --- COMPROBACIÓN DE SOLVENCIA (Lógica General) ---
            # Antes de intentar pagar, verificamos si el agente tiene capacidad financiera total.
            # Capacidad = Efectivo + Ahorros + (Límite Crédito - Deuda Actual)
            # Matemáticamente esto es: Efectivo + Cuenta_Banco + Limite_Credito
            capacidad_total = efectivo[agente_i] + cuenta_banco[agente_i] + l_credito
            
            if capacidad_total < monto:
                continue # La transacción se cancela porque no hay fondos suficientes (ni crédito)

            if efectivo[agente_i] >= monto:     # Si se despone de efectivo -> proceso de siempre
                efectivo[agente_i] -= monto
                efectivo[agente_j] += monto
            else:                               # Si no se tiene efectivo toca acudir al banco

                # Gestión de liquidez (Retirada / Crédito)
                deficit = monto - efectivo[agente_i]
                
                # 1. Retirar de ahorros
                if cuenta_banco[agente_i] > 0:
                    retirada = min(cuenta_banco[agente_i], deficit)  #No puede quedarse en numeros rojos sin pedir crédito
                    cuenta_banco[agente_i] -= retirada
                    efectivo[agente_i] += retirada
                    reservas_banco -= retirada
                    deficit -= retirada
                
                # 2. Pedir crédito
                capacidad_endeudamiento = l_credito + cuenta_banco[agente_i]
                if deficit > 0 and capacidad_endeudamiento > 0:
                    prestamo = min(deficit, capacidad_endeudamiento)
                    cuenta_banco[agente_i] -= prestamo
                    efectivo[agente_i] += prestamo
                    reservas_banco -= prestamo
                    deficit -= prestamo
                
                # Pago final (si es posible)
                pago_real = monto - deficit
                if pago_real > 0:
                    efectivo[agente_i] -= pago_real
                    efectivo[agente_j] += pago_real

        # Caso B: Gestión de Ahorros (Depósito/Retirada voluntaria)
        elif decision < (p_trans + p_banco):
            if efectivo[agente_i] > u_ahorro:
                exceso = efectivo[agente_i] - u_ahorro
                efectivo[agente_i] -= exceso
                cuenta_banco[agente_i] += exceso
                reservas_banco += exceso
            
            elif efectivo[agente_i] < u_necesidad:
                falta = u_necesidad - efectivo[agente_i]
                if cuenta_banco[agente_i] > 0:
                    retirada = min(cuenta_banco[agente_i], falta)
                    cuenta_banco[agente_i] -= retirada
                    efectivo[agente_i] += retirada
                    reservas_banco -= retirada

        # --- REGISTRO DE DATOS ---
        if t % pasos_guardado == 0:
            depositos_totales = 0.0
            for k in range(n_agentes):
                if cuenta_banco[k] > 0: 
                    depositos_totales += cuenta_banco[k]
            
            if idx < n_snapshots: # Protección para no salirnos del array
                hist_M1[idx] = np.sum(efectivo) + depositos_totales
                hist_reservas[idx] = reservas_banco
                # Guardamos la foto de la riqueza actual para el GIF
                hist_riqueza[idx, :] = efectivo + cuenta_banco
                idx += 1
            
    # Recortamos los arrays para quitar los ceros que sobran al final.
    return efectivo, cuenta_banco, hist_M1[:idx], hist_reservas[:idx], hist_riqueza[:idx, :]


# --- EJECUCIÓN Y ANÁLISIS ---
print("--- Iniciando simulación (Bank Agent Model - IDEALIZADO) ---")
start_time = time.time()

efectivo_final, cuentas_final, historial_M1, historial_reservas, historial_riqueza = ejecutar_simulacion_banco(
    numero_agentes, dinero_inicial, pasos_simulacion, frecuencia_liquidacion,
    tipo_interes_depositos, tipo_interes_prestamos,
    prob_transaccion, prob_interactuar_banco,
    umbral_ahorro, umbral_necesidad, limite_credito,
    pasos_guardado 
)

print(f"Tiempo de ejecución: {time.time() - start_time:.2f} s")

# Cálculo de métricas finales
deuda_total = np.sum(np.abs(cuentas_final[cuentas_final < 0]))
reservas_finales = historial_reservas[-1]
n_deudores = np.sum(cuentas_final < 0)

print("\n--- Resultados Finales ---")
print(f"Reservas del Banco: {reservas_finales:,.0f}")
print(f"Deuda Total Agregada: {deuda_total:,.0f}")
print(f"Porcentaje de Deudores: {100 * n_deudores / numero_agentes:.1f}%")

# --- VISUALIZACIÓN ---
plt.figure(figsize=(12, 6))

# 1. Distribución de Riqueza Neta
plt.subplot(1, 2, 1)
riqueza_neta = efectivo_final + cuentas_final
plt.hist(riqueza_neta, bins=50, density=True, alpha=0.7, color='skyblue', edgecolor='black')

# Curva teórica (Boltzmann-Gibbs)
x = np.linspace(0, np.max(riqueza_neta), 100)
T = dinero_inicial # Temperatura efectiva
y = funcion_boltzmann(x, T)
plt.plot(x, y, 'r--', linewidth=2, label='Boltzmann-Gibbs (Teórica)')
plt.legend()

plt.title('Distribución de Riqueza Neta (Idealizado)')
plt.xlabel('Riqueza (m)')
plt.ylabel('P(m)')
plt.grid(True, alpha=0.3)

# 2. Evolución Macroeconómica
plt.subplot(1, 2, 2)
t_axis = np.arange(len(historial_M1)) * pasos_guardado
plt.plot(t_axis, historial_M1, label='M1 (Oferta Monetaria)', color='blue')
plt.plot(t_axis, historial_reservas, label='Reservas Bancarias', color='red', linestyle='--')
plt.axhline(0, color='black', linewidth=0.8)
plt.title('Evolución Temporal')
plt.xlabel('Pasos de simulación')
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()



########################################################################3
# --- GENERACIÓN DEL GIF  ---
print("\nGenerando GIF de la evolución... (esto tarda un poco)")

# Creamos carpeta temporal si no existe
if not os.path.exists("temp_frames"):
    os.makedirs("temp_frames")

filenames = []
# Usamos la longitud real de los arrays recortados
total_snapshots = len(historial_M1)

# Debug: Ver por qué el histograma sale raro
max_riqueza = np.max(historial_riqueza)
min_riqueza = np.min(historial_riqueza)
print(f"Rango de Riqueza en la simulación: Min={min_riqueza:.2f}, Max={max_riqueza:.2f}")

for i in range(total_snapshots):
    fig = plt.figure(figsize=(12, 6))
    
    # --- Subplot 1: Histograma Dinámico ---
    plt.subplot(1, 2, 1)
    riqueza_momento = historial_riqueza[i]
    
    # Usamos bins='auto' para que se ajuste mejor a la distribución
    plt.hist(riqueza_momento, bins='auto', density=True, alpha=0.7, color='skyblue', edgecolor='black')
    
    # Curva teórica
    x_teorico = np.linspace(0, np.max(riqueza_momento), 100)
    T = dinero_inicial
    y_teorico = funcion_boltzmann(x_teorico, T)
    plt.plot(x_teorico, y_teorico, 'r--', linewidth=2, label='Boltzmann-Gibbs')
    plt.legend()

    plt.title(f'Distribución Riqueza (t={i*pasos_guardado})')
    plt.xlabel('Riqueza')
    plt.ylabel('P(m)')
    plt.grid(True, alpha=0.3)
    
    # --- Subplot 2: Evolución Macro Dinámica ---
    plt.subplot(1, 2, 2)
    t_axis = np.arange(i+1) * pasos_guardado
    
    # Datos hasta el momento actual
    data_M1 = historial_M1[:i+1]
    data_Res = historial_reservas[:i+1]
    
    plt.plot(t_axis, data_M1, label='M1', color='blue')
    plt.plot(t_axis, data_Res, label='Reservas', color='red', linestyle='--')
    plt.axhline(0, color='black', linewidth=0.8)
    
    # Ajuste dinámico de ejes
    # El eje X se mueve con el tiempo para que la línea siempre ocupe todo el ancho
    plt.xlim(0, max(t_axis[-1], pasos_guardado)) 
    
    # El eje Y se adapta a lo que haya pasado HASTA AHORA
    current_max = max(np.max(data_M1), np.max(data_Res))
    current_min = min(np.min(data_M1), np.min(data_Res))
    
    # Le doy un poco de margen (10%) por arriba y por abajo.
    # Si no hago esto, la línea toca el techo y el suelo de la gráfica y queda muy "apretado".
    # Así queda mejor visualmente.
    margin = (current_max - current_min) * 0.1 if current_max != current_min else 1000
    plt.ylim(current_min - margin, current_max + margin)
    
    plt.title('Evolución Macro (Zoom Dinámico)')
    plt.xlabel('Tiempo (Pasos de simulación)')
    plt.ylabel('Cantidad Monetaria (Unidades)')
    plt.legend(loc='upper left')
    plt.grid(True, alpha=0.3)
    
    # Guardar frame
    filename = f"temp_frames/frame_{i}.png"
    plt.savefig(filename)
    filenames.append(filename)
    plt.close(fig)

# Montar el GIF
print("Montando frames...")
frames = [iio.imread(f) for f in filenames]
iio.imwrite('bank_agent_idealized.gif', frames, duration=100, loop=0) # duration en ms (100ms = 10fps)

# Borrar basura
print("Limpiando archivos temporales...")
for f in filenames:
    os.remove(f)
os.rmdir("temp_frames")

print("GIF guardado como 'bank_agent_idealized.gif'.")
