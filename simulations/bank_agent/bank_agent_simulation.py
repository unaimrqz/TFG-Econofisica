import numpy as np
import matplotlib.pyplot as plt
import time

# --- PARÁMETROS DEL MODELO ---
N_AGENTES = 1000
DINERO_INICIAL = 1000.0
DINERO_TOTAL = N_AGENTES * DINERO_INICIAL

# Parámetros del Banco
TASA_INTERES_DEPOSITO = 0.0001  # Interés pasivo (lo que paga el banco)
TASA_INTERES_PRESTAMO = 0.0003  # Interés activo (lo que cobra el banco)
FRECUENCIA_INTERESES = 100      # Cada cuántas transacciones globales se liquidan intereses

# Parámetros de Comportamiento de los Agentes
PROBABILIDAD_TRANSACCION = 0.9  # Probabilidad de que ocurra un intercambio comercial
PROBABILIDAD_BANCO = 0.1        # Probabilidad de que un agente interactúe con el banco

UMBRAL_AHORRO = 1.5 * DINERO_INICIAL  # Si efectivo > esto, depositan el exceso
UMBRAL_NECESIDAD = 0.2 * DINERO_INICIAL # Si efectivo < esto, intentan retirar o pedir prestado

PASOS_SIMULACION = 1_000_000

def simular_banco_agente():
    # --- INICIALIZACIÓN ---
    # efectivo: Dinero líquido en mano (M0 en manos del público)
    efectivo = np.full(N_AGENTES, DINERO_INICIAL, dtype=np.float64)
    
    # cuentas: Saldo en el banco (>0: Depósito, <0: Deuda)
    cuentas = np.zeros(N_AGENTES, dtype=np.float64)
    
    # reserva_bancaria: Dinero físico en la caja fuerte del banco (M0 en reservas)
    # Inicialmente el banco no tiene nada, todo el dinero está fuera.
    reserva_bancaria = 0.0 
    
    # Historial para gráficas
    historia_dinero_total = [] # M1 = Efectivo + Depósitos
    historia_reserva = []
    
    start_time = time.time()
    
    for t in range(PASOS_SIMULACION):
        
        # --- 1. DINÁMICA DE INTERESES ---
        if t % FRECUENCIA_INTERESES == 0:
            # El banco paga intereses a los depósitos
            intereses_a_pagar = np.sum(cuentas[cuentas > 0]) * TASA_INTERES_DEPOSITO
            
            # El banco cobra intereses a los préstamos
            intereses_a_cobrar = np.sum(np.abs(cuentas[cuentas < 0])) * TASA_INTERES_PRESTAMO
            
            # Balance del banco (Ganancia = Cobrado - Pagado)
            # En este modelo simple, asumimos que el banco "crea" el dinero de los intereses pasivos
            # y "destruye" el de los activos, o que salen de su reserva.
            # Para ser consistentes con la conservación, los intereses deben salir de la reserva.
            
            # Aplicar a cuentas individuales
            cuentas[cuentas > 0] *= (1 + TASA_INTERES_DEPOSITO)
            cuentas[cuentas < 0] *= (1 + TASA_INTERES_PRESTAMO) # Aumenta la deuda
            
            # Ajuste de la reserva física del banco (simplificación: el banco es solvente infinito por ahora)
            # Si el banco paga intereses, su reserva baja (virtualmente). 
            # Si cobra, su reserva sube.
            reserva_bancaria += (intereses_a_cobrar - intereses_a_pagar)

        # --- 2. DINÁMICA DE AGENTES ---
        agente_i = np.random.randint(0, N_AGENTES)
        
        if np.random.rand() < PROBABILIDAD_TRANSACCION:
            # --- TRANSACCIÓN COMERCIAL (i paga a j) ---
            agente_j = np.random.randint(0, N_AGENTES)
            while agente_i == agente_j: agente_j = np.random.randint(0, N_AGENTES)
            
            monto = np.random.rand() * np.mean(efectivo) # Intercambio aleatorio escalado
            
            # Si i tiene efectivo, paga
            if efectivo[agente_i] >= monto:
                efectivo[agente_i] -= monto
                efectivo[agente_j] += monto
            else:
                # Si no tiene efectivo, intenta sacar del banco o pedir prestado AUTOMÁTICAMENTE
                deficit = monto - efectivo[agente_i]
                
                # 1. Intentar retirar de ahorros
                if cuentas[agente_i] > 0:
                    retirada = min(cuentas[agente_i], deficit)
                    cuentas[agente_i] -= retirada
                    efectivo[agente_i] += retirada
                    reserva_bancaria -= retirada
                    deficit -= retirada
                
                # 2. Si sigue faltando, pedir crédito (hasta cierto límite, ej: 5 veces su dinero inicial)
                limite_credito = 5 * DINERO_INICIAL
                if deficit > 0 and (cuentas[agente_i] - deficit) > -limite_credito:
                    prestamo = deficit
                    cuentas[agente_i] -= prestamo # Se vuelve negativo (deuda)
                    efectivo[agente_i] += prestamo
                    reserva_bancaria -= prestamo # El banco suelta efectivo
                    deficit = 0
                
                # Si consiguió el dinero, paga
                if efectivo[agente_i] >= monto:
                    efectivo[agente_i] -= monto
                    efectivo[agente_j] += monto

        else:
            # --- INTERACCIÓN CON EL BANCO (Depósito/Retiro voluntario) ---
            # Comportamiento de "Ahorrador"
            if efectivo[agente_i] > UMBRAL_AHORRO:
                exceso = efectivo[agente_i] - UMBRAL_AHORRO
                efectivo[agente_i] -= exceso
                cuentas[agente_i] += exceso
                reserva_bancaria += exceso
            
            # Comportamiento de "Necesitado"
            elif efectivo[agente_i] < UMBRAL_NECESIDAD:
                necesidad = UMBRAL_NECESIDAD - efectivo[agente_i]
                # Retirar o pedir prestado (lógica simplificada: el banco da si tiene reserva)
                if reserva_bancaria > necesidad: # Solo si el banco tiene liquidez
                    efectivo[agente_i] += necesidad
                    cuentas[agente_i] -= necesidad
                    reserva_bancaria -= necesidad

        # Guardar datos cada cierto tiempo
        if t % 1000 == 0:
            M1 = np.sum(efectivo) + np.sum(cuentas[cuentas>0])
            historia_dinero_total.append(M1)
            historia_reserva.append(reserva_bancaria)

    print(f"Simulación terminada en {time.time() - start_time:.2f}s")
    return efectivo, cuentas, historia_dinero_total, historia_reserva

# --- EJECUCIÓN Y GRÁFICAS ---
if __name__ == "__main__":
    efectivo_final, cuentas_final, hist_M1, hist_reserva = simular_banco_agente()
    
    riqueza_neta = efectivo_final + cuentas_final
    
    # Gráfico 1: Distribución de Riqueza Neta
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.hist(riqueza_neta, bins=100, density=True, alpha=0.7, label='Riqueza Neta')
    plt.axvline(0, color='k', linestyle='--', alpha=0.5)
    plt.title('Distribución de Riqueza Neta (Efectivo + Banco)')
    plt.xlabel('Riqueza')
    plt.ylabel('Densidad')
    plt.yscale('log') # Para ver si sale Laplace
    plt.legend()
    
    # Gráfico 2: Evolución de la Masa Monetaria
    plt.subplot(1, 2, 2)
    plt.plot(hist_M1, label='M1 (Oferta Monetaria)')
    plt.plot(hist_reserva, label='Reservas del Banco')
    plt.title('Evolución Macroecónomica')
    plt.xlabel('Tiempo (x1000 pasos)')
    plt.legend()
    
    plt.tight_layout()
    plt.show()
