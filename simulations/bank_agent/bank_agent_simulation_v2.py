# bank_agent_simulation.py
# Modelo con Agente Bancario que cobra y paga intereses
# Extensión del modelo de reserva fraccionaria incorporando la dinámica de tipos de interés

import numpy as np
import matplotlib.pyplot as plt
import time  # para medir tiempos


# --- PARÁMETROS DEL MODELO ---
numero_agentes = 1000
dinero_inicial = 1000.0  # Cada agente empieza con esto
dinero_total_inicial = numero_agentes * dinero_inicial  # M0 del sistema

# --- PARÁMETROS DEL BANCO ---
# Ojo! Estos tipos son por cada liquidación, no anuales
tipo_interes_depositos = 0.0001   # Lo que el banco PAGA a los ahorradores (interés pasivo)
tipo_interes_prestamos = 0.0003  # Lo que el banco COBRA a los deudores (interés activo)
# El spread (diferencia) es lo que gana el banco: 0.0003 - 0.0001 = 0.0002

frecuencia_liquidacion = 100  # Cada cuántas transacciones se calculan los intereses

# --- PARÁMETROS DE COMPORTAMIENTO DE LOS AGENTES ---
# Esto controla qué hacen los agentes en cada paso
prob_transaccion = 0.9   # 90% de las veces hacen transacciones comerciales
prob_interactuar_banco = 0.1  # 10% de las veces van al banco

# Umbrales para decidir si ahorrar o pedir prestado
umbral_ahorro = 1.5 * dinero_inicial  # Si tienen más de esto, depositan en el banco
umbral_necesidad = 0.2 * dinero_inicial  # Si tienen menos de esto, sacan del banco o piden prestado

# Límite de crédito: cuánto se puede endeudar un agente
limite_credito = 5 * dinero_inicial  # Máximo 5 veces el dinero inicial

# --- TIEMPO DE SIMULACIÓN ---
pasos_simulacion = 1_000_000  # 1 millón de pasos


def ejecutar_simulacion_banco():
    """
    Simula el modelo con agente bancario.
    
    Cada agente tiene:
    - efectivo: dinero "en el bolsillo" (puede hacer transacciones directas)
    - cuenta_banco: saldo en el banco (positivo = ahorro, negativo = deuda)
    
    El banco tiene:
    - reservas: dinero físico en la caja fuerte
    - capital: lo que gana por el spread de intereses
    """
    
    # --- INICIALIZACIÓN ---
    # Todos los agentes empiezan con su dinero en efectivo
    efectivo = np.full(numero_agentes, dinero_inicial, dtype=np.float64)
    
    # Las cuentas bancarias empiezan en cero (nadie ha depositado ni pedido prestado)
    cuenta_banco = np.zeros(numero_agentes, dtype=np.float64)
    
    # El banco empieza sin reservas (todo el dinero está en manos del público)
    reservas_banco = 0.0
    
    # --- HISTORIAL PARA GRÁFICOS ---
    # Guardamos datos cada 1000 pasos para ver la evolución
    historial_M1 = []  # Masa monetaria: efectivo + depósitos
    historial_reservas = []  # Reservas del banco
    
    tiempo_inicio = time.time()
    
    # --- BUCLE PRINCIPAL ---
    for t in range(pasos_simulacion):
        
        # ============================================
        # PASO 1: LIQUIDACIÓN DE INTERESES (periódica)
        # ============================================
        if t % frecuencia_liquidacion == 0 and t > 0:
            # El banco paga intereses a los que tienen depósitos (cuenta > 0)
            mascara_depositantes = cuenta_banco > 0
            intereses_a_pagar = np.sum(cuenta_banco[mascara_depositantes]) * tipo_interes_depositos
            
            # El banco cobra intereses a los que tienen deuda (cuenta < 0)
            mascara_deudores = cuenta_banco < 0
            intereses_a_cobrar = np.sum(np.abs(cuenta_banco[mascara_deudores])) * tipo_interes_prestamos
            
            # Actualizamos las cuentas individuales
            # Ojo! Para los depositantes, su cuenta SUBE (ganan intereses)
            cuenta_banco[mascara_depositantes] *= (1 + tipo_interes_depositos)
            # Para los deudores, su deuda AUMENTA (deben más)
            cuenta_banco[mascara_deudores] *= (1 + tipo_interes_prestamos)
            
            # El banco gana la diferencia (esto es una simplificación)
            reservas_banco += (intereses_a_cobrar - intereses_a_pagar)
        
        # ============================================
        # PASO 2: ACTIVIDAD DE UN AGENTE
        # ============================================
        # Elegimos un agente al azar
        agente_i = np.random.randint(0, numero_agentes)
        
        # --- Decisión: ¿Transacción comercial o ir al banco? ---
        if np.random.rand() < prob_transaccion:
            # ========================================
            # TRANSACCIÓN COMERCIAL (el agente i paga a j)
            # ========================================
            agente_j = np.random.randint(0, numero_agentes)
            while agente_i == agente_j:
                agente_j = np.random.randint(0, numero_agentes)
            
            # Cantidad a pagar: fracción aleatoria del efectivo promedio
            monto = np.random.rand() * np.mean(efectivo)
            
            # Caso 1: El agente tiene suficiente efectivo
            if efectivo[agente_i] >= monto:
                efectivo[agente_i] -= monto
                efectivo[agente_j] += monto
                
            else:
                # Caso 2: No tiene suficiente efectivo, necesita recurrir al banco
                deficit = monto - efectivo[agente_i]
                
                # Primero: intentar sacar de sus ahorros (si tiene)
                if cuenta_banco[agente_i] > 0:
                    retirada = min(cuenta_banco[agente_i], deficit)
                    cuenta_banco[agente_i] -= retirada
                    efectivo[agente_i] += retirada
                    reservas_banco -= retirada  # El banco suelta efectivo
                    deficit -= retirada
                
                # Segundo: si sigue faltando, pedir un préstamo
                if deficit > 0:
                    # Comprobamos que no supere el límite de crédito
                    deuda_actual = -cuenta_banco[agente_i] if cuenta_banco[agente_i] < 0 else 0
                    espacio_credito = limite_credito - deuda_actual
                    
                    if espacio_credito >= deficit:
                        prestamo = deficit
                        cuenta_banco[agente_i] -= prestamo  # Su cuenta se vuelve más negativa
                        efectivo[agente_i] += prestamo
                        reservas_banco -= prestamo  # El banco suelta efectivo
                
                # Si ahora tiene el dinero, hace la transacción
                if efectivo[agente_i] >= monto:
                    efectivo[agente_i] -= monto
                    efectivo[agente_j] += monto
        
        else:
            # ========================================
            # INTERACCIÓN CON EL BANCO (ahorro/retiro voluntario)
            # ========================================
            
            # Comportamiento de "ahorrador": si tiene mucho efectivo, deposita
            if efectivo[agente_i] > umbral_ahorro:
                exceso = efectivo[agente_i] - umbral_ahorro
                efectivo[agente_i] -= exceso
                cuenta_banco[agente_i] += exceso
                reservas_banco += exceso  # El dinero entra en la caja del banco
            
            # Comportamiento de "necesitado": si tiene poco efectivo, retira
            elif efectivo[agente_i] < umbral_necesidad:
                necesidad = umbral_necesidad - efectivo[agente_i]
                
                # Solo puede retirar si el banco tiene liquidez
                if reservas_banco >= necesidad:
                    efectivo[agente_i] += necesidad
                    cuenta_banco[agente_i] -= necesidad  # Puede quedarse negativo (deuda)
                    reservas_banco -= necesidad
        
        # --- Guardar historial cada 1000 pasos ---
        if t % 1000 == 0:
            # M1 = efectivo en manos del público + depósitos
            depositos_totales = np.sum(cuenta_banco[cuenta_banco > 0])
            M1 = np.sum(efectivo) + depositos_totales
            historial_M1.append(M1)
            historial_reservas.append(reservas_banco)
    
    print(f"Simulación terminada en {time.time() - tiempo_inicio:.2f} segundos")
    
    return efectivo, cuenta_banco, historial_M1, historial_reservas


# --- EJECUCIÓN ---
if __name__ == "__main__":
    print("--- Simulación con Agente Bancario ---")
    print(f"Agentes: {numero_agentes}")
    print(f"Dinero inicial por agente: {dinero_inicial}")
    print(f"Tipo interés depósitos: {tipo_interes_depositos}")
    print(f"Tipo interés préstamos: {tipo_interes_prestamos}")
    print(f"Spread bancario: {tipo_interes_prestamos - tipo_interes_depositos}")
    print(f"Pasos: {pasos_simulacion:,}")
    print()
    
    efectivo_final, cuentas_final, hist_M1, hist_reservas = ejecutar_simulacion_banco()
    
    # Riqueza neta de cada agente = efectivo + saldo en banco
    riqueza_neta = efectivo_final + cuentas_final
    
    # --- ESTADÍSTICAS ---
    print("\n--- Resultados Finales ---")
    print(f"Efectivo total en circulación: {np.sum(efectivo_final):,.0f}")
    print(f"Depósitos totales: {np.sum(cuentas_final[cuentas_final > 0]):,.0f}")
    print(f"Deuda total: {np.sum(np.abs(cuentas_final[cuentas_final < 0])):,.0f}")
    print(f"Reservas del banco: {hist_reservas[-1]:,.0f}")
    
    n_deudores = np.sum(cuentas_final < 0)
    n_ahorradores = np.sum(cuentas_final > 0)
    print(f"Agentes deudores: {n_deudores} ({100*n_deudores/numero_agentes:.1f}%)")
    print(f"Agentes ahorradores: {n_ahorradores} ({100*n_ahorradores/numero_agentes:.1f}%)")
    
    
    # --- GRÁFICO 1: DISTRIBUCIÓN DE RIQUEZA ---
    plt.figure(figsize=(14, 6))
    
    plt.subplot(1, 2, 1)
    plt.hist(riqueza_neta, bins=100, density=True, alpha=0.7, color='royalblue', 
             edgecolor='blue', label='Riqueza Neta')
    plt.axvline(0, color='k', linestyle='--', alpha=0.5, label='m = 0')
    plt.title('Distribución de Riqueza Neta (Efectivo + Banco)')
    plt.xlabel('Riqueza (m)')
    plt.ylabel('Densidad P(m)')
    plt.yscale('log')  # Escala log para ver si sale Laplace (debería ser una V invertida)
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # --- GRÁFICO 2: EVOLUCIÓN MACROECONÓMICA ---
    plt.subplot(1, 2, 2)
    pasos_tiempo = np.arange(len(hist_M1)) * 1000  # Cada punto es 1000 pasos
    plt.plot(pasos_tiempo, hist_M1, 'b-', label='M1 (Oferta Monetaria)', linewidth=1.5)
    plt.plot(pasos_tiempo, hist_reservas, 'r--', label='Reservas del Banco', linewidth=1.5)
    plt.axhline(dinero_total_inicial, color='gray', linestyle=':', alpha=0.5, label='M0 inicial')
    plt.title('Evolución Macroeconómica')
    plt.xlabel('Paso de simulación')
    plt.ylabel('Cantidad de dinero')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('../../results/plots/bank_agent/bank_agent_simulation.pdf')
    plt.show()
    
    print("\n--- Gráfico guardado en results/plots/bank_agent/ ---")
