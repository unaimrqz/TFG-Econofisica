# Plan de Trabajo: Apuntes Maestros de Econofísica
*Un puente axiomático entre la Física Estadística y la Economía*

## Filosofía del Documento
Este documento no es la memoria final estática, sino un **cuaderno de bitácora vivo y riguroso**. Su objetivo es construir la teoría econofísica desde cero, utilizando la estructura de la asignatura de "Termodinámica y Física Estadística II" (Pablo García González) como esqueleto.

Cada capítulo presentará primero el **Formalismo Físico** (repaso de apuntes) y acto seguido su **Aplicación Económica** (desarrollo del TFG y tareas de Giorgio).

---

## Estructura "Espejo" (Física $\leftrightarrow$ Economía)

### Capítulo 1: Teoría de la Probabilidad y Fundamentos Económicos
*Este capítulo se divide en tres secciones para alcanzar la profundidad requerida.*

#### 1.1. Fenómenos Aleatorios y Axiomática
*   **Física (Ref. Apuntes 1.1-1.2):**
    *   Definición de Fenómeno Aleatorio vs Determinista.
    *   Espacio de Probabilidad de Kolmogorov $\{E, \mathcal{S}, \text{Pr}\}$.
    *   Sucesos elementales vs Sucesos compuestos.
    *   Probabilidad Condicionada e Independencia.
*   **Economía (Definiciones Fundamentales):**
    *   **Definición 1:** Agente Económico (Entidad discreta).
    *   **Definición 2:** Dinero (Fiat, M0, M1) vs Riqueza (Activos + Dinero).
    *   **Definición 3:** Transacción (Intercambio conservativo).
    *   **Isomorfismo:** El Espacio de Fases Financiero $\Gamma$.
    *   Ejemplos de sucesos económicos (Desigualdad, Pobreza).

#### 1.2. Variables Aleatorias y Distribuciones
*   **Física (Ref. Apuntes 1.3):**
    *   Definición de v.a.r. $X: E \to \mathbb{R}$.
    *   CDF, PDF, Momentos (Media, Varianza, Asimetría, Curtosis).
    *   Función Característica $\Gamma_X(k)$ (Fourier).
    *   **Catálogo de Distribuciones:**
        *   Uniforme (Ignorancia).
        *   Gaussiana (Ruido térmico).
        *   Exponencial (Boltzmann).
        *   Binomial/Poisson (Eventos discretos).
*   **Economía:**
    *   El dinero $m$ como variable aleatoria.
    *   Interpretación económica de los momentos (Media = PIB per cápita, Varianza = Desigualdad, Gini).
    *   ¿Qué distribución sigue el dinero? (Debate Boltzmann vs Pareto).

#### 1.3. Sistemas de Variables y Teoremas Límite
*   **Física (Ref. Apuntes 1.4-1.5):**
    *   Vectores aleatorios $\vec{X}$. Distribuciones conjuntas y marginales.
    *   Independencia Estadística vs Correlación.
    *   Ley de los Grandes Números.
    *   **Teorema Central del Límite (TCL):** Convergencia a la Gaussiana.
    *   Herramientas: Fórmula de Stirling y Delta de Dirac.
*   **Economía:**
    *   El vector de estado económico $\vec{m} = (m_1, \dots, m_N)$.
    *   Indistinguibilidad de agentes (Simetría de la PDF conjunta).
    *   **Fallo del TCL en Economía:**
        *   Procesos Aditivos (Gaussiana) vs Multiplicativos (Log-Normal/Pareto).
        *   Restricciones de conservación (Correlación débil).

### Capítulo 2: Descripción Estadística de Sistemas Dinámicos
*   **2.1 Dinámica Microscópica:**
    *   Hamiltoniano y Ecuaciones de Movimiento (Física).
    *   Reglas de Transacción y Agentes (Economía).
*   **2.2 Ecuación de Liouville:**
    *   Conservación de la densidad de probabilidad en el espacio de fases.
    *   Teorema de Liouville: ¿Se conserva el volumen fásico financiero?
*   **2.3 Entropía e Información:**
    *   Entropía de Gibbs-Shannon $S = -k \sum p_i \ln p_i$.
    *   La Entropía como medida de desigualdad económica (Índice de Theil).
    *   Principio de Maximización de la Entropía (MaxEnt).

### Capítulo 3: Colectividad Microcanónica (Sistemas Conservativos)
*   **Física:** Sistema aislado ($E, V, N$ fijos). Postulado de equiprobabilidad a priori. Entropía de Boltzmann $S = k \ln \Omega$.
*   **Economía (Modelos Conservativos Simples):**
    *   Sistema cerrado de agentes con dinero total $M$ fijo.
    *   **Tarea 1 (Base):** Modelo de Arrastre (Draggles) / Intercambio aleatorio.
    *   Derivación combinatoria de la Distribución Exponencial (Boltzmann-Gibbs).
    *   *Simulación:* `Simple Additive Model`.

### Capítulo 4: Colectividad Canónica (Contacto con Baño Térmico)
*   **Física:** Sistema en contacto con reservorio ($T$ fija). Factor de Boltzmann $e^{-\beta E}$. Definición estadística de Temperatura $\beta = 1/kT$.
*   **Economía:**
    *   Concepto de "Temperatura Económica" ($T_{econ} = M/N$).
    *   Equivalencia entre Microcanónica (M fijo) y Canónica (M promedio fijo) en el límite termodinámico ($N \to \infty$).
    *   Fluctuaciones del dinero.

### Capítulo 5: Colectividad Macrocanónica y Sistemas Abiertos
*   **Física:** Intercambio de partículas/energía. Potencial Químico $\mu$. Gran Potencial $\Phi$.
*   **Economía (Dinero Endógeno y Bancos):**
    *   Relajación de la conservación estricta: Creación y destrucción de dinero.
    *   **Tarea 2 y 3 (Giorgio):** Modelo de Reserva Fraccionaria (Xi et al., 2005).
    *   El Banco como "Gran Reservorio".
    *   Deuda como "energía negativa" o antipartículas.
    *   Aparición de la Distribución Asimétrica de Laplace (Dos temperaturas).

### Capítulo 6: Procesos Estocásticos y Dinámica (Fuera del Equilibrio)
*   **Física:** Ecuación de Langevin. Ecuación de Fokker-Planck. Procesos de difusión.
*   **Economía (Riqueza e Inversión):**
    *   Diferencia entre Dinero (medio de cambio) y Riqueza (acumulación).
    *   **Tarea 1 (Profundización):** Procesos Multiplicativos (Yakovenko Fig. 4).
    *   Ecuación de Langevin Geométrica.
    *   Emergencia de las Leyes de Potencia (Pareto) en las colas de la distribución.
    *   Transiciones de fase: Condensación de Bose-Einstein en economía (Monopolios).

---

## Estado Actual
*   [x] **Capítulo 1:** Iniciado (`sections/1_probabilidad_y_axiomatica.tex`).
*   [ ] **Capítulo 2:** Pendiente.
*   [ ] **Capítulo 3:** Pendiente (Integrar `Simple Additive Model`).
*   [ ] **Capítulo 5:** Borrador avanzado existente (`docs/Reserva_Fraccionaria`). Integrar aquí.
