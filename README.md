# Modelización Econofísica de Distribuciones de Riqueza y Renta
> **Trabajo de Fin de Grado**  
> *Autor:* Unai Márquez Sánchez  
> *Tutor:* Giorgio Cinacchi  
> *Grado en Física — Universidad Autónoma de Madrid (UAM)*

[![Python 3.10](https://img.shields.io/badge/python-3.10-blue.svg)](https://www.python.org/)
[![Numba](https://img.shields.io/badge/numba-compiled-orange.svg)](https://numba.pydata.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

Este repositorio contiene el código de simulación numérica, los scripts de visualización y los entregables finales de mi **Trabajo de Fin de Grado en Física (Econofísica)**. El proyecto aborda la modelización de la distribución del dinero, la riqueza y la renta mediante el formalismo de la mecánica estadística, simulando modelos cinéticos de agentes (Agent-Based Models) con diferentes dinámicas de intercambio, ahorro, crédito (fricción bancaria) y regulación fiscal (impuestos). Además, se presenta una validación empírica cuantitativa utilizando los microdatos reales de la **Encuesta Financiera de las Familias (EFF)** del **Banco de España (2022)**.

---

## 📸 Demostración Visual (Dinámica de Agentes)

A continuación se muestra una animación del **Modelo de Banco Asimétrico e Intervención Estatal**. En ella se observa cómo los agentes intercambian riqueza y cómo el cobro de peajes de deuda genera un sumidero asimétrico hacia el límite de endeudamiento ($L_{debt} = -1500$), mientras que la intervención fiscal estabiliza la distribución reduciendo el Índice de Gini a través de un estado estacionario fuera del equilibrio (NESS):

![Evolución del Agente Bancario](assets/bank_agent_evolution.gif)

---

## 🧠 Fundamentos Teóricos y Modelos Científicos

El trabajo se estructura en torno a la analogía física entre los sistemas termodinámicos moleculares y los sistemas de intercambio monetario:

### 1. El Límite Aditivo (Distribución de Boltzmann-Gibbs)
En una economía cerrada y conservativa de $N$ agentes que intercambian dinero aleatoriamente sin restricciones (equivalente a colisiones elásticas entre partículas moleculares), la maximización de la entropía del sistema en condiciones de balance detallado conduce de forma analítica a una **distribución exponencial**:

$$P(m) = \frac{1}{T} \exp\left(-\frac{m}{T}\right)$$

donde la *temperatura efectiva* $T$ representa el dinero medio por agente ($T = \langle m \rangle = M_{total}/N$).

### 2. Ahorro Homogéneo (Distribución Gamma - Modelo de Chakraborti)
Al introducir la propensión al ahorro ($\lambda \in (0,1)$), los agentes conservan siempre una fracción de su riqueza antes de la transacción. Este mecanismo rompe la simetría microscópica y el balance detallado, limitando la probabilidad de que un agente se quede con cero unidades monetarias. El sistema evoluciona hacia una **distribución Gamma**:

$$P(m) = C \cdot m^\beta \exp\left(-\frac{m}{T^*}\right)$$

donde el parámetro de escala $\beta$ es una función monótona de la tasa de ahorro $\lambda$ ($\beta = 3\lambda/(1-\lambda)$). Esto modela estadísticamente la emergencia de la **clase media** (desplazamiento de la moda).

### 3. Ahorro Heterogéneo y Emergencia de Pareto (Colas Pesadas)
Si la propensión al ahorro de cada agente es heterogénea ($\lambda_i$) y se modela como una variable aleatoria distribuida uniformemente $\lambda_i \sim U(0,1)$, los agentes con $\lambda_i \to 1$ acumulan riqueza de forma indefinida, actuando como sumideros estadísticos. Esta asimetría estructural genera de forma espontánea una **cola pesada de Pareto** (ley de potencia) para rentas altas:

$$P(m) \propto m^{-(1+\alpha)} \quad \text{con } \alpha \approx 1.0$$

---

## 🏦 Dinámica con Fricción Bancaria y Regulación

Se han desarrollado dos aproximaciones para modelar el sistema financiero:

### A. Modelo Simplificado (Collision-Based con Deuda y Banco)
El dinero neto $m_i$ puede ser negativo (crédito) hasta un límite fijo $L$ ($m_i \ge -L$). Si un emisor de dinero entra en terreno negativo ($m_i < 0$), el banco cobra un peaje proporcional a la transferencia ($r_{toll}$), el cual se extrae del sistema y se redistribuye a la masa de agentes con balance positivo ($m_i > 0$).
* **Ruptura de Simetría**: Este peaje asimétrico provoca una fuerte divergencia en el Índice de Gini, colapsando a los agentes menos favorecidos contra la barrera de endeudamiento.
* **Regulación Estatal**: Un impuesto periódico sobre la riqueza positiva ($\tau$) redistribuido equitativamente (flat tax con rebate uniforme) actúa como una fuerza restauradora que estabiliza el sistema en un **NESS** (Non-Equilibrium Steady State).

### B. Modelo Institucional ABM (Agent-Based Model Core)
Simulación realista de un sistema bancario formal en el que los agentes tienen cajas separadas para efectivo ($c_i$) y cuentas de depósitos/préstamos ($b_i$). El banco liquida tasas de interés activas ($r_{dep}$) y pasivas ($r_{loan}$) de manera periódica, y aplica reglas dinámicas de liquidez comercial.

---

## 📊 Validación Empírica: España 2022

Se confrontaron los modelos numéricos frente a los microdatos reales de la **Encuesta Financiera de las Familias (EFF) de 2022** publicada por el **Banco de España**. Utilizando factores de elevación poblacional, construimos la Distribución Acumulativa Complementaria (CCDF):

* **Distribución de Riqueza Neta**: Presenta una estructura de doble clase bien definida. Una región térmica para el 90% de la población y una cola de Pareto robusta para el 10% superior con un exponente crítico de **$\alpha \approx 1.71$**.
* **Distribución de Renta Anual**: Muestra una caída mucho más pronunciada y lineal en escala doble logarítmica con **$\alpha \approx 2.60$**, lo que confirma que la renta es más igualitaria que la riqueza debido a la naturaleza aditiva de los salarios laborales en contraposición a la naturaleza multiplicativa de los rendimientos de capital.

---

## 📁 Estructura del Repositorio

El árbol del proyecto se presenta de forma limpia y profesional:

```bash
├── assets/                  # Animaciones GIFs de demostración para el README
├── documentos/              # Entregables oficiales evaluados
│   ├── MarquezSanchez_Unai_MemoriaTFG.pdf         # Memoria de TFG definitiva
│   ├── MarquezSanchez_Unai_PresentacionTFG.pdf    # PDF de las diapositivas
│   └── MarquezSanchez_Unai_PresentacionTFG.pptx   # PPTX de las diapositivas
├── figures_main/            # Scripts para la generación de figuras del TFG
│   ├── master_regimes_word.py                     # Ejecutor maestro del modelo simplificado
│   ├── master_bank_institutional_word.py          # Ejecutor maestro del modelo ABM
│   ├── bde_riqueza_ccdf_paper.py                  # Plotter del ajuste empírico de riqueza (BDE)
│   ├── bde_renta_ccdf_paper.py                    # Plotter del ajuste empírico de renta (BDE)
│   └── ...                                        # Scripts de soporte para figuras de la memoria
├── simulations/             # Backend algorítmico y núcleos físicos
│   ├── bank_agent/          # Núcleos compilados con Numba
│   │   ├── universal_bank_core.py                 # Core máster del modelo simplificado (@njit)
│   │   └── institutional_bank_core.py             # Core máster del modelo ABM institucional (@njit)
│   ├── money_models/        # Simulaciones de aditivos, multiplicativos y deuda
│   └── stochastic_processes/# Proceso estocástico Browniano de control
├── utils/                   # Utilidades del sistema
│   ├── figure_style.py      # Estilos corporativos tipográficos y de color de Matplotlib
│   └── __init__.py
├── environment.yml          # Fichero conda para crear el entorno de ejecución
├── .gitignore               # Configuración para ignorar temporales y libros con copyright
└── README.md                # Ficha de presentación del proyecto (este archivo)
```

---

## 🛠️ Instalación y Guía de Uso

El proyecto requiere de entornos Conda o virtualenvs estándar para su ejecución.

### 1. Clonar el repositorio
```bash
git clone https://github.com/tu-usuario/TFG-Econofisica.git
cd TFG-Econofisica
```

### 2. Crear el entorno de ejecución
Puedes reconstruir el entorno exacto usando Conda:
```bash
conda env create -f environment.yml
conda activate econophysics-tfg
```

O, si prefieres usar `pip`:
```bash
pip install numpy scipy matplotlib pandas numba ipykernel
```

### 3. Ejecutar las simulaciones y generar figuras
Los scripts en `figures_main/` se ejecutan desde la raíz del proyecto para importar las utilidades compartidas de visualización:

```bash
# Ejecutar la simulación multirregión y ver resultados estáticos:
python figures_main/master_regimes_word.py

# Analizar las distribuciones empíricas del Banco de España:
python figures_main/bde_riqueza_ccdf_paper.py
```

---

## 📚 Referencias Bibliográficas Seminales

1. **Yakovenko, V. M., & Rosser, J. B.** (2009). *Colloquium: Statistical mechanics of money, wealth, and income*. Reviews of Modern Physics, 81(5), 1703.
2. **Chakraborti, A., & Chakrabarti, B. K.** (2000). *Statistical mechanics of money: how saving propensity affects its distribution*. The European Physical Journal B, 17(1), 167-170.
3. **Majorana, E.** (1942). *Il valore delle leggi statistiche nella fisica e nelle scienze sociali*. Scientia, 36, 58-66.
4. **Abul-Magd, A. Y.** (2002). *Wealth distribution in an ancient Egyptian society*. Physical Review E, 66(5), 057104.
5. **Chakrabarti, B. K., Chatterjee, A., Ghosh, A., Mukherjee, S., & Tamir, B.** (2013). *Econophysics of Wealth and Income*. Cambridge University Press.