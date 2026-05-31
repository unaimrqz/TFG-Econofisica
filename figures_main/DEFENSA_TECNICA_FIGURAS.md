# Guía de Defensa Técnica y Computacional de las Figuras (TFG Econofísica)

Este documento recoge en detalle la arquitectura técnica, las decisiones numéricas, el procesamiento de datos y la implementación computacional de las figuras del proyecto (tanto de la memoria como de la presentación). Está diseñado específicamente como **material de apoyo para la defensa ante el tribunal**, proporcionando argumentos sólidos sobre el "cómo" y el "por qué" de las decisiones metodológicas.

---

## 1. Stack Tecnológico y Lenguajes

Todas las figuras y simulaciones han sido creadas utilizando **Python 3.x** bajo un entorno virtual de Conda (`econofisica_env`), asegurando la reproducibilidad.
* **Cálculo Numérico y Vectorización:** `numpy` para arrays, matrices y operaciones matemáticas de bajo nivel.
* **Aceleración (JIT Compilation):** `numba` (`@njit`). Fundamental. Las simulaciones de Monte Carlo basadas en agentes involucran millones de iteraciones (bucle `for` explícito). Python puro es interpretado y muy lento para esto. Numba compila la función a código máquina (LLVM) en tiempo de ejecución, logrando rendimientos similares a C++ o Fortran.
* **Procesamiento de Datos:** `pandas` para estructurar y ponderar los microdatos masivos empíricos (como la Encuesta Financiera de las Familias del Banco de España).
* **Ajustes y Estadística:** `scipy.stats` (para distribuciones teóricas, e.g., Exponencial, Gamma, Pareto, y convoluciones).
* **Renderizado y Gráficos:** `matplotlib.pyplot` y `mpl_toolkits.mplot3d`. Se ha customizado dinámicamente mediante `plt.rcParams` para separar gráficas de memoria ("Word") y de presentación (con fuentes e isometrías escaladas).

---

## 2. Metodología de Simulación Estocástica (Monte Carlo)

### 2.1. Escala Temporal y Convergencia (MCS)
* **Unidad de tiempo (Monte Carlo Step - MCS):** En los procesos estocásticos de intercambio, un MCS o "ronda" equivale a $N$ iteraciones de pares, donde $N$ es el número de agentes. Esto se hace para garantizar que, en promedio, cada agente interacciona una vez por cada unidad de tiempo macroscópica.
* **Verificación de Equilibrio (Estacionariedad):** En los modelos de intercambio (Chakraborti, multiplicativos), el sistema se deja evolucionar un régimen transitorio ("termalización") de miles de MCS antes de tomar medidas. La invarianza de la entropía de Shannon $S(t) = -\sum p_i \ln p_i$ se utiliza empíricamente como criterio de parada o estado estacionario.

### 2.2. Manejo Numérico en Restricciones (Reserva Fraccionaria y Deuda)
* En el modelo de **Reserva Fraccionaria**, las transacciones ocurren a nivel local (agente a agente), pero interactúan con un límite global: la deuda total macroscópica no puede superar $M_{max} = M_0 / R$.
* Computacionalmente, antes de consolidar el cambio contable (`delta = 1.0`), la simulación calcula el "estado de deuda virtual" resultante de la transferencia. Sólo si $D_{actual} + \text{Cambio} \leq D_{max}$, la transacción se actualiza. Esto imita la denegación de crédito sistémico sin necesidad de un ente regulador explícito calculando cada paso, siendo eficiente a nivel $O(1)$.

---

## 3. Tratamiento de Datos Empíricos (Ej: Riqueza EFF - Banco de España)

Uno de los puntos más críticos a nivel numérico es representar la desigualdad real empírica. 

### 3.1. Factor de Elevación (Pesos de Muestreo)
En la Encuesta Financiera de las Familias (EFF), los hogares híper-ricos están sobremuestreados deliberadamente porque son escasos estadísticamente. Para pintar la PDF (Función de Densidad C. de Probabilidad) o CCDF, no se puede hacer un histograma crudo.
* **Técnica:** Se utiliza la variable de **peso de muestreo** o factor de elevación (representando cuántos hogares reales equivale ese hogar entrevistado en la macroeconomía).
* **Librería/Código:** Al hacer `np.histogram`, se inyectan en el parámetro `weights=pesos_EFF`. Esto normaliza la masa de probabilidad a la economía demográfica real en vez de a la muestra sesgada.

### 3.2. Binning Lineal vs. Logarítmico
* **El problema de las colas pesadas (Pareto):** Si se utiliza un "binning" (discretización de histograma) lineal para la riqueza del mundo real o el modelo de Chakraborti Heterogéneo, el 99% de los agentes caen en los 2 primeros bines, y los mega-ricos (cola de Pareto) quedan marginados a 1 individuo por bin lejano. En un plot normal o log-log, esto produce ruido estadístico tremendo al fondo (es la típica cola difuminada como un plumero visual).
* **Solución (Log-Bins):** Generar los límites de los bines en base logarítmica (ej. `np.logspace(...)`). Así, los intervalos son estrechos donde hay poca riqueza y muy amplios donde hay billones. 

### 3.3. Uso de CCDF (Rank-Frequency Plots)
Debido a la incomodidad de justificar el ancho de los bines, muchas figuras optan por el plot de CCDF (Probabilidad de que la riqueza $X > x$). 
* **Ventaja analítica:** Integrar la PDF empírica suaviza drásticamente el ruido discreto. Además, si $P(x) \propto x^{-(1+\alpha)}$, entonces CCDF $\propto x^{-\alpha}$. Computacionalmente es tan rudimentario y robusto como clasificar (sort) el array de riquezas de mayor a menor y asignar $Y(k) = k / N$ (Rank-frequency plot). Con esto no intervienen bines artificiales.

---

## 4. Geometría del Espacio de Fases (Figuras 3D Simplex y Esfera)

* **Símplex 3D:** Modela la **restricción aditiva lineal** ($m_1 + m_2 + m_3 = M$). Su codificación genera un hiperplano triangular en el octante estrictamente positivo (ya que $m_i \geq 0$). El algoritmo computa los vértices y usa `Poly3DCollection` de Matplotlib.
* **Esfera 3D:** Modela la **restricción cuadrática** de las variables mecánicas clásicas (momento y posición: $\sum q_i^2 = R^2$). Computacionalmente usa coordenadas esféricas (`np.meshgrid` con senos y cosenos) para trazar el `wireframe` transparente. 
* *Nota Técnica de Renderizado:* A fin de evitar el "z-order bug" de Matplotlib (que oculta a veces esferas detrás de puntos incorrectamente o distorsiona el fondo), se estableció un tipo de proyección ortográfica (`ax.set_proj_type('ortho')`). Esto anula la fuga de perspectiva, forzando a que las proporciones se mantengan puras desde la vista 3D.

---

## 5. Banco de Preguntas Críticas y Respuestas Clave

### *P1: "Veo que en los modelos teóricos realiza un gran número de simulaciones pero con N = 5000 agentes. ¿No es un tamaño de sistema muy pequeño comparado con la economía real? ¿Cómo nos aseguramos de que los efectos de tamaño finito (Finite-Size Effects) no invalidan el ajuste continuo de Gibbs-Boltzmann?"*
> **Defensa:** El tamaño $N=5000$ es una decisión computacional balanceada (heurística geométrica). De hecho, he estudiado explícitamente y programado simulaciones de _Efectos de Tamaño Finito_. A medida que $N$ crece, la entropía real mediante la aproximación de Stirling se acopla a la de la termodinámica estacionaria límite, mitigando el error $O(1/N)$. Con $N=5000$, la ocupación promedio por estado en equilibrio es bastante ruidosa localmente, pero al realizar la función de densidad de probabilidad, la ley de los grandes números (y el promediado temporal tras la termalización mecánica estática) permite obtener un R² del ajuste exponencial superior a 0.99 de forma rápida. Hacer $N=1.000.000$ colapsaría el render dinámico sin aportar nueva información sustancial a la propia PDF en escala log-y.

### *P2: "En el código y gráficas, ¿cómo se asegura de que lo que llama 'estado estacionario' realmente se ha alcanzado antes de grabar los resultados u obtener la distribución promedio?"*
> **Defensa:** A nivel computacional se utiliza métricas entrópicas y dinámicas de convergencia. El tracker interno (en el código de evolución) evalúa la ganancia de entropía a medida que transcurren las rondas de intercambio. El sistema relaja a una tasa decreciente típica en los sistemas térmicos (relajación asintótica / $e^{-t/\tau}$). Solo se toma por definitivo el snapshot del _array_ de dinero cuando la fluctuación derivada de dicha Entropía de Shannon entre dos ventanas temporales $T$ cae por debajo de un umbral numérico casi probabilísticamente sub-estocástico, o bien cuando ha pasado un número de Monte Carlo Steps (mcs) empíricamente precalculado muy superior al tiempo de relajación fundamental.

### *P3: "Para el análisis de los datos empíricos de desigualdad del Banco de España, observamos que pinta la cola derecha usando Ley de Pareto. A nivel computacional, ¿cómo determina a partir de qué punto de dinero de corte ('threshold') comienza la distribución de Pareto para realizar la regresión?"*
> **Defensa:** El ajuste o "fitting" de una cola pesada no puede hacerse al ojo (linealizando el log-log asumiendo normalidad). Existen dos técnicas usadas numéricamente en la literatura para extraer el $\alpha$. 
> 1. _Visual/Empírico (El implementado para plot simple):_ Cortar por el percentil de cola explícitamente indicado en la literatura de econofísica (ej. Top 5% o x > umbral de cola).
> 2. _Rigor Teórico (Estimación por Máxima Verosimilitud / MLE):_ Para ser matemáticamente rigurosos, se minimizaría la distancia de Kolmogorov-Smirnov entre los datos y la PDF de Pareto para buscar el $x_{min}$ óptimo (método estadístico de Clauset et al.). En las gráficas expuestas logarítmicas empíricas, la curvatura cede naturalmente el paso a una pendiente estructural recta que verificamos por OLS en escala Log-Log en dicho rango superior.

### *P4: "En el modelo con 'Reserva Fraccionaria', me genera dudas la implementación micro-estocástica. Si el límite asintótico viene fijado macroeconómicamente por M0/R, ¿cómo restringe a los agentes individualmente en su código simulado para que emerja este tope sin un ente central?"*
> **Defensa:** Excelente pregunta (se remite al script `reserva_fraccionaria...`). El algoritmo, paralelizando localmente, lleva la cuenta virtual global ($O(1)$) de `deuda_total_act`. Cuando un pair de intercambio aleatorio se produce, el "motor de pagos" evalúa la cantidad resultante de deuda requerida por dicho movimiento y si al añadir ese `delta_deuda` se supera el umbral `M_max`, la transacción _se censura / revierte silenciosamente_ a su estado microscópico previo. El mercado "se le niega crédito". Esto interrumpe la Markovianeidad uniforme sin necesidad de crear un objeto banco central que interrogué a cada uno, siendo una condición de contorno de frontera superior en el espacio estocástico y permitiendo un código altamante performante bajo `numba.njit()`.

### *P5: "Veo discrepancias en la calidad de renderizado de gráficas normales frente a los scripts sufijados en 'presentacion' en su base de código. ¿Hay algún tratamiento especial a nivel de librerías para la exposición visual aquí?"*
> **Defensa:** Sí. Matplotlib tiende a solapar los _labels_, márgenes, _ticks_ y marcos _legend_ en exportaciones complejas de baja DPI o incrustadas en PowerPoints. Para la presentación oral, se crearon scripts gemelos derivados paramétricamente (ej. `figsize=(8.5, 5.5)`, fuentes engrosadas a factor  $\times 1.25$ hasta $34$pts y ajuste en el _bounding box_ "tight"). Además, los de Word se guardan en `.png` denso, pero paralelamente se generan matrices de polígonos matriciales `.svg` vectoriales explícitos para no pixelar el zoom incondicional que requiera el Tribunal en caso de revisión pormenorizada de detalles (como las zonas estocásticas de intercambio pareto-fraccionario).

### *P6: "Mencionó usar @njit (Numba). ¿Por qué no emplearon programación matricial pura o vectorización de Numpy en su lugar si suele ser incluso más idiomática en Python?"*
> **Defensa:** La vectorización en NumPy es ideal para estados de variables síncronas que se actualizan todas a la vez por iteración matricial como un Filtro Kernel convolucional o Cellular Automatas puros a lo 'Game of Life'. Sin embargo, en nuestro problema se aplica una dinámica "asincrónica": Dos agentes seleccionados _ad hoc_ aleatoriamente ejecutan un choque interactivo cada delta de tiempo finito local. Vectorizar toda la matriz para obligarla a simular asincronicidad es profundamente tortuoso y de lenta recolección sub-matricial. El bucle `for` puro en *Numba* (LLVM) no sufre el coste de la Maquina Virtual de un bucle `for` de Python clásico (evita el GIL del interprete de bytecode y el Type-checking variable loop), por lo que lo aproxima a velocidad C de bajo nivel, siendo cientos de veces superior al "workaround" forzoso en un lenguaje vectorizado para dinámicas par a par.

### *P7: "¿Por qué en la gráfica representativa de las coordenadas generalizadas (geometría parabólica), elige un modo de 'wireframe' y proyecciones tan específicas para $q_1, q_2, q_3$ y cómo elude el solapamiento 3D con colores que usa matplotlib?"*
> **Defensa:** Al modelizar el espacio físico como esfera (constricción $q^2$), el motor 3D interactivo natural clásico presentaba una anomalía en su _z-order_. Para superarlo y comunicar puridad topológica, se ha usado `plot_wireframe` suprimiendo colores en `edgecolor` y forzando `proj_type='ortho'`. Con 'ortográfica', el rayo o segmento Z visual se mapea de form isométrica. Como el Tribunal notará, no existe perspectiva de fuga, lo que garantiza formalmente que la curva ecuatorial cruce las etiquetas $R$ tangencial y estrictamente como en los diagramas matemáticos formales de libros de Geometría Conservativa de Mecánica Analítica de Lagrange y Hamilton, previniendo engaños ópticos.

--- 

_Nota Final para el Estudiante: Si se formula alguna pregunta sobre algo inesperado en el TFG, dirija siempre su respuesta hacia cómo el diseño numérico refleja los postulados empíricos de la estadística. La robustez técnica de su código de simulación es la principal defensa de la verosimilitud de la Mecánica Estadística aplicada a finanzas._