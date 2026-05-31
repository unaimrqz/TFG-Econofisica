# Guía Rápida de Sintaxis y Conceptos de Programación (Física / Econofísica)

Esta guía complementa el archivo `plot_bde_riqueza.py` para explicar de forma llana, paso a paso, **qué significa cada palabra, símbolo y concepto de programación** que estamos usando allí.

---

## 1. Módulos y Librerías (Los `import`)
Piensa en el lenguaje Python como un coche pelado. Para hacer cosas concretas (ciencia de datos), necesitas comprarle "accesorios". Esos accesorios se llaman **Librerías** (o Módulos).

```python
import pandas as pd
import numpy as np
```
- **`import`**: Le dice a Python "trae la caja de herramientas llamada pandas".
- **`pandas` y `numpy`**: Son los nombres de las cajas. Pandas sirve para leer tablas tipo Excel; Numpy sirve para hacer matemáticas ultrarrápidas con vectores y matrices.
- **`as pd`**: Le estamos poniendo un apodo o "alias". Es solo por vaguería; en vez de escribir `pandas.read_csv()` todo el rato, escribimos `pd.read_csv()`.

---

## 2. El punto (`.`) y el concepto de Objeto/Método
En Python, y en esta guía, todo se basa en el **Paradigma Orientado a Objetos (OOP)**. Piensa en un "Objeto" como una **cosa física** que hemos creado en nuestra memoria.
Por ejemplo, si la tabla de datos fuera un coche:
- El color o el tamaño son **Atributos** (cómo es).
- Arrancar o frenar son **Métodos** (qué puede hacer).

**El punto (`.`) es el operador que te permite acceder al interior** de algo (sea una librería o un objeto) para usarlos. Veamos dos casos:

### El punto en una Librería:
`np.log10(datos)` > Estás abriendo la caja Numpy (`np`), sacando la herramienta `log10` y usándola sobre una lista de datos. Es una simple **función matemática autónoma**.

### El punto en un Objeto Instanciado:
```python
df.to_numpy()
```
Aquí `df` (Data Frame) eś una tabla que ya hemos cargado. Es nuestra "cosa" particular.
- Al escribir `df.to_numpy()` estamos **llamando a un método interno** que *solamente pertenece a la tabla `df`*. Le ordenamos: "Oye tabla, conviértete a ti misma en un formato matemático crudo (vector ndarray)".

---

## 3. Clases Comunes en tu Análisis Analítico

A lo largo del código aparecen **instancias** (variables concretas nacidas de un molde prefabricado en la librería). Aquí te muestro cuáles son sus moldes o «Clases»:

1. **`DataFrame`**: Es una clase de Pandas. Representa una matriz 2D gigantesca con nombres en sus columnas (Ejemplo mental: Una hoja `Excel`). Lo creamos llamando a la función `df = pd.read_csv(...)`.
2. **`Series`**: Otra clase de Pandas. Es un vector 1D vertical. Una simple columna. Lo obtienes haciendo `df["riquezanet"]`.
3. **`ndarray`**: Es la clase estrella de `numpy`. Array N-Dimensional. Es un vector bruto optimizado en C o Fortran puramente numérico, perfecto para hacer operaciones algebraicas sin que gaste memoria RAM inútil.
4. **`Axes` (`ax`)**: Es un objeto instanciado por tu módulo de utilidades. Representa literalmente "Ese cuadrado en blanco con un eje X y un eje Y donde voy a soltar la tinta".

---

## 4. Manipulando los Datos Paso a Paso (Sintaxis extraña) 

### ¿Qué carajo es `mask` y los operadores lógicos?
```python
mask = (riqueza > 0) & (pesos > 0) & riqueza.notna() 
```
Esto es lo que matematizamos como un **filtro booleano**.
Al decirle a un vector de 6,000 datos de familias "riqueza > 0", Python aplica esa inecuación **fila por fila simultáneamente**.
- Como resultado te escupe OTRO vector de 6,000 posiciones, lleno exclusivamente de palabras `True` o `False`.
- El operador `&` intersecciona estas condiciones. Si en una casa la riqueza es positiva y el peso también se cumple, arroja `True`. 
-  A este vector de verdaderos y falsos lo llamamos `mask` porque se lo podemos colocar "encima" al vector final: `valores[mask]`. Como un literal colador de arena, Python destruye cualquier dato que correspondía al hueco `False` y así has limpiado tu CSV sin tocar las filas reales.

### ¿Por qué los corchetes `[ ]` y el `-1`?
Los corchetes en Python sirven para **Indexar** (acceder a elementos aislados de una secuencia).
- `vector[0]`: Accede a la primera familia de la tabla (en programación se empieza a contar por cero).
- `vector[999]`: Accede a la familia número 1.000 de la tabla.
- `vector[-1]`: Los números negativos empiezan a contar **desde el fondo a la inversa**. `-1` significa literalmente "dame la última variable exacta de esa lista, me da igual cuánto mida el vector". Es brutalmente útil cuando has hecho un acumulativo (nº total de hogares españoles) y está al final del todo.

### `np.argsort()`
Ordena un vector, sí... ¡pero cuidado! **No retorna tu dinero ordenadillo, Retorna las Posiciones**.
Si tienes `dinero = [1000, 10, 500]`
- argosort te saca: `[1, 2, 0]` (El elemento más pequeño estaba en la posición índice 1, el siguiente en el índice 2...)
- ¿Para qué? Porque al ordenarlos, se lo enchufas **con corchetes** a OTROS vectores `pesos[orden]` y logras que todas las columnas de la Base de Datos se ordenen sincronizadamente sin mezclarle los pesos al rico de turno.

---

## 5. El Bloque `matplotlib` y tus `utils` (tu propio `fs`)

No te agobies montando la gráfica. Todo lo que haces son **llamadas a métodos** de la clase Matplotlib "ejes" (ax):

```python
ax.loglog(...)     # Metodo del objeto ax: "Hey tú cuadrado, dibuja datos pero pinta tus bordes en escalas 10^X y 10^Y"
ax.set_xlabel(...) # Metodo para etiquetarlo con el string (cadena de texto) que quieres en la abscisa.
ax.grid(True)      # Metodo de booleano simple de dibujar rejilla o no dibujarla.
```

Por último, al final de nuestro script usamos `fs.save_figure(..., close=True)` en tu modulo nativo.
Ese `close=True` es la joya de la corona, le manda a la memoria caché de Matplotlib una instrucción oculta que **asesina todo lo que tenía renderizado en la RAM**. Literalmente, eso es lo que evita que salgan "ventanas emergentes fantasmas" y "figuras raras solapadas". Al haber destruido la variable antes de cerrarse, ya tienes todo inmaculado.

---

### En Resumen:
- **`pd.algo()`** usas herramienta de matriz Pandas.
- **`np.algo()`** usas herramienta matemáticas de Numpy N-dimension.
- **`.algo()` detrás de un objeto**, le estás pidiendo a ese Objeto en si que te transforme algo de él o acceda a alguna propiedad intrínseca a él.