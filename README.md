# TFG: Modelización Econofísica de Distribuciones de Riqueza

Repositorio con las simulaciones numéricas, scripts de visualización y entregables del Trabajo de Fin de Grado (TFG) en Física sobre Econofísica. El proyecto abarca modelos cinéticos de intercambio monetario (aditivos y multiplicativos) y su validación empírica con datos de la Encuesta Financiera de las Familias (EFF) del Banco de España (2022).

---

## 📂 Estructura del Repositorio

* **`docs/`**: Contiene la memoria definitiva en PDF y las diapositivas de la presentación de la defensa (PPTX/PDF).
* **`simulations/`**: Código de simulación de modelos de intercambio clásico (ahorro homogéneo y heterogéneo).
* **`figures/`**: Scripts de Python para regenerar las figuras de la memoria y la presentación.
* **`utils/`**: Utilidades compartidas (estilos de graficado de Matplotlib).
* **`legacy/`**: Modelos bancarios y de deuda exploratorios que no forman parte del cuerpo principal de la memoria.

---

## 🛠️ Instalación y Requisitos

Las dependencias principales son: `numpy`, `scipy`, `matplotlib`, `pandas` y `numba`.

### Con Conda:
```bash
# Crear y activar el entorno
conda env create -f environment.yml
conda activate econophysics-tfg
```

### Con pip:
```bash
pip install numpy scipy matplotlib pandas numba ipykernel
```

---

## 🚀 Ejecución

Los scripts se ejecutan desde la raíz del repositorio. Por ejemplo:

```bash
# Generar curvas de ahorro homogéneo (Chakraborti):
python figures/chakraborti_homogeneo_word.py

# Analizar los datos del Banco de España (Riqueza EFF 2022):
python figures/bde_riqueza_ccdf_paper.py
```

---

## 📄 Licencia

Este proyecto está bajo la Licencia MIT.