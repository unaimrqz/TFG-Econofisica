"""
plot_simplex_3d_word.py
Versión Word con estilo estándar
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import os

# =============================================================================
# CONFIGURACIÓN DE ESTILO WORD
# =============================================================================
plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'Times'],
    'text.usetex': False,
    'mathtext.fontset': 'stix',
    'font.size': 16,
    'axes.labelsize': 17,
    'legend.fontsize': 16,
    'xtick.labelsize': 16,
    'ytick.labelsize': 16,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'svg.fonttype': 'path',
    'axes.linewidth': 0.8,
    'axes.grid': True,
})

# =============================================================================
# PARÁMETROS
# =============================================================================
M = 100  # Dinero total (se indica en caption LaTeX)

vertices = np.array([
    [M, 0, 0],
    [0, M, 0],
    [0, 0, M]
])

# =============================================================================
# CREAR FIGURA
# =============================================================================
fig = plt.figure(figsize=(6.0, 5.0))
ax = fig.add_subplot(111, projection='3d')

ax.set_facecolor('white')
fig.patch.set_facecolor('white')

# --- Símplex (triángulo) ---
simplex = Poly3DCollection([vertices], alpha=0.25, facecolor='#4682B4', 
                            edgecolor='#1a4a6e', linewidth=2)
ax.add_collection3d(simplex)

# --- Bordes ---
for i in range(3):
    j = (i + 1) % 3
    ax.plot3D([vertices[i, 0], vertices[j, 0]],
              [vertices[i, 1], vertices[j, 1]],
              [vertices[i, 2], vertices[j, 2]],
              color='#1a4a6e', linewidth=2.5, zorder=5)

# --- Vértices ---
ax.scatter(*vertices.T, color='#1a4a6e', s=80, zorder=10, 
           edgecolor='white', linewidth=1.2)

# --- Etiquetas de vértices ---
ax.text(M + 10, -10, -8, r'$(M,0,0)$', fontsize=13, ha='left', va='top', 
        color='#1a4a6e')
ax.text(-8, M + 10, -8, r'$(0,M,0)$', fontsize=13, ha='right', va='top',
        color='#1a4a6e')
ax.text(-8, -8, M + 10, r'$(0,0,M)$', fontsize=13, ha='right', va='bottom',
        color='#1a4a6e')

# --- Punto interior (microestado) ---
m1, m2, m3 = 40, 35, 25
ax.scatter([m1], [m2], [m3], color='#c0392b', s=100, zorder=15, 
           edgecolor='white', linewidth=1.2)
ax.text(m1 + 5, m2 + 5, m3 + 5, r'$(m_1, m_2, m_3)$', fontsize=13, 
        color='#c0392b', ha='left', va='bottom')

# --- Proyecciones (sutiles) ---
ax.plot([m1, m1], [m2, m2], [0, m3], '--', color='#c0392b', alpha=0.3, linewidth=0.8)
ax.plot([m1, m1], [0, m2], [m3, m3], '--', color='#c0392b', alpha=0.3, linewidth=0.8)
ax.plot([0, m1], [m2, m2], [m3, m3], '--', color='#c0392b', alpha=0.3, linewidth=0.8)

# --- Ejes coordenados ---
ax.plot([0, M*1.1], [0, 0], [0, 0], 'k-', linewidth=0.8, alpha=0.5)
ax.plot([0, 0], [0, M*1.1], [0, 0], 'k-', linewidth=0.8, alpha=0.5)
ax.plot([0, 0], [0, 0], [0, M*1.1], 'k-', linewidth=0.8, alpha=0.5)

# =============================================================================
# EJES
# =============================================================================
ax.set_xlabel(r'$m_1$', labelpad=8)
ax.set_ylabel(r'$m_2$', labelpad=8)
ax.set_zlabel(r'$m_3$', labelpad=8)

ax.set_xlim(0, M*1.15)
ax.set_ylim(0, M*1.15)
ax.set_zlim(0, M*1.15)

ax.view_init(elev=20, azim=45)
ax.set_box_aspect([1, 1, 1])

# Paneles transparentes
ax.grid(True)
ax.xaxis.pane.fill = False
ax.yaxis.pane.fill = False
ax.zaxis.pane.fill = False
ax.xaxis.pane.set_edgecolor('gray')
ax.yaxis.pane.set_edgecolor('gray')
ax.zaxis.pane.set_edgecolor('gray')
ax.xaxis.pane.set_alpha(0.1)
ax.yaxis.pane.set_alpha(0.1)
ax.zaxis.pane.set_alpha(0.1)

# =============================================================================
# GUARDAR
# =============================================================================
output_dir = os.path.dirname(os.path.abspath(__file__))
plt.savefig(os.path.join(output_dir, 'fig_simplex_3d.png'), dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(output_dir, 'fig_simplex_3d.svg'), bbox_inches='tight')
print("Guardado: fig_simplex_3d.png y .svg")
plt.close()
