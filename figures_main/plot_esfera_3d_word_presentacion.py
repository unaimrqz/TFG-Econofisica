"""
plot_esfera_3d_word_presentacion.py
Figura de la hiperesfera 3D (espacio de fases físico) con coordenadas generalizadas.
Estilo idéntico a plot_simplex_3d_word.py pero escalado un +20% para presentación.
"""

import numpy as np
import matplotlib.pyplot as plt
import os

# =============================================================================
# CONFIGURACIÓN DE ESTILO WORD - PRESENTACIÓN (+20%)
# =============================================================================
plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'Times'],
    'text.usetex': False,
    'mathtext.fontset': 'stix',
    'font.size': 24, # 25% más grande respecto a 19
    'axes.labelsize': 25,
    'legend.fontsize': 24,
    'xtick.labelsize': 24,
    'ytick.labelsize': 24,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'svg.fonttype': 'path',
    'axes.linewidth': 1.0,
    'axes.grid': True,
})

# =============================================================================
# PARÁMETROS
# =============================================================================
R = 100  # Radio (correspondiente a sqrt(2mE) en física)

# =============================================================================
# CREAR FIGURA
# =============================================================================
fig = plt.figure(figsize=(7.2, 6.0)) # 20% más grande que (6.0, 5.0)
ax = fig.add_subplot(111, projection='3d')

ax.set_facecolor('white')
fig.patch.set_facecolor('white')

# --- Superficie esférica (wireframe para mejor visualización de 3D) ---
u = np.linspace(0, 2 * np.pi, 40)
v = np.linspace(0, np.pi, 20)
x = R * np.outer(np.cos(u), np.sin(v))
y = R * np.outer(np.sin(u), np.sin(v))
z = R * np.outer(np.ones(np.size(u)), np.cos(v))

# Esfera original transparente con mallado para que parezca una 3D real
ax.plot_surface(x, y, z, color='#4682B4', alpha=0.15, 
                edgecolor='#1a4a6e', linewidth=0.3, zorder=10)

# --- Ejes coordenados principales (atraviesan el origen) ---
L = R * 1.3
ax.plot([-L, L], [0, 0], [0, 0], 'k-', linewidth=1.0, alpha=0.5)
ax.plot([0, 0], [-L, L], [0, 0], 'k-', linewidth=1.0, alpha=0.5)
ax.plot([0, 0], [0, 0], [-L, L], 'k-', linewidth=1.0, alpha=0.5)

# --- Planos centrales (Cuadrantes/Octantes) ---
xx, yy = np.meshgrid([-L, L], [-L, L])
zz_zero = np.zeros_like(xx)
# Plano XY (z=0)
ax.plot_surface(xx, yy, zz_zero, color='gray', alpha=0.1, edgecolor='none', zorder=1)
# Plano XZ (y=0)
ax.plot_surface(xx, zz_zero, yy, color='gray', alpha=0.1, edgecolor='none', zorder=1)
# Plano YZ (x=0)
ax.plot_surface(zz_zero, xx, yy, color='gray', alpha=0.1, edgecolor='none', zorder=1)

# =============================================================================
# EJES
# =============================================================================
ax.set_xlabel(r'$q_1$', labelpad=15)
ax.set_ylabel(r'$q_2$', labelpad=15)
ax.set_zlabel(r'$q_3$', labelpad=18)  # Elevado ligeramente para que se despegue bien

ax.set_xlim(-L, L)
ax.set_ylim(-L, L)
ax.set_zlim(-L, L)

# Forzamos proporción isométrica estricta (proj_type='ortho' hace que no haya distorsión de perspectiva)
ax.set_proj_type('ortho')
ax.view_init(elev=20, azim=45)
ax.set_box_aspect([1, 1, 1])

# Paneles transparentes y SIN cuadrícula delimitadora
ax.grid(False) # Desactivar por completo el grid exterior
ax.xaxis.pane.fill = False
ax.yaxis.pane.fill = False
ax.zaxis.pane.fill = False
# Quitar los bordes del "cubo raro"
ax.xaxis.pane.set_edgecolor('none')
ax.yaxis.pane.set_edgecolor('none')
ax.zaxis.pane.set_edgecolor('none')

# Opcional: configurar ticks para enfatizar valores negativos y positivos
ticks = [-R, 0, R]
ax.set_xticks(ticks)
ax.set_yticks(ticks)
ax.set_zticks(ticks)
ax.set_xticklabels([r'$-R$', '0', r'$R$'])
ax.set_yticklabels([r'$-R$', '0', r'$R$'])
ax.set_zticklabels([r'$-R$', '0', r'$R$'])

# =============================================================================
# GUARDAR
# =============================================================================
output_dir = os.path.dirname(os.path.abspath(__file__))
# Usamos pad_inches grande para asegurar que no se corte el q3 en absoluto
plt.savefig(os.path.join(output_dir, 'fig_esfera_3d_presentacion.png'), dpi=300, bbox_inches='tight', pad_inches=0.6)
plt.savefig(os.path.join(output_dir, 'fig_esfera_3d_presentacion.svg'), bbox_inches='tight', pad_inches=0.6)
print("Guardado: fig_esfera_3d_presentacion.png y .svg")
plt.close()
