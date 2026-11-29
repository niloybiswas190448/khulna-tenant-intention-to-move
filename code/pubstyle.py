"""Shared publication style: Cambria font, Nature-style thin lines, colour-blind-safe block palette."""
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
_here = os.path.dirname(os.path.abspath(__file__))
for f in [os.path.join(_here, '..', 'fonts', 'cambria_regular.ttf'), r'C:\Windows\Fonts\cambriab.ttf',
          r'C:\Windows\Fonts\cambriai.ttf', r'C:\Windows\Fonts\cambriaz.ttf']:
    if os.path.exists(f): fm.fontManager.addfont(f)
FONT = 'Cambria'
INK, MUTED, GRID = '#222222', '#8c8c8c', '#e9e9e9'
# Okabe–Ito hues (colour-blind safe) used for block identity everywhere
BLK = {'household': '#0072B2', 'dwelling': '#E69F00', 'rental': '#009E73', 'neigh': '#CC79A7'}
TINT = {'household': '#E5F1F8', 'dwelling': '#FCF1DC', 'rental': '#E0F3EE', 'neigh': '#F7EAF2'}
AGREE, AGREE_TINT = '#D55E00', '#FBEBE1'
def apply():
    plt.rcParams.update({
        'font.family': FONT, 'font.size': 9, 'axes.titlesize': 9.5, 'axes.labelsize': 9, 'xtick.labelsize': 8.5, 'ytick.labelsize': 8.5,
        'legend.fontsize': 8, 'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'xtick.major.size': 3,
        'ytick.major.size': 3, 'xtick.direction': 'out', 'ytick.direction': 'out', 'axes.spines.top': False, 'axes.spines.right': False,
        'axes.edgecolor': '#555555', 'xtick.color': '#333333', 'ytick.color': '#333333', 'axes.labelcolor': INK, 'text.color': INK,
        'savefig.dpi': 600, 'figure.dpi': 100, 'pdf.fonttype': 42, 'ps.fonttype': 42, 'axes.titleweight': 'bold'})
apply()
