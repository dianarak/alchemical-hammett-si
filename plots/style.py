"""Style shared by the panels: fonts, colours, line styles, markers of the paper."""
import os
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
os.makedirs('figures', exist_ok=True)
mpl.rcParams.update({'svg.fonttype': 'none', 'pdf.fonttype': 42, 'font.size': 8.5, 'font.family': 'sans-serif',
                     'font.sans-serif': ['Liberation Sans', 'Arial', 'DejaVu Sans'], 'mathtext.fontset': 'custom',
                     'mathtext.rm': 'sans', 'mathtext.it': 'sans:italic', 'mathtext.bf': 'sans:bold', 'mathtext.cal': 'sans'})
RED, TEAL, INK = '#b22222', '#008080', '#1a1a1a'            # alchemical, chemical, text

# reactions: colour = type, line style = reaction within the type
GROUPS = [('O–H ionization', '#000000', [('R4', ':'), ('R1-2', '--'), ('R1-1', '-')]),
          ('Ester hydrolysis', '#0072b2', [('R2-1', '-'), ('R2-2', '--')]),
          ('N–H ionization', '#8c4a1f', [('R3-1', '-'), ('R3-2', '--')]),
          ('Amide formation', '#cc79a7', [('R5', '-'), ('R6', '--')]),
          ('Phenolate alkylation', '#e69f00', [('R7', '-'), ('R8', '--'), ('R9', ':')]),
          ('Nitration', '#6e6e6e', [('R10', '-')])]
MARKER = {'NH2': 's', 'OH': 'o', 'F': '^'}
TEX = {'CH3': r'CH$_3$', 'NH2': r'NH$_2$', 'OH': 'OH', 'F': 'F', 'NO2': r'NO$_2$', 'CO2-': r'CO$_2^-$', 'BF2': r'BF$_2$', 'COF': 'COF'}


def axes(w, h, left=.6, right=.1, bottom=.45, top=.1):
    """Figure with one axes of w x h inches."""
    W, H = w + left + right, h + bottom + top
    fig = plt.figure(figsize=(W, H))
    return fig, fig.add_axes([left/W, bottom/H, w/W, h/H])


def finish(ax, size, lw):
    ax.tick_params(labelsize=size, length=2.5, pad=2)
    for s in ax.spines.values():
        s.set_linewidth(lw)


def reaction_handles():
    return [Line2D([], [], color=c, ls=ls, lw=1.2, label=r) for _, c, rx in GROUPS for r, ls in rx]


def save(fig, name):
    for ext in ('pdf', 'svg'):
        fig.savefig(f'figures/{name}.{ext}', bbox_inches='tight', pad_inches=.03)
    plt.close(fig)
    print(f'figures/{name}.pdf')
