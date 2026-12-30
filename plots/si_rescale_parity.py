"""SI: is each descriptor one substituent scale, rescaled per reaction? Alchemical and ESP descriptors."""
import numpy as np
import pandas as pd
from style import TEX, Line2D, plt, save

d = pd.read_csv('tables/rescale_parity.csv')
r2 = pd.read_csv('tables/rescale_test.csv').set_index('descriptor')
types = [f'R{i}' for i in range(1, 11)]
color = dict(zip(types, plt.get_cmap('tab10').colors))
shape = {'NH2': 'o', 'OH': 's', 'F': '^'}
for name, label in (('alch', r'$\Delta\Delta E^\mathrm{a}$ (kcal mol$^{-1}$)'), ('ESP', r'$\Delta\Delta$ESP (kcal mol$^{-1}$)')):
    g = d[d.descriptor == name]
    fig, ax = plt.subplots(figsize=(5, 4.5))
    for q in g.itertuples():
        ax.scatter(q.fit, q.value, color=color[q.Reaction.split('-')[0]], marker=shape[q.Sub], s=50, alpha=.9, zorder=3)
    lim = 1.1*np.abs(g[['fit', 'value']].values).max()
    ax.plot([-lim, lim], [-lim, lim], color='gray', lw=.8, ls='--', zorder=1)
    ax.set(xlim=(-lim, lim), ylim=(-lim, lim), aspect='equal')
    ax.set_xlabel(r'$c_k\sigma_X$ (fit)', fontsize=19)
    ax.set_ylabel(label, fontsize=19)
    ax.tick_params(labelsize=16)
    ax.text(.04, .96, f"$R^2$ = {r2.R2[name]:.2f}\nchance: {r2.R2_chance_median[name]:.2f}", transform=ax.transAxes, va='top', fontsize=14)
    h = [Line2D([], [], color=c, marker='o', lw=0, ms=6, label=t) for t, c in color.items()]
    h += [Line2D([], [], color='k', marker=m, lw=0, ms=6, label=TEX[s]) for s, m in shape.items()]
    ax.legend(handles=h, fontsize=12, ncol=1, frameon=False, loc='center left', bbox_to_anchor=(1.01, .5))
    save(fig, f'si_rescale_{name}')
