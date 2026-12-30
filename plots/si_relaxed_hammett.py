"""SI: Hammett plots of the disubstituted CH3 series, from vertical (a) and relaxed (b) energies."""
import numpy as np
import pandas as pd
from scipy import stats
from style import GROUPS, MARKER, RED, TEAL, TEX, Line2D, axes, finish, reaction_handles, save

d = pd.read_csv('tables/hammett_sites_CH3CH3.csv')
RANGE = {'vertical': ((-6.2, .8), (-10.8, 9.8), [-6, -4, -2, 0], [-8, -4, 0, 4, 8]),
         'relaxed': ((-2.75, 4.1), (-5.6, 5.6), [-2, 0, 2, 4], [-4, -2, 0, 2, 4])}
for kind, (xl, yl, xt, yt) in RANGE.items():
    fig, ax = axes(2.19, 2.30)
    ax.axhline(0, color='#cccccc', lw=.6, zorder=0)
    ax.axvline(0, color='#cccccc', lw=.6, zorder=0)
    mad = {}
    for _, col, rx in GROUPS:
        for r, ls in rx:
            g = d[d.Reaction == r]
            x, y = g[f'sigma_{kind}'].values, g[f'ddE_{kind}'].values
            f = stats.linregress(x, y)
            mad[r] = np.abs(y - f.slope*x - f.intercept).mean()
            xx = np.array([x.min(), x.max()])
            ax.plot(xx, f.slope*xx + f.intercept, color=col, ls=ls, lw=1.2, zorder=2)
            for xi, yi, s, p in zip(x, y, g['sub'], g.omp):
                ax.plot(xi, yi, MARKER[s], color=col, ms=5.5, mec=col, mew=.7, zorder=3, mfc=col if p == 'm' else 'white')
    ax.plot(0, 0, 'D', color='white', mec='k', mew=1.1, ms=5, zorder=5)
    ax.set(xlim=xl, ylim=yl, xticks=xt, yticks=yt)
    finish(ax, 9.5, .9)
    m = np.mean([v for r, v in mad.items() if r not in ('R1-1', 'R6')])       # reference reaction; rho close to 0
    ax.text(.97, .04, f'MAD = {m:.2f} kcal/mol', transform=ax.transAxes, ha='right', size=9.5)
    ax.set_xlabel(fr'{kind} $\sigma^\mathrm{{a}}$ (kcal/mol)', size=11, labelpad=1, color=RED)
    ax.set_ylabel(r'$\Delta\Delta E$ (kcal/mol)', size=11, labelpad=1, color=TEAL)
    h = reaction_handles() + [Line2D([], [], marker=k, color='#555555', ls='', ms=5.5, label=TEX[s]) for s, k in MARKER.items()]
    h += [Line2D([], [], marker='o', color='#555555', mfc=c, ls='', ms=5.5, label=f'${p}$')
          for p, c in (('m', '#555555'), ('p', 'white'))]
    ax.legend(handles=h, loc='center left', bbox_to_anchor=(1.01, .5), fontsize=8.5, frameon=False, ncol=2, labelspacing=.3,
              columnspacing=.8, handletextpad=.4)
    save(fig, f'si_hammett_{kind}')
