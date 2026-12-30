"""Fig. 3c: Delta Delta E^a of every reaction. Fig. 3d: Hammett plot of Delta Delta E against sigma^a."""
import numpy as np
import pandas as pd
from style import GROUPS, INK, MARKER, RED, TEAL, TEX, Line2D, axes, finish, reaction_handles, save

d = pd.read_csv('tables/ddE_mono.csv')
sigma = d[d.Reaction == 'R1-1'].set_index('Sub').ddE_alch
subs = [Line2D([], [], marker=m, color='gray', mec='white', mew=.5, ms=5.5, ls='', label=TEX[s]) for s, m in MARKER.items()]

# ---- c
fig, ax = axes(1.95, 1.64, left=.6)
ax.axvline(0, color='#bbbbbb', lw=.7, zorder=0)
y, ticks = 0., {}
for n, (_, col, rx) in enumerate(GROUPS):
    if n:
        ax.axhline(y - .5 - .175, color='#dddddd', lw=.5, zorder=0)
    for r, _ in rx:
        for a, s in d[d.Reaction == r][['ddE_alch', 'Sub']].values:
            ax.plot(a, y, MARKER[s], color=col, ms=5.5, mec='white', mew=.5, zorder=3)
        ticks[r] = y
        y += 1
    y += .35
ax.set(xlim=(-10.4, 8.2), ylim=(y - .35 - .25, -.75), xticks=[-8, -4, 0, 4, 8])
ax.set_yticks(list(ticks.values()), list(ticks))
finish(ax, 8.5, .8)
ax.tick_params(axis='y', labelsize=8)
ax.set_xlabel(r'$\Delta\Delta E^\mathrm{a}$ (kcal/mol)', size=10.5, labelpad=1, color=RED)
ax.legend(handles=subs, loc='upper right', fontsize=8.5, framealpha=1, edgecolor='none', handletextpad=.1, labelspacing=.25,
          borderaxespad=.15, borderpad=.2)
save(fig, 'fig3c_effect_per_reaction')

# ---- d
fig, ax = axes(2.99, 1.62)
ax.axhline(0, color='#cccccc', lw=.6, zorder=0)
ax.axvline(0, color='#cccccc', lw=.6, zorder=0)
for _, col, rx in GROUPS:
    for r, ls in rx:
        g = d[d.Reaction == r]
        x = g.Sub.map(sigma).values
        m, b = np.polyfit(x, g.ddE, 1)
        xx = np.array([x.min(), x.max()])
        ax.plot(xx, m*xx + b, color=col, ls=ls, lw=1.2, zorder=2)
        for xi, yi, s in zip(x, g.ddE, g.Sub):
            ax.plot(xi, yi, MARKER[s], color=col, ms=5.5, mec='white', mew=.5, zorder=3)
        print(f'{r:5s} rho = {m:6.2f}  intercept = {b:6.2f} kcal/mol')
ax.plot(0, 0, 'D', color='white', mec='k', mew=1.1, ms=5, zorder=5)
ax.text(0, 4.6, r'CH$_3$ (ref.)', size=8.5, ha='center', va='bottom', color=INK)
ax.set(xlim=(-7.1, 1.1), ylim=(-10.3, 8.8), xticks=[-6, -4, -2, 0], yticks=[-8, -4, 0, 4, 8])
finish(ax, 8.5, .8)
ax.set_xlabel(r'$\sigma^\mathrm{a}$ (kcal/mol)', size=10.5, labelpad=1, color=RED)
ax.set_ylabel(r'$\Delta\Delta E$ (kcal/mol)', size=10.5, labelpad=1, color=TEAL)
ax.legend(handles=reaction_handles() + subs, loc='center left', bbox_to_anchor=(1.01, .5), fontsize=8, frameon=False, ncol=2,
          labelspacing=.25, columnspacing=.8, handletextpad=.4)
save(fig, 'fig3d_hammett_plot')
