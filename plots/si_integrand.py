"""SI: electronic alchemical derivative along the path, benzoate CH3 -> NH2."""
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator
from style import plt, save

d = pd.read_csv('data/dE_dlambda_mono.csv').query('Reaction == "R1-1" and State == "product" and Sub == "NH2"')
x, y = d.Lambda.values, d.dEe_dlambda.values
fig, ax = plt.subplots(figsize=(6.5, 4.5))
ax.plot(x, y, color='#D55E00', lw=2.5, marker='o', ms=5, zorder=2, label=r'actual $dE/d\lambda$')
ax.plot(x[[0, -1]], y[[0, -1]], color='0.35', lw=1.5, ls='--', zorder=1, label='straight line: reference to target')
ax.set_xlabel(r'$\lambda$', fontsize=20)
ax.set_ylabel(r'$dE/d\lambda$ (Ha)', fontsize=20)
ax.xaxis.set_major_locator(MaxNLocator(5))
ax.yaxis.set_major_locator(MaxNLocator(4))
ax.tick_params(labelsize=15)
ax.legend(fontsize=12, frameon=False, loc='upper center', bbox_to_anchor=(.5, -.14), ncol=2)
ax.spines[['top', 'right']].set_visible(False)
area = np.sum((y[1:] + y[:-1])/2*np.diff(x))
ax.annotate(rf'$\Delta E_{{\mathrm{{elec}}}} = \int_0^1\; \frac{{dE}}{{d\lambda}}\,d\lambda$ = {area:,.1f} Ha', xy=(.04, .06),
            xycoords='axes fraction', fontsize=16)
save(fig, 'si_integrand_COO_NH2')
