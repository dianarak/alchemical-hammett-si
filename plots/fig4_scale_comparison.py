"""Fig. 4d (vertical) and the SI parity plots (relaxed): sigma^a against the Hammett, Swain-Lupton and cHIP scales."""
import pandas as pd
from style import RED, TEX, Line2D, axes, finish, save

COLOR = ['gray', '#2ca02c', '#1f77b4', '#ff9d00']
SHAPE = ['D', 's', 'o', '^']
FILL = {'m': 'full', "m'": 'top', 'p': 'bottom'}
SCALES = {'hammett': ('-sigma_H (z)', r'$-\sigma^\mathrm{H}$'), 'swain_lupton': ('sigma_SL (z)', r'$\sigma^\mathrm{SL}$'),
          'chip': ('sigma_cHIP (z)', r'$\sigma^\mathrm{cHIP}$')}
agree = pd.read_csv('tables/agreement.csv').set_index(['series', 'geometry', 'scale'])


def draw(ax, d, col, order, ms):
    for _, q in d.iterrows():
        k = order.index(q['sub'])
        ax.plot(q[col], q['sigma_a (z)'], marker=SHAPE[k], color=COLOR[k], fillstyle=FILL[q.omp], markerfacecoloralt='white',
                ms=ms, mec='k', mew=.7, ls='', zorder=3)
    finish(ax, 9.5, .9)


for kind, prefix, lim in (('vertical', 'fig4d', (-2.1, 2.5)), ('relaxed', 'si_relaxed', (-2.1, 2.8))):
    for series in ('CH3CH3', 'NO2NO2'):
        d = pd.read_csv(f'tables/sigma_{kind}_{series}.csv')
        order = list(d['sub'].unique())
        for name, (col, label) in SCALES.items():
            fig, ax = axes(1.56, 1.56)
            ax.plot([-9, 9], [-9, 9], '--', color='#444444', lw=1, zorder=1)
            draw(ax, d, col, order, 6.5)
            ax.set(xlim=lim, ylim=lim, xticks=[-2, -1, 0, 1, 2], yticks=[-2, -1, 0, 1, 2])
            a = agree.loc[(series, kind, col)]
            sd = 'N/A' if name == 'hammett' else f'= {a.SD_ratio:.2f}'        # sigma_H has no unit
            ax.text(.05, .95, fr'$\tau$ = {a.kendall_tau:.2f}' + f'\nSD ratio {sd}', transform=ax.transAxes, va='top',
                    size=9.5, linespacing=1.35, zorder=5)
            ax.set_xlabel(f'{label} ($z$)', size=11, labelpad=1)
            ax.set_ylabel(('relaxed ' if kind == 'relaxed' else '') + r'$\sigma^\mathrm{a}$ ($z$)', size=11, labelpad=1, color=RED)
            if series == 'NO2NO2':                          # zoom on the three neutral groups
                c = d[d['sub'] != 'CO2-']
                ins = ax.inset_axes([.60, .10, .37, .37])
                draw(ins, c, col, order, 4.5)
                pad = .14*(c[col].max() - c[col].min())
                ins.set(xlim=(c[col].min() - pad, c[col].max() + pad), ylim=(-.69, -.39), xticks=[], yticks=[])
            h = [Line2D([], [], marker=m, color=k, mec='k', mew=.7, ms=6.5, ls='', label=TEX[s])
                 for s, m, k in zip(order, SHAPE, COLOR)]
            h += [Line2D([], [], marker='o', color='gray', fillstyle=f, markerfacecoloralt='white', mec='k', mew=.7, ms=6.5,
                         ls='', label=f'${p}$') for p, f in FILL.items()]
            ax.legend(handles=h, loc='center left', bbox_to_anchor=(1.01, .5), fontsize=10, frameon=False, handletextpad=.3,
                      labelspacing=.3)
            save(fig, f'{prefix}_{series}_{name}')
