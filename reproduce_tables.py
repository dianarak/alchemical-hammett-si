"""Tables of the paper and its SI from the energies in this repository: python reproduce_tables.py

Writes tables/*.csv (read by the plotting scripts). No quantum chemistry: runs in about a minute.
Notation: sigma^a = Delta Delta E^a of R1-1. Sites of the disubstituted rings: m = p3, p = p4, m' = p5."""
import os
import numpy as np
import pandas as pd
from scipy import stats
from hip import fit, normalize
from hip_fit_mono import hip_sigma, load_ddE

K = 627.509                                                 # kcal/mol per Hartree
HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
os.makedirs('tables', exist_ok=True)
CONST = pd.read_csv('data/substituent_constants.csv').set_index('Substituent')
HAMMETT_1937 = pd.Series({'CH3': -.170, 'NH2': -.660, 'OH': -.357, 'F': .062})
SERIES = {'CH3CH3': ('CH3', ['NH2', 'OH', 'F']), 'NO2NO2': ('NO2', ['CO2-', 'BF2', 'COF'])}
SITE = {'p3': 'm', 'p4': 'p', 'p5': "m'"}
SITES = ['m', "m'", 'p']
z = lambda x: (x - x.mean()) / x.std(ddof=1)
tau = lambda a, b: stats.kendalltau(np.round(a, 8), np.round(b, 8)).statistic      # rounding keeps exact ties tied


def write(df, name):
    df.to_csv(f'tables/{name}.csv', index=False)
    print(f'\n=== tables/{name}.csv\n{df.round(4).to_string(index=False)}' if len(df) < 40 else f'\n=== tables/{name}.csv ({len(df)} rows)')


def dd_alch(d):
    return (d.dEt_alch_prod_pred - d.dEt_alch_reac_pred) * K


def dd_direct(d):
    return ((d.Et_tar_prod - d.Et_tar_reac) - (d.Et_ref_prod - d.Et_ref_reac)) * K


def swain_lupton_weights(F, R, y):
    return np.linalg.lstsq(np.column_stack([F, R]), y, rcond=None)[0]


# ------------------------------------------------------------------ monosubstituted
mono = load_ddE()
mono['ddE_alch'] = dd_alch(mono)
write(mono[['Reaction', 'Sub', 'ddE_alch', 'ddE']], 'ddE_mono')

sig = mono[mono.Reaction == 'R1-1'].set_index('Sub')
subs = ['NH2', 'OH', 'F']
dF, dR = CONST.F[subs] - CONST.F['CH3'], CONST.R[subs] - CONST.R['CH3']
F_P, R_P = swain_lupton_weights(dF, dR, sig.ddE[subs])      # para weights: kcal/mol per unit F, R
_, (s_hip, _, _) = hip_sigma(mono)
t = pd.DataFrame({'Sub': ['CH3'] + subs})
t['sigma_a'] = t.Sub.map(sig.ddE_alch).fillna(0.)
t['sigma_HIP'] = t.Sub.map(s_hip)
t['sigma_SL'] = F_P*t.Sub.map(CONST.F) + R_P*t.Sub.map(CONST.R)
t['sigma_H'] = t.Sub.map(HAMMETT_1937)
for c in ('sigma_a', 'sigma_HIP', 'sigma_SL'):
    t[f'{c} (z)'] = z(t[c])
t['-sigma_H (z)'] = z(-t.sigma_H)
write(t, 'sigma_mono')

# spread of the substituent effect within and across the reaction groups (Hartree, as in the SI)
g = mono.assign(Group=mono.Reaction.str.split('-').str[0].replace({'R7': 'R7--R9', 'R8': 'R7--R9', 'R9': 'R7--R9'}))
g = g[g.Group.isin(['R1', 'R2', 'R3', 'R7--R9'])]
gs = g.groupby(['Group', 'Sub']).ddE_alch.agg(['mean', 'std']).div(K).reset_index()
write(gs, 'sigma_spread_group_sub')
write(gs.groupby('Group')['std'].mean().reset_index(), 'sigma_spread_group')
gs.loc[gs.Group == 'R7--R9', 'mean'] *= -1                  # opposite sign of rho
write(gs.groupby('Sub')['mean'].agg(['mean', 'std']).reset_index(), 'sigma_spread_sub')

# is each descriptor a rescaling c_k * sigma_X of one substituent scale? (leading SVD term, no intercept)
paper = pd.read_csv('data/reactions.csv').Reaction.tolist()
esp = pd.read_csv('data/esp_mono.csv').assign(ddV=lambda d: d.ddV*K)
r2 = lambda X: (lambda s: s[0]**2 / np.sum(s**2))(np.linalg.svd(X, compute_uv=False))
rng, rows, parity = np.random.default_rng(0), [], []
for name, d, c in (('alch', mono, 'ddE_alch'), ('ESP', esp, 'ddV'), ('ddE_direct', mono, 'ddE')):
    X = d.pivot(index='Reaction', columns='Sub', values=c).loc[paper, subs].values
    null = [r2(np.array([rng.permutation(r) for r in X])) for _ in range(10000)]
    rows.append(dict(descriptor=name, R2=r2(X), R2_chance_median=np.median(null)))
    v = np.linalg.svd(X)[2][0]
    fitted = np.outer(X @ v, v)
    parity += [dict(descriptor=name, Reaction=r, Sub=s, value=X[i, j], fit=fitted[i, j])
               for i, r in enumerate(paper) for j, s in enumerate(subs)]
write(pd.DataFrame(rows), 'rescale_test')
write(pd.DataFrame(parity), 'rescale_parity')


# ------------------------------------------------------------------ disubstituted
def sites(d):
    """Site labels (substituent, position) of the two substituents of every record."""
    a = d.Pair.str.split('_')
    return list(zip(a.str[0], d.Position.str[:2].map(SITE))), list(zip(a.str[1], d.Position.str[2:].map(SITE)))


def additive(d, y, merge=False, fixed=None):
    """Least squares y(ij) = v(i) + v(j); the substituent `fixed` is held at 0. Returns site values, prediction."""
    s1, s2 = sites(d)
    if merge:                                               # m' = m
        s1, s2 = ([(s, p[0]) for s, p in q] for q in (s1, s2))
    free = sorted({s for s in s1 + s2 if s[0] != fixed})
    A = np.zeros((len(d), len(free)))
    for i, pair in enumerate(zip(s1, s2)):
        for s in pair:
            if s in free:
                A[i, free.index(s)] += 1.
    v, _, rank, _ = np.linalg.lstsq(A, np.asarray(y), rcond=None)
    assert rank == len(free)
    return dict(zip(free, v)), A @ v


def with_reference(d, ref):
    """Append the reference records (Delta Delta E = 0) needed by HIP."""
    r = d[['Reaction', 'Position']].drop_duplicates().assign(Pair=f'{ref}_{ref}', ddE=0.)
    return pd.concat([d[['Reaction', 'Position', 'Pair', 'ddE']], r], ignore_index=True)


def chip(d, ref):
    """HIP with one record per (pair, position), then the combining rule on the record parameters."""
    h = with_reference(d, ref)
    h['Record'] = h.Pair + '|' + h.Position
    t = h.pivot(index='Record', columns='Reaction', values='ddE')
    # records lacking some reactions (filtered relaxed data) are handled by the general code
    s, rho, x0 = fit(t) if not t.isna().any().any() else fit_missing(t)
    rec = h.drop_duplicates('Record')[['Record', 'Pair', 'Position']].reset_index(drop=True)
    v, _ = additive(rec, rec.Record.map(s))
    return v, h.assign(sigma=h.Record.map(s), rho=h.Reaction.map(rho), x0=h.Reaction.map(x0))


def fit_missing(t):
    """hip.fit for a table with missing entries (every regression over the common records)."""
    cols, rows = list(t.columns), []
    for i, a in enumerate(cols):
        for j, b in enumerate(cols):
            q = t[[a, b]].dropna()
            if i != j and len(q) > 1:
                line = np.zeros(len(cols))
                line[i], line[j] = -1., stats.mstats.theilslopes(q[a].values, q[b].values, alpha=.5)[0]
                rows.append(line)
    M = np.array(rows)
    M = M[~np.isnan(M[:, 1:]).any(axis=1)]
    rho = np.insert(np.linalg.lstsq(M[:, 1:], -M[:, 0], rcond=None)[0], 0, 1.)
    s = ((t - t.median(axis=0)) / rho).mean(axis=1)
    ok = {c: t[c].notna() for c in cols}
    return normalize(s, pd.Series({c: stats.theilslopes(t[c][ok[c]].values, s[ok[c]].values)[0] for c in cols}),
            pd.Series({c: stats.linregress(s[ok[c]].values, t[c][ok[c]].values)[1] for c in cols}))


def load(series):
    """Vertical and relaxed records with ddE and, for R1-1, ddE_alch (kcal/mol)."""
    v = pd.read_csv(f'summary_di_{series}.csv')
    v['ddE'], v['ddE_alch'] = dd_direct(v), dd_alch(v)
    r = pd.read_csv(f'data/relaxed_endpoints_{series}.csv', keep_default_na=False)
    r['ddE'] = dd_direct(r)
    p = pd.read_csv(f'data/relaxed_paths_{series}.csv').set_index(['Position', 'Pair'])
    side = lambda s, full: p[f'dEe_alch_{s}_pred'] + p[f'dEn_{s}'] + full*(p[f'dE_offset_{s}'] + p[f'path_closure_{s}'])
    r1 = r.Reaction == 'R1-1'
    key = pd.MultiIndex.from_frame(r[['Position', 'Pair']])
    # CH3 series: the lambda = 1 end of the relaxed path keeps ghost functions; offset and path_closure complete it
    full = 1. if series == 'CH3CH3' else 0.
    r['ddE_alch'] = np.where(r1, ((side('prod', full) - side('reac', full))*K).reindex(key), np.nan)
    r['ddE_alch_full'] = np.where(r1, ((side('prod', 1.) - side('reac', 1.))*K).reindex(key), np.nan)
    # relaxed targets that changed bonding are not the intended molecule
    bad = (r.Flags_reac + ';' + r.Flags_prod).str.contains('unconverged|proton_transfer|B_O_dative')
    return v, r[~bad].reset_index(drop=True)


def sl_weights(e, para=None, tol=.10, min_records=6):
    """Swain-Lupton weights of R1-1 at the meta and para sites, fitted to the Delta Delta E of the additive
    records: the least additive record is removed until the rms of the combining rule is below tol (kcal/mol)."""
    e = e.reset_index(drop=True)
    while True:
        _, pred = additive(e, e.ddE, merge=True, fixed='CH3')
        res = e.ddE - pred
        if np.sqrt(np.mean(res**2)) < tol or len(e) == min_records:
            break
        e = e.drop(res.abs().idxmax()).reset_index(drop=True)
    X = np.zeros((len(e), 4))                               # sum of dF_m, dR_m, dF_p, dR_p over the two sites
    for i, pair in enumerate(zip(*sites(e))):
        for s, p in pair:
            j = 2*(p == 'p')
            X[i, j:j+2] += CONST.F[s] - CONST.F['CH3'], CONST.R[s] - CONST.R['CH3']
    if para is None:
        return np.linalg.lstsq(X, e.ddE, rcond=None)[0], len(e)
    return np.r_[np.linalg.lstsq(X[:, :2], e.ddE - X[:, 2:] @ para, rcond=None)[0], para], len(e)


data = {s: load(s) for s in SERIES}
r11 = lambda d: d[d.Reaction == 'R1-1']
W, rows = {}, []
for kind, d, para in (('vertical', data['CH3CH3'][0], np.round([F_P, R_P], 3)), ('relaxed', data['CH3CH3'][1], None)):
    e = r11(d)
    W[kind], n = sl_weights(e, para)
    rows.append(dict(geometry=kind, f_m=W[kind][0], r_m=W[kind][1], f_p=W[kind][2], r_p=W[kind][3], records=n))
write(pd.DataFrame(rows), 'swain_lupton_weights')

add_rows, agree = [], []
for series, (ref, tar) in SERIES.items():
    for kind, d in zip(('vertical', 'relaxed'), data[series]):
        e = r11(d)
        alch, pred = additive(e, e.ddE_alch, fixed=ref)
        s_chip, h = chip(d, ref)
        t = pd.DataFrame([(s, p) for s in [ref] + tar for p in SITES], columns=['sub', 'omp'])
        key = list(zip(t['sub'], t.omp))
        w = W[kind]
        t['sigma_a'] = [0. if s == ref else alch[(s, p)] for s, p in key]
        t['sigma_cHIP'] = [s_chip[k] for k in key]
        t['sigma_SL'] = [CONST.F[s]*w[2*(p == 'p')] + CONST.R[s]*w[2*(p == 'p')+1] for s, p in key]
        t['sigma_H'] = [CONST.loc[s, 'sigma_p' if p == 'p' else 'sigma_m'] for s, p in key]
        for c in ('sigma_a', 'sigma_cHIP', 'sigma_SL'):
            t[f'{c} (z)'] = z(t[c])
        t['-sigma_H (z)'] = z(-t.sigma_H)
        write(t, f'sigma_{kind}_{series}')
        agree += [dict(series=series, geometry=kind, scale=c, kendall_tau=tau(t['sigma_a (z)'], t[c]),
                       SD_ratio=t.sigma_a.std()/t[c.replace(' (z)', '').lstrip('-')].std())
                  for c in ('sigma_cHIP (z)', 'sigma_SL (z)', '-sigma_H (z)')]
        if kind == 'vertical':
            q = h[h.Pair != f'{ref}_{ref}']
            s1, s2 = sites(q)
            both = np.array([s_chip[a] + s_chip[b] for a, b in zip(s1, s2)])
            hip = np.abs(q.ddE - q.rho*q.sigma - q.x0).mean()
            chp = np.abs(q.ddE - q.rho*both - q.x0).mean()
            add_rows.append(dict(series=series, sigma_a_additivity=np.abs(e.ddE_alch - pred).mean(), sigma_a_range=np.ptp(e.ddE_alch),
                                 HIP=hip, cHIP=chp, change=chp-hip, n_pairs=len(e), n_ddE=len(q)))
write(pd.DataFrame(agree), 'agreement')
write(pd.DataFrame(add_rows), 'additivity_mae')

# single-site values of every reaction (m' merged with m) for the vertical / relaxed Hammett plots, CH3 series
rows = []
v, r = data['CH3CH3']
sig = {k: additive(r11(d), r11(d).ddE_alch, merge=True, fixed='CH3')[0] for k, d in (('vertical', v), ('relaxed', r))}
for rxn in paper:
    a, b = (additive(d[d.Reaction == rxn], d[d.Reaction == rxn].ddE, merge=True, fixed='CH3')[0] for d in (v, r))
    rows += [dict(Reaction=rxn, sub=s, omp=p, sigma_vertical=sig['vertical'][(s, p)], ddE_vertical=a[(s, p)],
                  sigma_relaxed=sig['relaxed'][(s, p)], ddE_relaxed=b[(s, p)]) for s, p in a]
write(pd.DataFrame(rows), 'hammett_sites_CH3CH3')

# ------------------------------------------------------------------ closure of the thermodynamic cycles
rows = []
for name, d in (('mono', mono), ('di_CH3CH3', v), ('di_NO2NO2', data['NO2NO2'][0])):
    res = pd.concat([d.residual_reac, d.residual_prod])*K
    c = ((d.residual_prod - d.residual_reac)*K).abs()
    rows.append(dict(data=name, residual_mean_abs=res.abs().mean(), residual_std_abs=res.abs().std(), closure_mean=c.mean(),
                     closure_std=c.std(), closure_max=c.max()))
write(pd.DataFrame(rows), 'errors')
