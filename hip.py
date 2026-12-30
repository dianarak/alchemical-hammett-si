"""Hammett-Inspired Product (HIP) fit:  value(record, reaction) = rho(reaction) * sigma(record) + x0(reaction)

Reduced to the options used in this work, from the code published with
  Bragato, von Rudorff, von Lilienfeld, Chem. Sci. 2020, 11, 11859 (doi:10.1039/D0SC04235H)
  Rakotonirina, Bragato, Heinen, von Lilienfeld, Digital Discovery 2024, 3, 2487 (doi:10.1039/D4DD00228H),
  full code: https://github.com/dianarak/cHIP
"""
import numpy as np
import pandas as pd
from scipy import stats


def normalize(sigma, rho, x0):
    """Only the product rho*sigma is determined by the fit. The scale is fixed by rho = 1 for the first reaction (R1-1),
    the convention of the alchemical sigma. Without it, a reaction with rho close to 0 changes the scale of sigma."""
    k = rho.iloc[0]
    return sigma*k, rho/k, x0


def fit(table):
    """table: DataFrame, records (substituents) x reactions, no missing values.
    Returns (sigma, rho, x0) as pandas Series, scaled such that rho = 1 for the first reaction (see normalize)."""
    assert not table.isna().any().any()
    cols = list(table.columns)
    # initial rho: least squares over the Theil-Sen slopes of all reaction pairs, first reaction fixed at 1
    rows = []
    for i, a in enumerate(cols):
        for j, b in enumerate(cols):
            if i != j:
                line = np.zeros(len(cols))
                line[i], line[j] = -1., stats.mstats.theilslopes(table[a].values, table[b].values, alpha=.5)[0]
                rows.append(line)
    M = np.array(rows)
    rho = np.insert(np.linalg.lstsq(M[:, 1:], -M[:, 0], rcond=None)[0], 0, 1.)
    # sigma: mean over the reactions; then rho and x0 from the regression on sigma
    sigma = ((table - table.median(axis=0)) / rho).mean(axis=1)
    x = sigma.values
    rho = {c: stats.theilslopes(table[c].values, x)[0] for c in cols}
    x0 = {c: stats.linregress(x, table[c].values)[1] for c in cols}
    return normalize(sigma, pd.Series(rho), pd.Series(x0))
