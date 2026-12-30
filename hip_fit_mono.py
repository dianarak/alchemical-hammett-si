"""HIP parameters of the monosubstituted data set: python hip_fit_mono.py

Value(substituent, reaction) = rho(reaction) * sigma(substituent) + x0(reaction), fitted to the directly computed
Delta Delta E in summary_mono.csv. No alchemical quantity enters."""
import pandas as pd
from hip import fit

HARTREE_TO_KCAL = 627.509
# Electron donors accelerate these reactions, the opposite response to an ionization: the sign of Delta Delta E is
# flipped so that one sigma scale applies. R5 is left out: its substituent effects do
# not follow the common trend (fitted rho close to 0), and including it would change the overall scale of sigma.
FLIP_SIGN = ['R6', 'R7', 'R8', 'R9', 'R10']
DROP = ['R5']


def load_ddE(path='summary_mono.csv'):
    d = pd.read_csv(path)
    d['ddE'] = ((d.Et_tar_prod - d.Et_tar_reac) - (d.Et_ref_prod - d.Et_ref_reac)) * HARTREE_TO_KCAL
    return d


def hip_sigma(d):
    d = d[~d.Reaction.isin(DROP)].copy()
    d.loc[d.Reaction.isin(FLIP_SIGN), 'ddE'] *= -1
    t = d.pivot(index='Sub', columns='Reaction', values='ddE')
    t.loc['CH3'] = 0.                                       # reference substituent
    return t, fit(t)


if __name__ == '__main__':
    t, (sigma, rho, x0) = hip_sigma(load_ddE())
    pred = pd.DataFrame({r: rho[r]*sigma + x0[r] for r in t.columns})
    print(f'MAE of the fit: {(pred - t).abs().values.mean():.3f} kcal/mol\n\nsigma_HIP (kcal/mol)')
    print(sigma.round(3).to_string(), '\n\nrho')
    print(rho.round(3).to_string())
