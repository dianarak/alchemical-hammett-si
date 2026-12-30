"""
alchemical_hammett.py: alchemical substituent effects by integration over nuclear charges
=========================================================================================
The energy to transmute a reference substituent into a target substituent at fixed geometry is

    dE^a = dE_nn + int_0^1 dlambda int dr n(lambda, r) dV(r)

    dE_nn        nuclear repulsion of the target minus that of the reference
    n(lambda, r) density from a converged SCF with the fractional charges Z(lambda) = Z_ref + lambda dZ
    dV(r)        -sum_A dZ_A / |r - R_A|

All charges move together along a straight line, so dV is the same at every lambda. The substituent
effect on a reaction is

    ddE^a = dE^a(product) - dE^a(reactant),

and ddE^a of the reference reaction R1-1 (ionization of benzoic acid) is the parameter sigma^a.

Usage (from this folder; needs PySCF >= 2.0, and a cluster node for most molecules):

    python alchemical_hammett.py R1-1 NH2                       monosubstituted, CH3 -> NH2
    python alchemical_hammett.py R1-1 NH2_OH --position p3p4    disubstituted, (CH3, CH3) -> (NH2, OH)
    python alchemical_hammett.py R1-1 CO2-_BF2 --position p3p4  disubstituted, (NO2, NO2) -> (CO2-, BF2)

Reaction labels are those of data/reactions.csv, geometries are read from xyz/.
"""

import argparse
import os

import numpy as np
from pyscf import dft, gto

HERE = os.path.dirname(os.path.abspath(__file__))
HARTREE_TO_KCAL = 627.509
FUNCTIONAL = 'm06-2x'
Z_STEPSIZE = 0.1            # largest nuclear charge change per lambda step
GRID_LEVEL = 5

# ---------------------------------------------------------------------------
# Substituents: nuclear charges in the atom order of the xyz files. Missing atoms have Z = 0.
# ---------------------------------------------------------------------------

SUBSTITUENTS = {
    # CH3 series
    'CH3': [6, 1, 1, 1], 'NH2': [7, 1, 1, 0], 'OH': [8, 1, 0, 0], 'F': [9, 0, 0, 0],
    # NO2 series; CO2- carries one more negative charge at the same number of electrons
    'NO2': [7, 8, 8], 'CO2-': [6, 8, 8], 'BF2': [5, 9, 9], 'COF': [6, 8, 9],
}
REFERENCE = {**{s: 'CH3' for s in ('NH2', 'OH', 'F')}, **{s: 'NO2' for s in ('CO2-', 'BF2', 'COF')}}
ELEMENT = {1: 'H', 5: 'B', 6: 'C', 7: 'N', 8: 'O', 9: 'F', 16: 'S', 17: 'Cl'}


def basis_set(reference):
    """def2-TZVPP, with one common set of functions for all elements a transmuted atom passes through."""
    c, o = gto.basis.load('def2-tzvpp', 'C'), gto.basis.load('def2-tzvpp', 'O')
    basis = {'H': 'def2-tzvpp', 'C': c, 'S': 'def2-tzvpp', 'Cl': 'def2-tzvpp'}
    basis.update({'N': c, 'O': c, 'F': c} if reference == 'CH3' else {'B': c, 'N': c, 'O': o, 'F': o})
    return basis

# ---------------------------------------------------------------------------
# SCF with fractional nuclear charges
# ---------------------------------------------------------------------------


def add_hcore(mol, atoms, delta_z):
    """RKS object of `mol` with the nuclear charges of `atoms` (0-based) shifted by `delta_z`.

    The change in nuclear attraction is added to the core Hamiltonian, the change in nuclear repulsion to
    the energy returned by kernel(). The number of electrons does not change. Set .xc and .grids before use."""
    v = np.zeros((mol.nao_nr(), mol.nao_nr()))
    for a, dz in zip(atoms, delta_z):
        with mol.with_rinv_origin(mol.atom_coord(a)):
            v -= dz * mol.intor('int1e_rinv')
    e_nn = delta_nuclear_repulsion(mol, atoms, delta_z)

    mf = dft.RKS(mol)
    hcore, kernel = mf.get_hcore, mf.kernel
    mf.get_hcore = lambda mol=None: hcore(mol) + v
    mf.kernel = lambda *args, **kwargs: kernel(*args, **kwargs) + e_nn
    return mf


def delta_nuclear_repulsion(mol, atoms, delta_z):
    Z, R = mol.atom_charges().astype(float), mol.atom_coords()
    Z1 = Z.copy()
    Z1[np.asarray(atoms)] += delta_z
    i, j = np.triu_indices(mol.natm, 1)
    return float(np.sum((Z1[i]*Z1[j] - Z[i]*Z[j]) / np.linalg.norm(R[i] - R[j], axis=1)))


def run_scf(mf, grids=None, functional=FUNCTIONAL):
    """Returns total energy, density on the grid, grid."""
    mf.xc = functional
    if grids is None:
        mf.grids.level = GRID_LEVEL
        mf.grids.build()
    else:
        mf.grids = grids                                    # one grid for the whole path
    e = mf.kernel()
    if not mf.converged:
        raise RuntimeError('SCF not converged')
    return e, mf._numint.get_rho(mf.mol, mf.make_rdm1(), mf.grids), mf.grids


def target_molecule(mol, atoms, delta_z):
    """The real target molecule at the geometry of `mol`; atoms whose charge vanishes are removed."""
    Z = mol.atom_charges().astype(int)
    Z[np.asarray(atoms)] += np.rint(delta_z).astype(int)
    return gto.M(atom=[(ELEMENT[z], r) for z, r in zip(Z, mol.atom_coords()) if z > 0], unit='Bohr', basis=mol.basis,
                 charge=mol.charge + int(round(sum(delta_z))), spin=mol.spin, verbose=mol.verbose)

# ---------------------------------------------------------------------------
# Integration along the path
# ---------------------------------------------------------------------------


def make_delta_z(targets):
    """Charge changes of one or two substituents: 'NH2' or ['NH2', 'OH']."""
    targets = [targets] if isinstance(targets, str) else targets
    return np.concatenate([np.subtract(SUBSTITUENTS[t], SUBSTITUENTS[REFERENCE[t]]) for t in targets]).astype(float)


def alchemical_energy(mol, atoms, delta_z, z_stepsize=Z_STEPSIZE, functional=FUNCTIONAL):
    """Transmutation energy of one molecule (Hartree). Keys as in the summary_*.csv files:
      dEe_pred, dEn, dEt_pred   electronic, nuclear and total alchemical energy
      dEt_true                  E(target) - E(reference) from two ordinary SCF calculations
      residual                  dEt_true - dEt_pred. For the CH3 series it contains the energy of the basis functions
                                that the removed hydrogens leave behind along the path
      lambdas, integrand        the curve dE_e/dlambda"""
    atoms, delta_z = np.asarray(atoms), np.asarray(delta_z, dtype=float)
    n = max(1, round(np.abs(delta_z).max() / z_stepsize))
    lambdas = np.arange(n + 1) / n

    e_ref, rho, grids = run_scf(dft.RKS(mol), functional=functional)
    delta_v = -sum(dz / np.linalg.norm(grids.coords - mol.atom_coord(a), axis=1) for a, dz in zip(atoms, delta_z))
    integrand = [np.dot(grids.weights, rho*delta_v)]
    for lam in lambdas[1:]:
        _, rho, _ = run_scf(add_hcore(mol, atoms, lam*delta_z), grids, functional)
        integrand.append(np.dot(grids.weights, rho*delta_v))
    integrand = np.array(integrand)

    e_tar, _, _ = run_scf(dft.RKS(target_molecule(mol, atoms, delta_z)), grids, functional)
    dEe = float(np.sum((integrand[1:] + integrand[:-1])/2 * np.diff(lambdas)))          # trapezoidal rule
    dEn = delta_nuclear_repulsion(mol, atoms, delta_z)
    return dict(dEe_pred=dEe, dEn=dEn, dEt_pred=dEe + dEn, dEt_true=e_tar - e_ref, residual=e_tar - e_ref - dEe - dEn,
                lambdas=lambdas, integrand=integrand)

# ---------------------------------------------------------------------------
# Molecules of this work
# ---------------------------------------------------------------------------


def read_xyz(path):
    rows = [line.split() for line in open(path).read().splitlines()[2:] if line.strip()]
    return [r[0] for r in rows], np.array([r[1:4] for r in rows], dtype=float)


def mono_atoms(name):
    """C and the three H of the CH3 group in the order in which NH2, OH and F remove the hydrogens."""
    _, ref = read_xyz(f'{HERE}/xyz/mono/{name}.xyz')
    left = {s: {int(np.linalg.norm(ref - r, axis=1).argmin()) for r in read_xyz(f'{HERE}/xyz/mono/{name}_{s}.xyz')[1]}
            for s in ('NH2', 'OH', 'F')}
    everything = set(range(len(ref)))
    gone = [*(everything - left['NH2']), *(left['NH2'] - left['OH']), *(left['OH'] - left['F'])]
    sym, _ = read_xyz(f'{HERE}/xyz/mono/{name}.xyz')
    sym_f, xyz_f = read_xyz(f'{HERE}/xyz/mono/{name}_F.xyz')
    carbon = next(i for s, r in zip(sym_f, xyz_f) for i in [int(np.linalg.norm(ref - r, axis=1).argmin())] if s != sym[i])
    return [carbon] + gone[::-1]                            # SUBSTITUENTS lists the surviving hydrogens first


def load_molecule(name, charge, targets, position=None):
    """Returns the reference molecule and the indices of the atoms to transmute."""
    ref = REFERENCE[targets[0]]
    if position is None:
        path, atoms = f'{HERE}/xyz/mono/{name}.xyz', mono_atoms(name)
    else:
        path = f'{HERE}/xyz/di_{ref}{ref}/{name}_{position}.xyz'
        n = len(read_xyz(path)[0])
        atoms = list(range(n - 2*len(SUBSTITUENTS[ref]), n))          # the two substituents are the last atoms
    sym, xyz = read_xyz(path)
    return gto.M(atom=list(zip(sym, xyz)), basis=basis_set(ref), charge=charge, spin=0, verbose=0), atoms


def main():
    import pandas as pd
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('reaction')
    ap.add_argument('target', help='NH2, OH, F, or a pair such as NH2_OH or CO2-_BF2')
    ap.add_argument('--position', choices=['p3p4', 'p3p5', 'p4p5'], help='required for a pair')
    args = ap.parse_args()
    targets = args.target.split('_')
    if (len(targets) == 2) != (args.position is not None):
        ap.error('give --position with a pair of substituents, and only then')
    r = pd.read_csv(f'{HERE}/data/reactions.csv').set_index('Reaction').loc[args.reaction]
    res = {}
    for side in ('reactant', 'product'):
        name = r[side.capitalize()]
        mol, atoms = load_molecule(name, int(r[f'Charge_{side}']), targets, args.position)
        q = res[side] = alchemical_energy(mol, atoms, make_delta_z(targets))
        print(f"{side:8s} {name}: dE^a = {q['dEt_pred']:.6f}  direct = {q['dEt_true']:.6f}  "
              f"residual = {q['residual']:.6f} Hartree", flush=True)
    for key, text in (('dEt_pred', 'ddE^a'), ('dEt_true', 'ddE  ')):
        print(f"{text} = {(res['product'][key] - res['reactant'][key])*HARTREE_TO_KCAL:8.3f} kcal/mol")


if __name__ == '__main__':
    main()
