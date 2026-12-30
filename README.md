# First-principles calculation of Hammett parameters: data and code

Alchemical substituent effects for mono- and disubstituted benzene derivatives, obtained by integrating over
nuclear charges between isoelectronic substituents: CH3 → NH2, OH, F and NO2 → CO2⁻, BF2, COF.

## Reproduce the results

```bash
pip install -r requirements.txt
python reproduce_tables.py                          # all tables, in seconds -> tables/
for f in plots/fig*.py plots/si_*.py; do python $f; done    # one file per panel -> figures/
python hip_fit_mono.py                              # HIP parameters only
python alchemical_hammett.py R1-1 NH2               # one alchemical calculation from the geometries (cluster node)
```

`plots/` draws the data panels only; the schemes and the final layout of the figures were made by hand.

## Contents

| File | Content |
|---|---|
| `alchemical_hammett.py` | the method: SCF with fractional nuclear charges (`add_hcore`), integration along the path |
| `hip.py`, `hip_fit_mono.py` | Hammett-Inspired Product (HIP) fit |
| `reproduce_tables.py` | tables of the paper and the SI from the CSV files below |
| `summary_mono.csv` | monosubstituted energies, one row per reaction and target |
| `summary_di_CH3CH3.csv`, `summary_di_NO2NO2.csv` | disubstituted energies (vertical), one row per reaction, position and pair |
| `data/reactions.csv` | reaction labels, molecules, charges |
| `data/dE_dlambda_*.csv` | electronic alchemical derivative along every path |
| `data/relaxed_endpoints_*.csv`, `data/relaxed_paths_*.csv` | relaxed targets; relaxed paths of R1-1 |
| `data/esp_mono.csv` | electrostatic potential at the reacting atom |
| `data/substituent_constants.csv` | tabulated σ, F, R (Hansch, Leo, Taft, Chem. Rev. 1991, 91, 165) |
| `xyz/` | all geometries (Å) |

## Conventions

- Energies are in Hartree, `ddV` in Hartree/e, tables in kcal/mol unless noted. Level of theory: M06-2X/def2-TZVPP.
- `reac`, `prod`: reactant and product; `ref`, `tar`: reference (CH3 or NO2) and target substituent.
- `Et`, `En`, `Ee`: total, nuclear repulsion and electronic energy.
- `dEt_alch_*_pred` = `dEe_alch_*_pred` + `dEn_*`: alchemical energy. `dEt_alch_*_true`: difference of two ordinary SCF
  calculations. `residual_*` = true − pred.
- `Position`: ring positions of the two substituents (`p3p4`, `p3p5`, `p4p5`). `Pair`: their targets in that order.
  Position 3 is *m*, 4 is *p*, 5 is *m′*.
- ΔΔEᵃ = (`dEt_alch_prod_pred` − `dEt_alch_reac_pred`); σᵃ is ΔΔEᵃ of R1-1.
- HIP and cHIP parameters are fitted to all 13 reactions and scaled such that ρ(R1-1) = 1, as for σᵃ.
- `summary_*` files are vertical: targets at the reference geometry.
- `Flags_*` in the relaxed endpoints mark targets that changed bonding or did not converge; `reproduce_tables.py` skips them.

**Residuals.** In the CH3 series the residuals are tens of kcal/mol per molecule. The basis functions of the removed
hydrogens stay in place along the path but are absent from the target calculation. Most of this cancels between reactant and
product, leaving 0.6 (mono) and 0.8 (disubstituted) kcal/mol on average and up to 2.6 and 3.5: see `tables/errors.csv`. The NO2 series removes no atom, and its residuals are below 1 kcal/mol.

**Path.** The disubstituted data, and `alchemical_hammett.py`, change all nuclear charges together (one straight path).
The monosubstituted data remove the hydrogens one after the other: one straight segment for NH2, two for OH, three for F.
Each segment is integrated with its own ΔV and the results are added. The derivative jumps between segments, so
`dE_dlambda_mono.csv` lists the boundary points twice (column `Segment`). The energy between the same end points does not
depend on the path, apart from the integration error.
