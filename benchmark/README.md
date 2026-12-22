# Benchmark against Quantum ESPRESSO 3D-RISM

Compares this RISM-SCF code (PySCF + EPISOL, ESP scheme) with QE 7.6's 3D-RISM-SCF
(Nishihara & Otani, PRB 96, 115429, 2017) under matched settings.

| File | Purpose |
| --- | --- |
| `make_qe_inputs.py OUTDIR` | Writes a TIP3P MOL file built from EPISOL's `tip3p-amber14.01A.gaff` and the QE inputs (matched set + paper calibration) |
| `run_qe_tasks.sh TASKFILE [CONC]` | Slurm script (Swan) that runs the `pw.x` inputs listed in a task file |
| `run_episol_side.py OUTDIR [--jobs N] [--only a,b]` | Runs the PySCF/EPISOL cases, one folder each, and writes `result.json` |
| `analyze.py QE_DIR EPISOL_DIR [OUT.json]` | Parses both sides and compares the bulk water g(r) |

## Matched settings
- Solvent: TIP3P from EPISOL's file in both codes (charges, LJ, geometry, 55.50 mol/L), DRISM with dielectric 78.41.
- KH closure, 298 K, PBE, no ion-dipole correction, the same solute geometry (from the .gro) and solute LJ (from the .top).
  Both codes mix LJ with Lorentz-Berthelot rules.
- Differences that remain: Gaussian basis + all-electron PySCF vs plane waves + ultrasoft pseudopotentials (30/240 Ry);
  ESP point charges vs the full continuous density in QE; LJ cutoff (EPISOL 1 nm, QE 5 sigma).
- QE energies: ΔG = A_solv - E_vac, Δμ = "solvation energy (RISM)", E_pol = ΔG - Δμ.

## Results (2026-12-21; QE Slurm job 19476030 on Swan, PySCF/EPISOL locally)

All values in kcal/mol. 30 Å box, PBE, TIP3P, KH, DRISM, 298 K. GF = Gaussian-fluctuation Δμ.

| System | Code | E_pol | Δμ(KH) | Δμ(GF) | ΔG(KH) | ΔG(GF) |
| --- | --- | --- | --- | --- | --- | --- |
| Water | QE | 1.88 | -3.25 | -5.27 | **-1.37** | -3.39 |
| Water | PySCF aug-cc-pVQZ | 3.40 | -4.76 | -6.79 | **-1.36** | -3.39 |
| Water | PySCF aug-cc-pVTZ | 3.31 | -4.64 | -6.67 | -1.33 | -3.36 |
| Water | PySCF 6-311++G** | 2.66 | -5.77 | -7.82 | -3.10 | -5.15 |
| Methane | QE | 0.01 | 9.20 | 6.30 | 9.22 | 6.31 |
| Methane | PySCF aug-cc-pVTZ | 0.01 | 9.42 | 6.57 | 9.43 | 6.57 |
| Acetic acid | QE | 2.12 | 2.41 | -2.43 | 4.53 | -0.31 |
| Acetic acid | PySCF aug-cc-pVTZ* | 4.03 | -0.21 | -5.09 | 3.82 | -1.06 |

\* Stopped at 50 cycles: charges converged (max|dq| 1e-5 e) but the energy oscillates by about 1.6e-5 Eh (0.01 kcal/mol).

Convergence checks (water, ΔG(KH)):
- QE: box 20/30/40 Å changes it by 0.02; ecutwfc 30→40 Ry by 0.01; ecutsolv 120→240 Ry by 0.03. XRISM instead of DRISM: -1.73 (0.36 lower).
- PySCF/EPISOL: box 20/30/40 Å by 0.03; grid 0.5/0.25/0.2 Å by 0.05; basis 6-311++G** → aug-cc-pVTZ by 1.8, aug-cc-pVTZ → aug-cc-pVQZ by 0.03.
- Bulk TIP3P g(r), QE 1D-DRISM vs EPISOL's table: first peaks O-O 2.97 Å/2.32 vs 2.97/2.31, O-H 1.84/1.12 vs 1.83/1.08, H-H 2.66/1.11 vs 2.66/1.12.

Calibration against the paper's Table I (BLYP, SPC, KH, 300 K, 20 Å, relaxed): QE gives Δμ(KH) = -4.20 (water) and +2.31 (HCHO),
matching the table's -4.2 and +2.3. The full ΔG = A_solv - E_vac is -1.93 and +4.36. So Table I appears to list Δμ alone
(inferred from the match; the paper does not say so). The water solute LJ used here (O 0.1554 kcal/mol / 3.166 Å, H 0.046 / 1.0 Å) is an assumption.

Reading of the results:
- With a converged basis, the total ΔG for water agrees to 0.01 kcal/mol, and for methane (no polarization) to 0.2.
- The split between E_pol and Δμ differs by about 1.5 kcal/mol for water and about 2 for acetic acid, where ΔG differs by 0.7.
  A likely cause is that the solvent sees ESP point charges here but the full continuous density in QE; this is untested.
- 6-311++G** is not converged for this purpose (1.8 kcal/mol off for water).
