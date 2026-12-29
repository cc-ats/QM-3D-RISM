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

## Why E_pol and Δμ split differently (2026-12-22)

Tools: `esp_nearfield.py` (first-order Δμ change from point charges vs density), `coupling_test.py` (same fixed solvent,
ESP vs full one-electron coupling), `hybrid_scf.py` (self-consistent loop with full coupling), `qe_dipole.py` and
`qe_dipoles.sh` (QE dipoles from pp.x cubes). Water, aug-cc-pVQZ, 30 Å, PBE, KH.

| Water | Gas dipole (D) | Solvated dipole (D) | E_pol | Δμ(KH) | ΔG(KH) |
| --- | --- | --- | --- | --- | --- |
| QE | 1.820 | 2.398 | 1.88 | -3.25 | -1.37 |
| This code, ESP scheme | 1.794 | 2.637 | 3.40 | -4.76 | -1.36 |
| Hybrid: solvent sees ESP charges, electrons feel full V(r) | 1.794 | 2.473 | 2.43 | -3.61 | -1.18 |

- Gas-phase dipoles agree (1.5%); the ESP scheme over-polarizes (induced 0.84 D vs QE 0.58 D).
- Fixed solvent, coupling only: ESP derivative coupling 2.637 D / E_pol 3.40 vs full one-electron coupling 2.515 D / 2.75.
  Checks: the fixed-field ESP SCF reproduces the converged run exactly; FFT vs direct V at the nuclei differ by ≤0.04 kcal/mol/e.
- Self-consistent full coupling (hybrid) closes most of the gap: dipole 0.07 D from QE (was 0.24), E_pol 0.55 (was 1.52),
  Δμ 0.36 (was 1.51). ΔG moves 0.18 away from QE, so the earlier exact ΔG match was partly cancellation.
- Point charges vs full density on the solvent side (first order, fixed solvent): Δμ changes by -0.47 (water) and +0.68
  (acetic acid). This does not explain the water gap (wrong sign).
- QE `smear3d` only splits the potential into short/long range: smear3d 1.0 vs 2.0 bohr gives identical results (water, 20 Å).
- Methane: no polarization in either code; Δμ differs by 0.2 (LJ/cavity part).
- QE cannot run a frozen gas-density 3D-RISM without patching: `esol` is printed only after the SCF converges.
- Untested: what causes the remaining 0.36 Δμ gap and 0.07 D (pseudopotential vs all-electron, LJ cutoff 1 nm vs 5σ, grids).
- Near-field test on the hybrid (full back-coupling) state, aug-cc-pVQZ (`esp_nearfield.py --state full`; the density is
  rebuilt in the hybrid's final solvent field, dipole 2.4732 D = the loop's 2.4732 D): replacing the ESP charges by the full
  density on the solvent side changes Δμ by only -0.07 kcal/mol (converged for cutoffs 7-9 Å; it is -0.44 for the gas density).
  First-order prediction for a full scheme I: Δμ ≈ -3.68, ΔG ≈ -1.25 (QE -3.25, -1.37). So scheme I would add little
  beyond the back-coupling; the remaining ~0.4-0.5 kcal/mol in Δμ and E_pol comes from something else (untested).
- Acetic acid (aug-cc-pVTZ, ESP scheme; energy oscillates at 1.6e-5 Eh after 50 cycles, charges converged): gas dipole
  1.924 D vs QE 1.950; solvated 3.001 vs QE 2.696; induced 1.08 vs 0.75 D (44% more, as for water, 45%).

## Full back-coupling (branch `feat/full-backcoupling`, 2026-12-28)

`RISM_SCF(..., scheme='esp', backcoupling='full')` (CLI `--backcoupling full`): the solvent still sees ESP charges, but
its potential V(r) acts on the electrons as a one-electron operator on PySCF's DFT grid (level 4) and on the nuclei as
Σ Z_A V(R_A). Tests: `tests/test_backcoupling.py` (constant potential → -cS and zero energy shift; linear potential →
dipole integrals to 2.5e-9 Eh; real solvent: V at the nuclei matches the direct sum to 0.7 kJ/mol/e after the FFT offset).
Raw results: `benchmark/results/full_backcoupling/`. 30 Å, PBE, TIP3P, KH, DRISM, 298 K; kcal/mol.

| System | Code | Cycles | E_pol | Δμ(KH) | Δμ(GF) | ΔG(KH) | ΔG(GF) | Solvated dipole (D) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Water | QE | - | 1.88 | -3.25 | -5.27 | -1.37 | -3.39 | 2.398 |
| Water aug-cc-pVQZ | ESP back-coupling | 14 | 3.40 | -4.76 | -6.79 | -1.36 | -3.39 | 2.637 |
| Water aug-cc-pVQZ | full back-coupling | 9 | 2.43 | -3.61 | -5.62 | -1.18 | -3.18 | 2.473 |
| Acetic acid | QE | - | 2.12 | 2.41 | -2.43 | 4.53 | -0.31 | 2.696 |
| Acetic acid aug-cc-pVTZ | ESP back-coupling | 50 (not conv.) | 4.03 | -0.21 | -5.09 | 3.82 | -1.06 | 3.001 |
| Acetic acid aug-cc-pVTZ | full back-coupling | 10 | 3.01 | 1.10 | -3.75 | 4.11 | -0.74 | 2.888 |
| Methane | QE | - | 0.01 | 9.20 | 6.30 | 9.22 | 6.31 | 0 |
| Methane aug-cc-pVTZ | full back-coupling | 4 | 0.01 | 9.42 | 6.56 | 9.43 | 6.58 | 0 |

- The water aug-cc-pVQZ run reproduces `hybrid_scf.py` exactly (2.473 D, E_pol 2.43, Δμ -3.61).
- Full back-coupling moves E_pol and Δμ toward QE for both polar molecules (water E_pol gap 1.52 → 0.55, Δμ 1.51 → 0.36;
  acetic acid E_pol 1.91 → 0.89, Δμ 2.62 → 1.31) and converges acetic acid in 10 cycles instead of not converging in 50.
- ΔG(KH) vs QE: water +0.19 (was +0.01), acetic acid -0.42 (was -0.71), methane +0.21 (unchanged).
- Water with 6-311++G**: E_pol 2.12, Δμ -5.12, ΔG -3.01; its gas dipole is 2.12 D (vs 1.79 at aug-cc-pVQZ), so this basis is unsuitable.
- Remaining gaps (untested causes): methane's 0.2 kcal/mol in Δμ is a non-electrostatic baseline (LJ cutoff, grids,
  cavity); the polar molecules keep 0.5-0.9 too much E_pol and 0.4-1.3 too negative Δμ.
- The mixed scheme (ESP charges for the solvent, full V for the electrons) is not variational: ΔG = E_pol + Δμ is
  evaluated as before, but the SCF energy is not stationary with respect to this functional. Forces would need care.

## Follow-up tests (2026-12-28)

All on the full-back-coupling results above. Raw numbers in `benchmark/results/{ljcut,nearfield,amber_compare,pcm}/`.

**1. Acetic acid near-field at the full-coupling state** (`esp_nearfield.py ... --state full`; rebuilt dipole 2.8876 D
matches the run). Replacing the ESP charges by the full density on the solvent side changes Δμ by **+0.91** to first
order (+0.68 at the gas state), +0.64 of it from the 1.5-2.0 Å shell (the hydroxyl H, σ = 0.053 nm). For water at the
same state it is -0.07. So for acetic acid the ESP solvent side is a real part of the Δμ gap (QE 2.41 vs ours 1.10).

**2. LJ cutoff** (`ljcut_methane.sh`; EPISOL `-rlj`, Coulomb cutoff kept at 1 nm; methane, fixed final charges).

| EPISOL LJ cutoff | Box | Δμ(KH) | Δμ(GF) |
| --- | --- | --- | --- |
| 1.0 nm (default) | 30 Å | 9.419 | 6.563 |
| 1.0 nm | 50 Å | 9.419 | 6.563 |
| 1.45 nm (QE 5σ, H-O) | 50 Å | 9.308 | 6.453 |
| 1.64 nm (QE 5σ, C-O) | 50 Å | 9.291 | 6.436 |
| 2.0 nm | 50 Å | 9.275 | 6.419 |
| QE (`rmax_lj` = 5σ per pair) | 30 Å | 9.20 | 6.30 |

The cutoff explains about 0.13 of methane's 0.22 (KH) gap; about 0.08-0.12 remains (1D solvent, grids). At 1.41 nm the
cutoff lowers Δμ by 0.27 for acetic acid and by 0.06 for water (results/amber_compare).

**3. EPISOL vs AmberTools 24 `rism3d.snglpnt`** (`amber_compare.py`, `amber_compare.sh`; Swan jobs 19629233, 19629680).
Same fixed ESP charges (gas-phase and final solvated), same LJ, same TIP3P: Amber's `cTIP3P.mdl` has the same σ/ε as
EPISOL's file; Amber's xvv from its own `rism1d` DRISM-KH (298 K, ε 78.41, 55.50 M). Amber: non-periodic, 30 Å box,
0.25 Å grid, no tree approximations, tolerance 1e-8; it sets its LJ cutoff to 14.1 Å to fit the box (`--solvcut`
has no effect), so EPISOL was rerun with `-rlj 1.41`. Δμ in kcal/mol:

| Solute (charges) | EPISOL KH rlj 1.0 | EPISOL KH rlj 1.41 | Amber KH | EPISOL GF rlj 1.41 | Amber GF |
| --- | --- | --- | --- | --- | --- |
| water (gas) | 0.883 | 0.821 | 0.775 | -1.103 | -1.115 |
| water (solv) | -3.610 | -3.671 | -3.737 | -5.679 | -5.713 |
| methane (gas) | 9.434 | 9.328 | 9.284 | 6.472 | 6.486 |
| methane (solv) | 9.419 | 9.313 | 9.270 | 6.458 | 6.472 |
| acetic acid (gas) | 6.490 | 6.218 | 6.053 | 1.470 | 1.456 |
| acetic acid (solv) | 1.104 | 0.832 | 0.650 | -4.024 | -4.056 |

With the LJ cutoff matched the two solvers agree to ≤0.03 (GF) and 0.04-0.18 (KH). EPISOL's 3D solver is not the
source of the QE gap. The EPISOL rlj 1.0 column reproduces the SCF runs' stored values exactly.

**4. Continuum solvation and experiment.** Same geometry, PBE and basis; fixed geometry, ΔG = E_solv - E_gas.
ORCA 6.1 CPCM/SMD (Swan job 19629258, `orca_smd.py`, `orca_smd.sh`); PySCF IEF-PCM (`pcm_compare.py`; the pip PySCF
lacks SMD's CDS module). ΔG(PC+) = E_pol(full coupling) + Amber PC+ Δμ at the solvated charges (mixes codes; see 3).
Experiment: FreeSolv v0.52 (methane 2.00 ± 0.20, acetic acid -6.69 ± 0.60); water -6.3 (Ben-Naim & Marcus 1984, not re-checked).

| Method | Water | Methane | Acetic acid | MAE |
| --- | --- | --- | --- | --- |
| 3D-RISM-KH, ours (full coupling) | -1.18 | 9.43 | 4.11 | 7.8 |
| 3D-RISM-GF, ours | -3.18 | 6.58 | -0.74 | 4.5 |
| 3D-RISM-KH + PC+ (Amber Δμ) | -5.95 | 0.53 | -8.96 | 1.4 |
| PySCF IEF-PCM (electrostatics only) | -5.73 | -0.38 | -6.84 | - |
| ORCA CPCM (electrostatics only) | -5.76 | -0.39 | -6.86 | - |
| ORCA SMD | -6.77 | 2.11 | -6.00 | 0.4 |
| Experiment | -6.3 | 2.00 | -6.69 | |

Uncorrected 3D-RISM free energies are far worse than SMD here, mostly from the volume term (methane +7.4 off).
PC+ removes most of it but overshoots acetic acid. Caveats: three molecules; SMD was parametrised against
experimental hydration data that (to my knowledge, not checked) include these molecules; IEF-PCM/CPCM lack
non-electrostatic terms and are not full ΔG. A fair accuracy test needs a larger set (e.g. `SAMPL.csv`) with
corrected RISM free energies.
