"""
Checks for the step-0 fixes (run from the repository root):
    python tests/test_step0.py
Tests marked [data] need huv_water.txt from a previous water run in the repository root.
"""
import os, sys, types
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import rism_scf as R
from episol import epipy
from pyscf import gto

HUV = os.path.join(ROOT, "huv_water.txt")
RES = 0.25


def tip3p_file():
    """EPISOL TIP3P solvent file bundled with epipy (the one RISM_SCF uses)."""
    return os.path.join(os.path.dirname(sys.modules['episol'].__file__), 'solvents', R.SUPPORTED_SOLVENTS['tip3p'])


def fake_sol():
    """Stand-in for an epipy object that serves grids from huv_water.txt through epipy's own reader."""
    cache = {}
    def select_grid(query):
        col = int(query.split()[-1])
        if col not in cache:
            cache[col] = epipy.reader(types.SimpleNamespace(resolution=RES), file_in=HUV, atom_to_select=col)
        return cache[col]
    return types.SimpleNamespace(select_grid=select_grid, resolution=RES,
                                 solvent_path=os.path.dirname(tip3p_file()) + '/', solvent_top=R.SUPPORTED_SOLVENTS['tip3p'])


def water_mol():
    return gto.M(atom=R.parse_gro_to_pyscf_atoms(os.path.join(ROOT, "water.gro")), basis='sto-3g')


def test_tip3p_parameters():
    s = R.read_episol_solvent(tip3p_file())
    assert abs(s['density'] - 0.03342288177) < 1e-12, s['density']
    (o, h) = s['sites']
    assert (o['name'], o['charge'], o['multiplicity'], o['column']) == ('OW', -0.834, 1, 3), o
    assert (h['name'], h['charge'], h['multiplicity'], h['column']) == ('HW', 0.417, 2, 4), h
    print("ok  TIP3P parameters read from", s['file'])


def test_charge_density_matches_old_formula(sol):
    new = R.solvent_charge_density(sol)
    old = -0.834 * 0.03342288177 * sol.select_grid('huv atom 3') + 0.417 * 2 * 0.03342288177 * sol.select_grid('huv atom 4')
    assert np.allclose(new, old, rtol=0, atol=1e-14), np.max(np.abs(new - old))  # same up to rounding (multiplication order)
    print("ok  solvent charge density matches the old hard-coded TIP3P formula (to 1e-14)")


def test_potential_at_nuclei_unchanged(sol, mol):
    pot = R.compute_solvent_potential_at_nuclei(sol, mol, np.zeros(3))
    ref = np.array([-111.99, 237.48, 237.99])   # values the previous code produced (axes were already right here)
    assert np.allclose(pot, ref, atol=0.01), pot
    print("ok  potential at nuclei unchanged:", pot.round(2), "kJ/mol/e")


def test_fft_orientation(sol, mol):
    """The FFT potential must match a direct Coulomb sum up to a constant (periodic FFT drops k=0)."""
    from scipy.interpolate import RegularGridInterpolator
    grid = R.compute_solvent_potential_grid_fft(sol)          # [x, y, z]
    n = grid.shape[0]; ax = np.arange(n) * RES
    center = mol.atom_coords()[0] * R.lib.param.BOHR
    rng = np.random.default_rng(0)
    dirs = rng.normal(size=(30, 3)); dirs /= np.linalg.norm(dirs, axis=1)[:, None]
    probes = center + dirs * rng.uniform(3.0, 4.5, size=(30, 1))   # first/second solvation shell
    direct = np.concatenate([R.compute_solvent_potential_at_coords_real_space(sol, probes[i:i + 5], downsample=1)
                             for i in range(0, len(probes), 5)])
    fixed = RegularGridInterpolator((ax, ax, ax), grid)(probes)
    old = RegularGridInterpolator((ax, ax, ax), grid.transpose(2, 1, 0))(probes)
    spread_fixed = np.std(fixed - direct); spread_old = np.std(old - direct)
    print(f"    FFT - direct: fixed offset {np.mean(fixed - direct):.2f} +/- {spread_fixed:.2f}, "
          f"old transpose {np.mean(old - direct):.2f} +/- {spread_old:.2f} kJ/mol/e (30 points, 3-4.5 A from O)")
    assert spread_fixed < 0.25 * spread_old, (spread_fixed, spread_old)
    print("ok  FFT potential orientation fixed")


def test_continuous_disabled():
    try:
        R.RISM_SCF(None, "water.gro", "water.top", scheme='continuous').run()
    except NotImplementedError as e:
        assert 'load:coul' in str(e)
        print("ok  scheme 'continuous' refuses to run")
        return
    raise AssertionError("continuous scheme did not raise")


def test_unsupported_solvent():
    try:
        R.RISM_SCF(None, "water.gro", "water.top", solvent='spc')
    except ValueError:
        print("ok  non-TIP3P solvent rejected")
        return
    raise AssertionError("spc accepted")


if __name__ == "__main__":
    test_tip3p_parameters()
    test_continuous_disabled()
    test_unsupported_solvent()
    if os.path.exists(HUV):
        sol, mol = fake_sol(), water_mol()
        test_charge_density_matches_old_formula(sol)
        test_potential_at_nuclei_unchanged(sol, mol)
        test_fft_orientation(sol, mol)
    else:
        print("skip [data] tests: huv_water.txt not found")
    print("ALL TESTS PASSED")
