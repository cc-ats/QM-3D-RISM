"""
Tests for the full back-coupling operator (RISM_SCF(..., backcoupling='full')).
Run from the repository root:  python tests/test_backcoupling.py
"""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT); sys.path.insert(0, HERE)
import rism_scf as R
from test_step0 import fake_sol, HUV, RES
from pyscf import gto, lib

N = 120   # 30 A box at 0.25 A


def mol631():
    return gto.M(atom=R.parse_gro_to_pyscf_atoms(os.path.join(ROOT, "water.gro")), basis='6-31g', verbose=0)


def with_potential(grid_kj, fn):
    """Run fn() while compute_solvent_potential_grid_fft returns grid_kj (kJ/mol/e)."""
    orig = R.compute_solvent_potential_grid_fft
    R.compute_solvent_potential_grid_fft = lambda sol, solvent=None: grid_kj
    try:
        return fn()
    finally:
        R.compute_solvent_potential_grid_fft = orig


class GridOnly:
    resolution = RES


def test_constant_potential(mol, op):
    c = 0.05                                            # Hartree/e
    F, E_nuc, V_nuc = with_potential(np.full((N, N, N), c * R.HARTREE_TO_KJ), lambda: op.build(GridOnly()))
    S = mol.intor('int1e_ovlp')
    assert np.abs(F + c * S).max() < 1e-6, np.abs(F + c * S).max()
    dm = np.random.RandomState(0).rand(*S.shape); dm = dm + dm.T
    dm *= mol.nelectron / np.einsum('ij,ji', dm, S)    # N electrons
    shift = np.einsum('ij,ji', F, dm) + E_nuc            # -cN + c*sum(Z) = 0 for a neutral solute
    assert abs(shift) < 1e-6, shift
    print(f"ok  constant potential: F = -c S (max err {np.abs(F + c * S).max():.1e}), energy shift {shift:.1e} Eh")


def test_linear_potential(mol, op):
    a = 0.01                                            # Hartree/e per Angstrom along y
    y = np.arange(N) * RES
    grid = np.broadcast_to((a * y)[None, :, None], (N, N, N)) * R.HARTREE_TO_KJ
    F, E_nuc, V_nuc = with_potential(np.ascontiguousarray(grid), lambda: op.build(GridOnly()))
    ref = -a * lib.param.BOHR * mol.intor('int1e_r')[1]  # -int V chi chi, r in bohr
    err = np.abs(F - ref).max()
    assert err < 1e-6, err
    ref_nuc = a * mol.atom_coords()[:, 1] * lib.param.BOHR
    assert np.abs(V_nuc - ref_nuc).max() < 1e-10
    print(f"ok  linear potential matches dipole integrals (max err {err:.1e} Eh)")


def test_real_solvent(mol, op):
    sol = fake_sol()
    F, E_nuc, V_nuc = op.build(sol)
    direct = R.compute_solvent_potential_at_nuclei(sol, mol, np.zeros(3)) / R.HARTREE_TO_KJ
    rel = (V_nuc - V_nuc.mean()) - (direct - direct.mean())
    assert np.abs(rel).max() * R.HARTREE_TO_KJ < 1.0, rel * R.HARTREE_TO_KJ
    assert np.allclose(F, F.T, atol=1e-12)
    print(f"ok  real solvent: V at nuclei FFT vs direct agree to {np.abs(rel).max() * R.HARTREE_TO_KJ:.3f} kJ/mol/e "
          f"after removing the constant offset ({(V_nuc - direct).mean() * R.HARTREE_TO_KJ:.2f} kJ/mol/e)")


def test_options():
    for kw in (dict(backcoupling='x'), dict(backcoupling='full', scheme='mulliken')):
        try:
            R.RISM_SCF(None, "water.gro", "water.top", **kw)
        except ValueError:
            continue
        raise AssertionError(f"{kw} accepted")
    print("ok  invalid back-coupling options rejected")


if __name__ == "__main__":
    test_options()
    mol = mol631(); op = R.SolventPotentialOperator(mol)
    test_constant_potential(mol, op)
    test_linear_potential(mol, op)
    if os.path.exists(HUV):
        test_real_solvent(mol, op)
    print("ALL TESTS PASSED")
