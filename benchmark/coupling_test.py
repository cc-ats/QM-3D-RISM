"""
Same solvent, two ways of coupling it to the electrons.

Takes the converged solvent of a finished run (huv_<prefix>.txt), keeps it fixed, and solves the solute SCF twice:
  esp  : this code's scheme II, the solvent potential at the nuclei acting through the ESP-charge derivatives
  full : the solvent electrostatic potential V(r) as a one-electron operator over the whole density (as in QE),
         V from the FFT grid interpolated onto PySCF's DFT integration grid.
Prints the dipoles and interaction energies. A constant offset of V (FFT G=0) does not matter for a neutral solute.

    python benchmark/coupling_test.py RUN_DIR
"""
import os, sys, json, glob, types
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
import rism_scf as R
import episol
from episol import epipy
from pyscf import gto, dft, lib
from pyscf.dft import numint
from scipy.interpolate import RegularGridInterpolator

KCAL = 627.509


def scf_in_field(mol, xc, dF, e_nuc_extra, dm0):
    mf = dft.RKS(mol); mf.xc = xc; mf.conv_tol = 1e-10
    h0 = mf.get_hcore
    mf.get_hcore = lambda *a, **k: h0(*a, **k) + dF
    en = mf.energy_nuc
    mf.energy_nuc = lambda *a, **k: en(*a, **k) + e_nuc_extra
    mf.kernel(dm0=dm0)
    assert mf.converged
    return mf


def main(run_dir):
    res = json.load(open(os.path.join(run_dir, 'result.json')))
    st = res['settings']; basis = st.get('basis', '6-311++g**'); xc = st.get('xc', 'pbe'); resol = st.get('rism_resolution', 0.25)
    gro = glob.glob(os.path.join(run_dir, '*.gro'))[0]; prefix = os.path.splitext(os.path.basename(gro))[0]
    huv = os.path.join(run_dir, f'huv_{prefix}.txt')
    cache = {}
    def select_grid(q):
        col = int(q.split()[-1])
        if col not in cache:
            cache[col] = epipy.reader(types.SimpleNamespace(resolution=resol), file_in=huv, atom_to_select=col)
        return cache[col]
    sol = types.SimpleNamespace(select_grid=select_grid, resolution=resol)
    solvent = R.read_episol_solvent(os.path.join(os.path.dirname(episol.__file__), 'solvents', 'tip3p-amber14.01A.gaff'))

    mol = gto.M(atom=R.parse_gro_to_pyscf_atoms(gro), basis=basis, verbose=0)
    gas = dft.RKS(mol); gas.xc = xc; gas.conv_tol = 1e-10; gas.kernel(); dm_gas = gas.make_rdm1()
    Z = mol.atom_charges()

    # esp coupling (scheme II), potential at nuclei from the direct real-space sum
    V_A = R.compute_solvent_potential_at_nuclei(sol, mol, np.zeros(3), solvent=solvent) / R.HARTREE_TO_KJ
    mf_esp = scf_in_field(mol, xc, R.compute_fock_derivative(mol, V_A), float(Z @ V_A), dm_gas)

    # full coupling: -V(r) on the electrons, +Z V(R_A) on the nuclei, V from the FFT grid
    Vg = R.compute_solvent_potential_grid_fft(sol, solvent=solvent) / R.HARTREE_TO_KJ           # Hartree/e, [x,y,z]
    ax = [np.arange(n) * resol for n in Vg.shape]
    interp = RegularGridInterpolator(ax, Vg)
    grids = dft.gen_grid.Grids(mol); grids.level = 4; grids.build()
    Vp = interp(grids.coords * lib.param.BOHR)
    ao = numint.eval_ao(mol, grids.coords)
    V_el = -lib.einsum('p,pi,pj->ij', grids.weights * Vp, ao, ao)
    V_A_fft = interp(mol.atom_coords() * lib.param.BOHR)
    mf_full = scf_in_field(mol, xc, V_el, float(Z @ V_A_fft), dm_gas)

    out = {}
    for name, mf in (('gas', gas), ('esp', mf_esp), ('full', mf_full)):
        dm = mf.make_rdm1()
        mu = gas.dip_moment(dm=dm, verbose=0)
        q = np.asarray(R.fit_esp_charges(mol, dm))
        out[name] = dict(dipole_D=float(np.linalg.norm(mu)), dipole_vec=mu.tolist(),
                         E_pol_kcal=float((gas.energy_tot(dm=dm) - gas.e_tot) * KCAL),
                         esp_charges=q.round(4).tolist(),
                         # interaction of this density with the fixed solvent, in both pictures
                         E_int_esp_kcal=float(q @ V_A * KCAL),
                         E_int_full_kcal=float((Z @ V_A_fft + np.einsum('ij,ji', V_el, dm)) * KCAL))
    out['check_V_at_nuclei_direct_minus_fft_kcal_per_e'] = ((V_A - V_A_fft) * KCAL).round(3).tolist()
    out['converged_run'] = dict(dipole_D=float(np.linalg.norm(res.get('dipole_solv_density_D', [np.nan] * 3))), E_pol_kcal=res['E_pol_kcal'])
    print(json.dumps(out, indent=1))
    json.dump(out, open(os.path.join(run_dir, 'coupling.json'), 'w'), indent=1)


if __name__ == '__main__':
    main(sys.argv[1])
