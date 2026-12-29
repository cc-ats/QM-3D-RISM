"""
Diagnostic RISM-SCF loop: the solvent sees ESP charges (as in scheme II), but the solute electrons feel the full
solvent potential V(r) as a one-electron operator (as in QE). Not a production scheme (the energy is not variational
in this mixed form); used to test whether ESP-derivative coupling causes the extra polarization relative to QE.

    python benchmark/hybrid_scf.py WORK_DIR GRO TOP [--basis aug-cc-pvqz] [--box 30]
"""
import os, sys, json, argparse, shutil
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
import rism_scf as R
from run_episol_side import write_gro
from episol import epipy
from pyscf import gto, dft, lib
from pyscf.dft import numint
from scipy.interpolate import RegularGridInterpolator

KCAL = 627.509


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('work'); ap.add_argument('gro'); ap.add_argument('top')
    ap.add_argument('--basis', default='aug-cc-pvqz'); ap.add_argument('--box', type=float, default=30.0)
    ap.add_argument('--max-cycles', type=int, default=40); a = ap.parse_args()
    os.makedirs(a.work, exist_ok=True)
    gro = os.path.basename(a.gro); top = os.path.basename(a.top)
    write_gro(os.path.abspath(a.gro), os.path.join(a.work, gro), a.box); shutil.copy(a.top, a.work)
    os.chdir(a.work)
    prefix = os.path.splitext(gro)[0]
    rs = R.RISM_SCF(None, gro, top, basis=a.basis, xc='pbe', closure='KH', temperature=298.0, gen_idc=False)

    mol = gto.M(atom=R.parse_gro_to_pyscf_atoms(gro), basis=a.basis, verbose=0)
    gas = dft.RKS(mol); gas.xc = 'pbe'; gas.conv_tol = 1e-10; gas.kernel(); dm = gas.make_rdm1()
    Z = mol.atom_charges()
    grids = dft.gen_grid.Grids(mol); grids.level = 4; grids.build()
    ao = numint.eval_ao(mol, grids.coords)
    q = np.asarray(R.fit_esp_charges(mol, dm), float)

    sol0 = epipy(gro, top, convert=True, gen_idc=False)
    solute_path = os.path.abspath(sol0.solute_top)
    solvent = R.read_episol_solvent(sol0.solvent_path + sol0.solvent_top)
    E_prev, hist = None, []
    for cycle in range(1, a.max_cycles + 1):
        sol = rs._run_rism(gro, solute_path, q, prefix)
        Vg = R.compute_solvent_potential_grid_fft(sol, solvent=solvent) / R.HARTREE_TO_KJ
        interp = RegularGridInterpolator([np.arange(n) * sol.resolution for n in Vg.shape], Vg)
        V_el = -lib.einsum('p,pi,pj->ij', grids.weights * interp(grids.coords * lib.param.BOHR), ao, ao)
        e_nuc = float(Z @ interp(mol.atom_coords() * lib.param.BOHR))
        mf = dft.RKS(mol); mf.xc = 'pbe'; mf.conv_tol = 1e-10
        h0 = mf.get_hcore; mf.get_hcore = lambda *x, **k: h0(*x, **k) + V_el
        en = mf.energy_nuc; mf.energy_nuc = lambda *x, **k: en(*x, **k) + e_nuc
        E = mf.kernel(dm0=dm); dm = mf.make_rdm1()
        q_new = np.asarray(R.fit_esp_charges(mol, dm), float)
        dq = float(np.abs(q_new - q).max()); dE = abs(E - E_prev) if E_prev is not None else np.inf
        q, E_prev = q_new, E
        hist.append(dict(cycle=cycle, E=E, dq=dq, dipole=float(np.linalg.norm(gas.dip_moment(dm=dm, verbose=0)))))
        print(hist[-1], flush=True)
        if dE < 1e-6 and dq < 1e-4:
            break
    sol = rs._run_rism(gro, solute_path, q, prefix)
    gf, cl = R.extract_free_energies_from_log(f"{prefix}.log")
    E_pol = (gas.energy_tot(dm=dm) - gas.e_tot) * KCAL
    out = dict(basis=a.basis, cycles=len(hist), converged=hist[-1]['dq'] < 1e-4, E_pol_kcal=E_pol,
               dmu_KH_kcal=cl / 4.184, dmu_GF_kcal=gf / 4.184, dG_KH_kcal=E_pol + cl / 4.184, dG_GF_kcal=E_pol + gf / 4.184,
               dipole_D=hist[-1]['dipole'], charges=q.round(4).tolist(), history=hist)
    print(json.dumps({k: v for k, v in out.items() if k != 'history'}, indent=1))
    json.dump(out, open('hybrid.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
