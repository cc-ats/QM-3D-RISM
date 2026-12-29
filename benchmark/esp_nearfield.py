"""
First-order estimate of how much the ESP point-charge picture changes the 3D-RISM excess chemical potential
compared with the full solute charge density (electrons + nuclei), as QE uses.

In 3D-RISM, d(dmu)/d u_s(r) = rho_s g_s(r). A change dV(r) of the solute electrostatic potential acting on site
charges q_s therefore changes dmu by  sum_s q_s rho_s int g_s dV = int rho_q(r) dV(r) dr  (the "+1" part of g = h+1
cancels for a neutral solvent). Here dV = V_density - V_ESP, both from the gas-phase PySCF density, and rho_q is the
solvent charge density of a finished run (huv_<prefix>.txt).

    python benchmark/esp_nearfield.py RUN_DIR [--basis aug-cc-pvtz] [--rcut 7] [--state gas|full]

--state full: instead of the gas-phase density, use the density solved in the run's final (fixed) solvent field with
the full one-electron coupling (reproduces the converged state of hybrid_scf.py).
"""
import os, sys, json, glob, types, argparse
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
import rism_scf as R
from episol import epipy
from pyscf import gto, dft, lib

HARTREE_KCAL = 627.509


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('run_dir'); ap.add_argument('--basis', default=None)
    ap.add_argument('--rcut', type=float, nargs='+', default=[4.0, 5.0, 7.0, 9.0])
    ap.add_argument('--state', choices=['gas', 'full'], default='gas'); a = ap.parse_args()
    rfile = os.path.join(a.run_dir, 'result.json')
    res = json.load(open(rfile)) if os.path.exists(rfile) else dict(settings=dict(xc='pbe'))
    basis = a.basis or res['settings'].get('basis', '6-311++g**')
    gro = glob.glob(os.path.join(a.run_dir, '*.gro'))[0]; prefix = os.path.splitext(os.path.basename(gro))[0]
    huv = os.path.join(a.run_dir, f'huv_{prefix}.txt')
    resol = res['settings'].get('rism_resolution', 0.25)

    cache = {}
    def select_grid(q):
        col = int(q.split()[-1])
        if col not in cache:
            cache[col] = epipy.reader(types.SimpleNamespace(resolution=resol), file_in=huv, atom_to_select=col)
        return cache[col]
    sol = types.SimpleNamespace(select_grid=select_grid, resolution=resol, solvent_path=os.path.dirname(R.__file__) + '/',
                                solvent_top=None)
    solvent = R.read_episol_solvent(os.path.join(os.path.dirname(epipy.__module__ and __import__('episol').__file__),
                                                 'solvents', 'tip3p-amber14.01A.gaff'))
    rho_q = R.solvent_charge_density(sol, solvent)          # e / A^3, [x, y, z]
    nx, ny, nz = rho_q.shape

    mol = gto.M(atom=R.parse_gro_to_pyscf_atoms(gro), basis=basis, verbose=0)
    mf = dft.RKS(mol); mf.xc = res['settings'].get('xc', 'pbe'); mf.conv_tol = 1e-10; mf.kernel(); dm = mf.make_rdm1()
    if a.state == 'full':
        from pyscf.dft import numint
        from scipy.interpolate import RegularGridInterpolator
        Vg = R.compute_solvent_potential_grid_fft(sol, solvent=solvent) / R.HARTREE_TO_KJ
        interp = RegularGridInterpolator([np.arange(n) * resol for n in Vg.shape], Vg)
        grids = dft.gen_grid.Grids(mol); grids.level = 4; grids.build()
        ao = numint.eval_ao(mol, grids.coords)
        V_el = -lib.einsum('p,pi,pj->ij', grids.weights * interp(grids.coords * lib.param.BOHR), ao, ao)
        mfs = dft.RKS(mol); mfs.xc = mf.xc; mfs.conv_tol = 1e-10
        h0 = mfs.get_hcore; mfs.get_hcore = lambda *x, **k: h0(*x, **k) + V_el
        mfs.kernel(dm0=dm); assert mfs.converged
        dm = mfs.make_rdm1()
        print('state full: dipole', float(np.linalg.norm(mf.dip_moment(dm=dm, verbose=0))), 'D')
    q_esp = np.asarray(R.fit_esp_charges(mol, dm), float)
    Rn = mol.atom_coords() * lib.param.BOHR                  # A
    Z = mol.atom_charges()

    X, Y, Zg = np.meshgrid(np.arange(nx) * resol, np.arange(ny) * resol, np.arange(nz) * resol, indexing='ij')
    pts = np.stack([X.ravel(), Y.ravel(), Zg.ravel()], 1); rq = rho_q.ravel()
    dmin = np.min(np.linalg.norm(pts[:, None, :] - Rn[None], axis=2), axis=1) if len(pts) < 2e7 else None
    rmax = max(a.rcut); sel = np.where(dmin < rmax)[0]
    p = pts[sel] / lib.param.BOHR                            # bohr
    v_el = np.empty(len(sel))
    for i in range(0, len(sel), 1000):
        ints = mol.intor('int1e_grids', grids=p[i:i + 1000])
        v_el[i:i + 1000] = -np.einsum('pij,ij->p', ints, dm)
    dist = np.linalg.norm(p[:, None, :] - Rn[None] / lib.param.BOHR, axis=2)          # bohr
    v_nuc = (Z[None] / dist).sum(1)
    v_esp = (q_esp[None] / dist).sum(1)
    dV = (v_el + v_nuc) - v_esp                              # Hartree / e
    w = rq[sel] * resol ** 3                                 # e
    out = dict(run=a.run_dir, basis=basis, state=a.state, q_esp_gas=q_esp.tolist(), per_rcut={})
    for rc in sorted(a.rcut):
        m = dmin[sel] < rc
        out['per_rcut'][rc] = dict(d_dmu_kcal=float((w[m] * dV[m]).sum() * HARTREE_KCAL),
                                   E_elec_esp_kcal=float((w[m] * v_esp[m]).sum() * HARTREE_KCAL),
                                   E_elec_density_kcal=float((w[m] * (v_el + v_nuc)[m]).sum() * HARTREE_KCAL))
    # where the difference comes from: by distance to the nearest solute atom
    shells = [(0, 1.5), (1.5, 2.0), (2.0, 2.5), (2.5, 3.0), (3.0, 4.0), (4.0, rmax)]
    out['by_shell_kcal'] = {f"{lo}-{hi}": float((w * dV)[(dmin[sel] >= lo) & (dmin[sel] < hi)].sum() * HARTREE_KCAL) for lo, hi in shells}
    print(json.dumps(out, indent=1))
    json.dump(out, open(os.path.join(a.run_dir, f'nearfield_{a.state}.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
