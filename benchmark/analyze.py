"""
Compare QE 3D-RISM-SCF with the PySCF/EPISOL RISM-SCF results.

    python benchmark/analyze.py QE_DIR EPISOL_DIR [OUT.json]

QE energies follow Nishihara & Otani, PRB 96, 115429 (2017), Eq. 3: A = E_DFT + dmu (KH closure), so
    E_pol(QE) = (A - dmu) - E_vac,  dG = A - E_vac = E_pol + dmu.
"""
import os, re, sys, json, glob
import numpy as np

RY_KCAL = 627.5094740631 / 2.0


def parse_qe(path):
    if not os.path.exists(path):
        return None
    txt = open(path).read()
    out = dict(done='JOB DONE' in txt)
    e = re.findall(r'^!\s+total energy\s+=\s+(-?\d+\.\d+) Ry', txt, re.M)
    fin = re.findall(r'Final energy\s+=\s+(-?\d+\.\d+) Ry', txt)
    out['E_Ry'] = float(fin[-1]) if fin else (float(e[-1]) if e else None)
    s = re.findall(r'solvation energy \(RISM\)\s+=\s+(-?\d+\.\d+) Ry', txt)
    out['dmu_Ry'] = float(s[-1]) if s else None
    blocks = re.findall(r'Total\s+Closure\s+(-?[\d.E+-]+) kcal/mol\s+GaussFluct\s+(-?[\d.E+-]+) kcal/mol', txt)
    if blocks:
        out['dmu_closure_kcal'], out['dmu_GF_kcal'] = map(float, blocks[-1])
    out['rism3d_not_converged'] = len(re.findall(r'3D-RISM.*not.*converged|not converged.*3D-RISM', txt, re.I | re.S)) > 0
    return out


def qe_results(qe_dir):
    res = {}
    for d in sorted(glob.glob(os.path.join(qe_dir, 'bench', '*')) + glob.glob(os.path.join(qe_dir, 'calib', '*'))):
        name = os.path.relpath(d, qe_dir)
        solv = [f for f in glob.glob(os.path.join(d, '*_solv.out'))]
        if not solv:
            continue
        mol = os.path.basename(solv[0]).replace('_solv.out', '')
        s = parse_qe(solv[0])
        # vacuum: same folder, else the matching box folder without the RISM tag
        vac = os.path.join(d, mol + '_vac.out')
        if not os.path.exists(vac):
            base = re.sub(r'_(drism|xrism)(_esolv\d+)?$', '', d)
            vac = os.path.join(base, mol + '_vac.out')
        v = parse_qe(vac)
        r = dict(solv=s, vac=v, vac_file=os.path.relpath(vac, qe_dir))
        if s and v and s['E_Ry'] is not None and v['E_Ry'] is not None and s['dmu_Ry'] is not None:
            r['dG_closure_kcal'] = (s['E_Ry'] - v['E_Ry']) * RY_KCAL
            r['dmu_closure_kcal_from_energy'] = s['dmu_Ry'] * RY_KCAL
            r['E_pol_kcal'] = r['dG_closure_kcal'] - r['dmu_closure_kcal_from_energy']
            if 'dmu_GF_kcal' in s:
                r['dG_GF_kcal'] = r['E_pol_kcal'] + s['dmu_GF_kcal']
        res[name] = r
    return res


def episol_results(ep_dir):
    res = {}
    for f in sorted(glob.glob(os.path.join(ep_dir, '*', 'result.json'))):
        res[os.path.basename(os.path.dirname(f))] = json.load(open(f))
    return res


# ------------------------------------------------------------------ structure
def gvv_episol(path=os.path.expanduser('~/episol/share/eprism3d/solvent/gvv.tip3p.1DDRISM.01A.txt'), dr=0.01):
    g = np.loadtxt(path)
    return np.arange(len(g)) * dr, g          # columns as in the file


def gvv_qe(path):
    d = np.loadtxt(path, comments='#', skiprows=5)
    return d[:, 0], d[:, 1:]


def first_peak(r, g, rmin=1.0, gmin=0.5):
    """First local maximum of g(r) above gmin beyond rmin: (r, g)."""
    for i in range(1, len(r) - 1):
        if r[i] > rmin and g[i] > gmin and g[i] >= g[i - 1] and g[i] > g[i + 1]:
            return float(r[i]), float(g[i])
    return None, None


def compare_gvv(qe_file):
    r1, g1 = gvv_episol(); r2, g2 = gvv_qe(qe_file)
    labels = ['O-O', 'O-H', 'H-H']
    out = {}
    for k, lab in enumerate(labels):
        out[lab] = dict(episol=first_peak(r1, g1[:, k], 1.2 if lab != 'O-H' else 1.2), qe=first_peak(r2, g2[:, k], 1.2))
    return out


def read_cube(path):
    with open(path) as f:
        f.readline(); f.readline()
        n0 = f.readline().split(); nat = abs(int(n0[0])); org = np.array(list(map(float, n0[1:4])))
        ax = [f.readline().split() for _ in range(3)]
        n = [int(a[0]) for a in ax]; step = np.array([[float(x) for x in a[1:4]] for a in ax])
        atoms = [f.readline().split() for _ in range(nat)]
        data = np.array(f.read().split(), float).reshape(n)
    return org, step, data, atoms


def radial(grid_vals, coords, center, rmax=8.0, dr=0.1):
    d = np.linalg.norm(coords - center, axis=1)
    bins = np.arange(0, rmax + dr, dr); idx = np.digitize(d, bins) - 1
    m = (idx >= 0) & (idx < len(bins) - 1)
    s = np.bincount(idx[m], weights=grid_vals[m], minlength=len(bins) - 1); c = np.bincount(idx[m], minlength=len(bins) - 1)
    with np.errstate(invalid='ignore'):
        return 0.5 * (bins[1:] + bins[:-1]), s / c


def main():
    qe_dir, ep_dir = sys.argv[1], sys.argv[2]
    out = dict(qe=qe_results(qe_dir), episol=episol_results(ep_dir))
    f = os.path.join(qe_dir, 'bench', 'water_L30_drism', 'tmp', 'water_solv.1drism')
    if os.path.exists(f):
        out['gvv_drism'] = compare_gvv(f)
    f = os.path.join(qe_dir, 'bench', 'water_L30_xrism', 'tmp', 'water_solv.1drism')
    if os.path.exists(f):
        out['gvv_xrism'] = compare_gvv(f)
    json.dump(out, open(sys.argv[3] if len(sys.argv) > 3 else 'benchmark_results.json', 'w'), indent=1, default=float)
    print(json.dumps(out, indent=1, default=float)[:20000])


if __name__ == '__main__':
    main()
