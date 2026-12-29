"""
Run the PySCF/EPISOL RISM-SCF side of the QE benchmark.

    python benchmark/run_episol_side.py OUTDIR [--jobs N] [--only name1,name2]

Each case runs in OUTDIR/<name>/ (EPISOL writes into the working directory) and writes result.json.
Common settings match the QE inputs from make_qe_inputs.py: PBE, TIP3P, KH closure, 298 K, no IDC.
"""
import os, sys, json, subprocess, argparse

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PY = sys.executable
COMMON = dict(xc='pbe', closure='KH', temperature=298.0, gen_idc=False, solvent='tip3p', scheme='esp')

CASES = {
    'water_L20':        dict(gro='water.gro', top='water.top', box=20.0),
    'water_L30':        dict(gro='water.gro', top='water.top', box=30.0),
    'water_L40':        dict(gro='water.gro', top='water.top', box=40.0),
    'water_L30_res0.5': dict(gro='water.gro', top='water.top', box=30.0, rism_resolution=0.5),
    'water_L30_res0.2': dict(gro='water.gro', top='water.top', box=30.0, rism_resolution=0.2),
    'water_L30_augtz':  dict(gro='water.gro', top='water.top', box=30.0, basis='aug-cc-pvtz'),
    'methane_L30':      dict(gro='methane.gro', top='methane.top', box=30.0),
    'acetic_L30':       dict(gro='CH3COOH.gro', top='acid.top', box=30.0),
    'water_L30_augqz':  dict(gro='water.gro', top='water.top', box=30.0, basis='aug-cc-pvqz'),
    'methane_L30_augtz': dict(gro='methane.gro', top='methane.top', box=30.0, basis='aug-cc-pvtz'),
    'acetic_L30_augtz': dict(gro='CH3COOH.gro', top='acid.top', box=30.0, basis='aug-cc-pvtz'),
    # full back-coupling (solvent potential as a one-electron operator)
    'water_L30_augqz_full':   dict(gro='water.gro', top='water.top', box=30.0, basis='aug-cc-pvqz', backcoupling='full'),
    'water_L30_full':         dict(gro='water.gro', top='water.top', box=30.0, backcoupling='full'),
    'methane_L30_augtz_full': dict(gro='methane.gro', top='methane.top', box=30.0, basis='aug-cc-pvtz', backcoupling='full'),
    'acetic_L30_augtz_full':  dict(gro='CH3COOH.gro', top='acid.top', box=30.0, basis='aug-cc-pvtz', backcoupling='full', max_cycles=100),
    'water_L30_mulliken_631gs': dict(gro='water.gro', top='water.top', box=30.0, scheme='mulliken', basis='6-31g*', max_cycles=30),
}

WORKER = r'''
import sys, json, os
sys.path.insert(0, ROOT)
from rism_scf import RISM_SCF
kw = json.loads(sys.argv[1])
gro, top = kw.pop('gro_local'), kw.pop('top_local')
s = RISM_SCF(None, gro, top, **kw)
s.run()
res = dict(settings=kw, converged=s.converged, cycles=s.n_cycles, rism_residual=s.rism_residual,
           E_gas=s.E_gas, E_tot=s.E_tot, E_pol_kcal=s.E_pol_cost, exGF_kcal=s.exGF_kcal, excess_kcal=s.excess_kcal,
           dG_GF_kcal=None if s.dG_solv is None else s.dG_solv * 627.509,
           dG_closure_kcal=None if s.dG_solv_closure is None else s.dG_solv_closure * 627.509,
           charges=[float(q) for q in s.charges], E_list=[float(e) for e in s.E_list],
           charges_gas=[float(q) for q in s.charges_gas],
           exGF_gas_charges_kcal=s.exGF_gas_charges_kcal, excess_gas_charges_kcal=s.excess_gas_charges_kcal)
import numpy as np
from pyscf import lib
R = s.mol.atom_coords() * lib.param.BOHR                      # Angstrom
EA_TO_DEBYE = 4.80320
def qdip(q):
    return (np.asarray(q)[:, None] * R).sum(0) * EA_TO_DEBYE
res['dipole_gas_density_D'] = s.mf_gas.dip_moment(dm=s.mf_gas.make_rdm1(), verbose=0).tolist()
res['dipole_solv_density_D'] = s.mf_gas.dip_moment(dm=s.dm, verbose=0).tolist()
res['dipole_gas_esp_D'] = qdip(s.charges_gas).tolist()
res['dipole_solv_esp_D'] = qdip(s.charges).tolist()
json.dump(res, open('result.json', 'w'), indent=1)
'''.replace('ROOT', repr(ROOT))


def write_gro(src, dst, box_ang):
    lines = open(src).read().splitlines()
    n = int(lines[1])
    old = [float(v) for v in lines[2 + n].split()[:3]]
    shift = [(box_ang / 10.0 - b) / 2.0 for b in old]
    out = lines[:2]
    for line in lines[2:2 + n]:
        xyz = [float(line[20 + 8 * k:28 + 8 * k]) + shift[k] for k in range(3)]
        out.append(line[:20] + "".join(f"{v:8.4f}" for v in xyz) + line[44:])
    out.append(f"{box_ang / 10.0:10.5f}{box_ang / 10.0:10.5f}{box_ang / 10.0:10.5f}")
    open(dst, 'w').write("\n".join(out) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('outdir'); ap.add_argument('--jobs', type=int, default=4); ap.add_argument('--only', default='')
    a = ap.parse_args()
    names = [n for n in CASES if not a.only or n in a.only.split(',')]
    env = dict(os.environ, OMP_NUM_THREADS='2', PATH=os.path.expanduser('~/episol/bin') + ':' + os.environ['PATH'])
    procs, queue = [], list(names)
    while queue or procs:
        while queue and len(procs) < a.jobs:
            name = queue.pop(0)
            case = dict(CASES[name]); d = os.path.join(a.outdir, name); os.makedirs(d, exist_ok=True)
            gro, top, box = case.pop('gro'), case.pop('top'), case.pop('box')
            write_gro(os.path.join(ROOT, gro), os.path.join(d, os.path.basename(gro)), box)
            subprocess.run(['cp', os.path.join(ROOT, top), d], check=True)
            kw = dict(COMMON, **case, gro_local=os.path.basename(gro), top_local=os.path.basename(top))
            log = open(os.path.join(d, 'run.out'), 'w')
            procs.append((name, subprocess.Popen([PY, '-c', WORKER, json.dumps(kw)], cwd=d, env=env, stdout=log, stderr=subprocess.STDOUT)))
            print(f"started {name}", flush=True)
        for item in list(procs):
            if item[1].poll() is not None:
                procs.remove(item); print(f"finished {item[0]} rc={item[1].returncode}", flush=True)
        import time; time.sleep(2)


if __name__ == '__main__':
    main()
