#!/usr/bin/env python
"""EPISOL vs AmberTools rism3d.snglpnt: same solute, same charges, same TIP3P.

Fixed point charges (no SCF), so only the 3D-RISM solvers (and their 1D solvent
susceptibilities) differ.

    python amber_compare.py prep  OUTDIR   # build .solute/.gro (EPISOL) and .parm7/.rst7 (Amber)
    python amber_compare.py episol OUTDIR  # run EPISOL locally on every case
    python amber_compare.py collect OUTDIR # parse EPISOL logs and Amber outputs into a table

The Amber side runs on Swan with amber_compare.sh.
"""
import json
import os
import re
import shutil
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)

SCRATCH = "/private/tmp/claude-501/s/240462621510/scratchpad/episol_full"
RESULTS = os.path.join(HERE, "results", "full_backcoupling")
SOLVENT = ("/Users/khangluong/miniconda3/envs/iam-plus/lib/python3.11/site-packages/"
           "episol/solvents/tip3p-amber14.01A.gaff")
KJ_TO_KCAL = 1.0 / 4.184

# case -> (run folder, gro, solute, result json)
SYSTEMS = {
    "water": ("water_L30_augqz_full", "water.gro", "water.solute", "water_L30_augqz_full.json"),
    "methane": ("methane_L30_augtz_full", "methane.gro", "methane.solute", "methane_L30_augtz_full.json"),
    "acetic": ("acetic_L30_augtz_full", "CH3COOH.gro", "acid.solute", "acetic_L30_augtz_full.json"),
}


def read_solute(path):
    atoms = []
    for line in open(path):
        if line.startswith(("#", "[")) or not line.strip():
            continue
        p = line.split()
        atoms.append(dict(name=p[1], mass=float(p[4]), q=float(p[5]),
                          sigma_nm=float(p[6]), eps_kj=float(p[7])))
    return atoms


def read_gro(path):
    lines = open(path).read().splitlines()
    n = int(lines[1])
    xyz = np.array([[float(l[20:28]), float(l[28:36]), float(l[36:44])] for l in lines[2:2 + n]])
    box = [float(x) for x in lines[2 + n].split()[:3]]
    return xyz * 10.0, box  # Angstrom, nm


def write_parm(atoms, charges, xyz_ang, stem):
    import parmed
    s = parmed.Structure()
    znum = {"H": 1, "C": 6, "N": 7, "O": 8}
    for i, (a, q) in enumerate(zip(atoms, charges)):
        sig_ang = a["sigma_nm"] * 10.0
        at = parmed.AtomType(f"T{i}", i + 1, a["mass"], znum[a["name"][0]])
        at.set_lj_params(a["eps_kj"] * KJ_TO_KCAL, sig_ang * 2 ** (1 / 6) / 2)
        atom = parmed.Atom(name=f"{a['name']}{i + 1}", type=f"T{i}", charge=float(q), mass=a["mass"],
                           atomic_number=znum[a["name"][0]],
                           rmin=sig_ang * 2 ** (1 / 6) / 2, epsilon=a["eps_kj"] * KJ_TO_KCAL)
        atom.atom_type = at
        s.add_atom(atom, "MOL", 1)
    s.coordinates = xyz_ang
    parm = parmed.amber.AmberParm.from_structure(s)
    parm.save(stem + ".parm7", overwrite=True)
    parm.save(stem + ".rst7", overwrite=True)
    parm.save(stem + ".pdb", overwrite=True)
    # Check what rism3d will read back: per-atom sigma/eps from the LJ tables.
    back = parmed.load_file(stem + ".parm7", stem + ".rst7")
    for a, b, q in zip(atoms, back.atoms, charges):
        assert abs(b.charge - q) < 1e-6, (b.charge, q)
        assert abs(b.rmin * 2 / 2 ** (1 / 6) - a["sigma_nm"] * 10) < 1e-4
        assert abs(b.epsilon - a["eps_kj"] * KJ_TO_KCAL) < 1e-6


def cases():
    out = []
    for mol, (run, gro, solute, res) in SYSTEMS.items():
        r = json.load(open(os.path.join(RESULTS, res)))
        out.append((f"{mol}_gas", mol, np.array(r["charges_gas"])))
        out.append((f"{mol}_solv", mol, np.array(r["charges"])))
    return out


def prep(outdir):
    from rism_scf import update_solute_charges
    os.makedirs(outdir, exist_ok=True)
    for tag, mol, q in cases():
        run, gro, solute, _ = SYSTEMS[mol]
        d = os.path.join(outdir, tag)
        os.makedirs(d, exist_ok=True)
        shutil.copy(os.path.join(SCRATCH, run, gro), os.path.join(d, "solute.gro"))
        shutil.copy(os.path.join(SCRATCH, run, solute), os.path.join(d, "solute.solute"))
        q = q - q.mean() if abs(q.sum()) < 1e-3 else q  # remove fit round-off, keep neutral
        update_solute_charges(os.path.join(d, "solute.solute"), q)
        atoms = read_solute(os.path.join(d, "solute.solute"))
        qq = [a["q"] for a in atoms]  # the 6-decimal charges EPISOL will use
        xyz, box = read_gro(os.path.join(d, "solute.gro"))
        assert box == [3.0, 3.0, 3.0], box
        write_parm(atoms, qq, xyz, os.path.join(d, "solute"))
        print(tag, "sum q =", f"{sum(qq):+.6f}", "n =", len(atoms))


def episol(outdir):
    env = dict(os.environ, PATH=os.path.expanduser("~/episol/bin") + ":" + os.environ["PATH"])
    for tag, _, _ in cases():
        d = os.path.join(outdir, tag)
        cmd = (f"eprism3d -f solute.gro -s solute.solute -p {SOLVENT} -coulomb coulomb -rc 1 -T 298.0 "
               f"-log episol.log -nr 120x120x120 -ndiis 5 -errtolrism 1e-08 -delvv 0.5 -dynamic-delvv 1 "
               f"-pwd ./ -ov episol -cmd closure=KH rism,step=5000 report:all -nt 4 -v 1")
        subprocess.run(cmd, shell=True, cwd=d, env=env, check=True,
                       stdout=open(os.path.join(d, "episol.out"), "w"), stderr=subprocess.STDOUT)
        print("done", tag, flush=True)


def parse_episol(log):
    from rism_scf import extract_free_energies_from_log
    exgf, excess = extract_free_energies_from_log(log)
    return excess * KJ_TO_KCAL, exgf * KJ_TO_KCAL


def parse_amber(out):
    txt = open(out).read()
    def total(key):
        m = re.findall(rf"^{key}\s+(-?[\d.Ee+-]+)", txt, re.M)
        return float(m[-1]) if m else None
    return total("rism_excessChemicalPotential"), total("rism_excessChemicalPotentialGF")


def collect(outdir):
    rows = {}
    print(f"{'case':14s} {'EPISOL KH':>10s} {'Amber KH':>10s} {'diff':>7s} {'EPISOL GF':>10s} {'Amber GF':>10s} {'diff':>7s}")
    for tag, _, _ in cases():
        d = os.path.join(outdir, tag)
        e = parse_episol(os.path.join(d, "episol.log")) if os.path.exists(os.path.join(d, "episol.log")) else (None, None)
        amber = {}
        for f in sorted(os.listdir(d)):
            m = re.match(r"amber_(\w+)\.out$", f)
            if m:
                amber[m.group(1)] = parse_amber(os.path.join(d, f))
        rows[tag] = dict(episol_kh=e[0], episol_gf=e[1], amber=amber)
        for variant, a in sorted(amber.items()) or [("-", (None, None))]:
            f = lambda x: f"{x:10.3f}" if x is not None else f"{'-':>10s}"
            g = lambda x, y: f"{x - y:7.3f}" if x is not None and y is not None else f"{'-':>7s}"
            print(f"{tag + '/' + variant:14s} {f(e[0])} {f(a[0])} {g(a[0], e[0])} {f(e[1])} {f(a[1])} {g(a[1], e[1])}")
    json.dump(rows, open(os.path.join(outdir, "compare.json"), "w"), indent=1)


if __name__ == "__main__":
    {"prep": prep, "episol": episol, "collect": collect}[sys.argv[1]](sys.argv[2])
