#!/usr/bin/env python
"""Continuum solvation (PySCF IEF-PCM and SMD) at the same geometry, functional and basis
as the 3D-RISM-SCF benchmark cases, for comparison with 3D-RISM and experiment.

    python pcm_compare.py OUTJSON

Fixed gas-phase geometry (as in the RISM runs): dG = E(solvated SCF) - E(gas SCF).
IEF-PCM gives the electrostatic part only (PySCF default radii); SMD (with CDS terms) runs in ORCA: orca_smd.sh.
"""
import json
import sys

import numpy as np
from pyscf import dft, gto

HARTREE_TO_KCAL = 627.509474
SCRATCH = "/private/tmp/claude-501/s/240462621510/scratchpad/episol_full"
CASES = {
    "water": ("water_L30_augqz_full/water.gro", "aug-cc-pvqz"),
    "methane": ("methane_L30_augtz_full/methane.gro", "aug-cc-pvtz"),
    "acetic": ("acetic_L30_augtz_full/CH3COOH.gro", "aug-cc-pvtz"),
}
EPS_WATER = 78.3553


def mol_from_gro(path, basis):
    lines = open(path).read().splitlines()
    n = int(lines[1])
    atoms = []
    for l in lines[2:2 + n]:
        name = l[10:15].strip()
        el = name.rstrip("0123456789")[:1] if name[:2] not in ("Cl", "Br", "Na") else name[:2]
        xyz = [float(l[20:28]) * 10, float(l[28:36]) * 10, float(l[36:44]) * 10]
        atoms.append((el, xyz))
    return gto.M(atom=atoms, basis=basis, unit="Angstrom", verbose=0)


def run(mol):
    def ks():
        mf = dft.RKS(mol, xc="PBE")
        mf.conv_tol = 1e-10
        mf.grids.level = 4
        return mf
    gas = ks()
    e_gas = gas.kernel()
    dip_gas = np.linalg.norm(gas.dip_moment(verbose=0))
    out = {"E_gas": e_gas, "dipole_gas_D": dip_gas}

    mf = ks().PCM()
    mf.with_solvent.method = "IEF-PCM"
    mf.with_solvent.eps = EPS_WATER
    e = mf.kernel()
    out["iefpcm_dG_kcal"] = (e - e_gas) * HARTREE_TO_KCAL
    out["iefpcm_dipole_D"] = float(np.linalg.norm(mf.dip_moment(verbose=0)))

    # SMD needs PySCF built with -DENABLE_SMD=ON; the pip build lacks the CDS term, so SMD runs in ORCA.
    try:
        mf = ks().SMD()
        mf.with_solvent.solvent = "water"
        e = mf.kernel()
        out["smd_dG_kcal"] = (e - e_gas) * HARTREE_TO_KCAL
    except RuntimeError as exc:
        out["smd_error"] = str(exc).splitlines()[0]
    return out


if __name__ == "__main__":
    res = {}
    for name, (gro, basis) in CASES.items():
        res[name] = dict(basis=basis, **run(mol_from_gro(f"{SCRATCH}/{gro}", basis)))
        print(name, json.dumps(res[name]), flush=True)
    json.dump(res, open(sys.argv[1], "w"), indent=1)
