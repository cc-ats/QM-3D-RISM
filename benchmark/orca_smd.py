#!/usr/bin/env python
"""Write ORCA inputs (gas, CPCM, SMD; PBE, same basis and geometry as the 3D-RISM-SCF cases)
and parse their outputs.

    python orca_smd.py write OUTDIR    # then run orca_smd.sh on Swan inside OUTDIR
    python orca_smd.py parse OUTDIR
Fixed gas-phase geometry: dG = E(solvated) - E(gas).
"""
import json, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pcm_compare import CASES, SCRATCH, mol_from_gro, HARTREE_TO_KCAL

SOLV = {"gas": "", "cpcm": "%cpcm\n  epsilon 78.3553\n  refrac 1.3330\nend\n",
        "smd": "%cpcm\n  smd true\n  SMDsolvent \"water\"\nend\n"}

def write(outdir):
    os.makedirs(outdir, exist_ok=True)
    for name, (gro, basis) in CASES.items():
        mol = mol_from_gro(f"{SCRATCH}/{gro}", "sto-3g")
        atoms = [(a[0], a[1]) for a in mol.atom]
        xyz = "\n".join(f"{el} {x:.6f} {y:.6f} {z:.6f}" for el, (x, y, z) in atoms)
        for model, block in SOLV.items():
            kw = f"! PBE {basis} VeryTightSCF DefGrid3 NoRI" + ("" if model == "gas" else " CPCM(water)")
            open(f"{outdir}/{name}_{model}.inp", "w").write(f"{kw}\n%maxcore 3000\n{block}* xyz 0 1\n{xyz}\n*\n")

def parse(outdir):
    E = {}
    for f in os.listdir(outdir):
        m = re.match(r"(\w+?)_(gas|cpcm|smd)\.out$", f)
        if not m: continue
        txt = open(os.path.join(outdir, f)).read()
        e = re.findall(r"FINAL SINGLE POINT ENERGY\s+(-?\d+\.\d+)", txt)
        cds = re.findall(r"Free-energy \(cav\+disp\)\s*:\s*(-?\d+\.\d+)", txt)
        ok = "ORCA TERMINATED NORMALLY" in txt
        E.setdefault(m.group(1), {})[m.group(2)] = dict(E=float(e[-1]) if e else None, ok=ok,
                                                       cds=float(cds[-1]) if cds else None)
    res = {}
    for name, d in E.items():
        g = d.get("gas", {}).get("E")
        r = {}
        for model in ("cpcm", "smd"):
            if g is not None and d.get(model, {}).get("E") is not None:
                r[f"{model}_dG_kcal"] = (d[model]["E"] - g) * HARTREE_TO_KCAL
        if d.get("smd", {}).get("cds") is not None:
            r["smd_cds_kcal"] = d["smd"]["cds"] * HARTREE_TO_KCAL
        r["all_ok"] = all(v["ok"] for v in d.values())
        res[name] = r
        print(name, json.dumps(r))
    json.dump(res, open(os.path.join(outdir, "orca_smd.json"), "w"), indent=1)

if __name__ == "__main__":
    {"write": write, "parse": parse}[sys.argv[1]](sys.argv[2])
