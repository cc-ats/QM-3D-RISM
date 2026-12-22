"""
Generate Quantum ESPRESSO 3D-RISM inputs that match the PySCF/EPISOL RISM-SCF setup.

    python benchmark/make_qe_inputs.py OUTDIR

Writes into OUTDIR:
  pseudo/H2O.tip3p-episol.MOL   TIP3P water built from EPISOL's tip3p-amber14.01A.gaff (same charges, LJ, geometry)
  calib/<case>/                 Step 2: Nishihara & Otani PRB 96, 115429 (2017) Table I setup (BLYP, SPC, KH, 300 K, 20 A)
  bench/<case>/                 Step 3: matched benchmark (PBE, TIP3P, KH, 298 K, solute LJ from the GROMACS .top)
  tasks.txt                     one "<dir> <input-prefix>" line per pw.x run
"""
import os, re, sys, math

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
KJ_PER_KCAL = 4.184
EPISOL_TIP3P = os.path.expanduser("~/episol/share/eprism3d/solvent/tip3p-amber14.01A.gaff")
UPF = {'H': 'H.pbe-van_ak.UPF', 'C': 'C.pbe-van_ak.UPF', 'O': 'O.pbe-van_ak.UPF'}
MASS = {'H': 1.008, 'C': 12.011, 'O': 15.999}
AVOGADRO = 6.02214076e23


# ---------------------------------------------------------------- solvent
def read_gaff_solvent(path):
    density, atoms, bonds, section = None, [], {}, None
    for raw in open(path):
        line = raw.split('#')[0].strip()
        if not line:
            continue
        if line.startswith('['):
            section = line.strip('[]').strip().lower(); continue
        p = line.split()
        if section == 'solvent' and p[0] == 'density':
            density = float(p[1])                      # molecules / nm^3
        elif section == 'atom' and len(p) >= 7:
            atoms.append(dict(name=p[0], charge=float(p[4]), sigma_nm=float(p[5]), eps_kj=float(p[6])))
        elif section == 'bond' and len(p) >= 3:
            bonds[(p[0].split('.')[1], p[1].split('.')[1])] = float(p[2]) * 10.0   # nm -> A
    return density, atoms, bonds


def write_tip3p_mol(path):
    density, atoms, bonds = read_gaff_solvent(EPISOL_TIP3P)
    assert [a['name'] for a in atoms] == ['OW', 'HW', 'HW2'], atoms
    r_oh, r_hh = bonds[('OW', 'HW')], bonds[('HW', 'HW2')]
    half = r_hh / 2.0
    y = math.sqrt(r_oh ** 2 - half ** 2)
    xyz = [(0.0, 0.0, 0.0), (half, y, 0.0), (-half, y, 0.0)]
    mass = MASS['O'] + 2 * MASS['H']
    dens_gcm3 = density * 1e21 * mass / AVOGADRO
    mol_per_L = density / 0.602214076
    rows = lambda vals, fmt: "\n".join("      " + fmt.format(v) for v in vals)
    with open(path, 'w') as f:
        f.write(f"""<MOL version="1.0.0">
  <MOL_INFO>
    TIP3P water generated from EPISOL {os.path.basename(EPISOL_TIP3P)}
    (charges, LJ sigma/epsilon, O-H {r_oh:.4f} A, H-H {r_hh:.4f} A, density {density} /nm^3 = {mol_per_L:.4f} mol/L)
  </MOL_INFO>
  <MOL_HEADER author="benchmark/make_qe_inputs.py" date="2026-12-21" comment="TIP3P(EPISOL)" formula="H2O"
              has_charge="T" has_lj="T" number_of_atoms="3"/>
  <MOL_MASS type="real" size="1" columns="1" UNITS="g/mol">
    {mass:.5f}
  </MOL_MASS>
  <MOL_DENSITY type="real" size="1" columns="1" UNITS="g/cm^3">
    {dens_gcm3:.6f}
  </MOL_DENSITY>
  <MOL_ELEMENT type="character" size="3" columns="1" len="5">
O/h2o
H/h2o
H/h2o
  </MOL_ELEMENT>
  <MOL_XYZ type="real" size="9" columns="3" UNITS="angstrom">
""" + "\n".join(f"    {x:10.6f} {y_:10.6f} {z:10.6f}" for x, y_, z in xyz) + f"""
  </MOL_XYZ>
  <MOL_CHARGE type="real" size="3" columns="1">
{rows([a['charge'] for a in atoms], '{:+.6f}')}
  </MOL_CHARGE>
  <MOL_LJ>
    <MOL_EPSILON type="real" size="3" columns="1" UNITS="kcal/mol">
{rows([a['eps_kj'] / KJ_PER_KCAL for a in atoms], '{:.7f}')}
    </MOL_EPSILON>
    <MOL_SIGMA type="real" size="3" columns="1" UNITS="angstrom">
{rows([a['sigma_nm'] * 10.0 for a in atoms], '{:.6f}')}
    </MOL_SIGMA>
  </MOL_LJ>
</MOL>
""")
    return mol_per_L


# ---------------------------------------------------------------- solute
def read_gro(path):
    lines = open(path).read().splitlines()
    n = int(lines[1])
    atoms = []
    for line in lines[2:2 + n]:
        name = line[10:15].strip()
        sym = re.sub(r'\d+', '', name)
        sym = sym[0] if sym.upper() in ('OW', 'HW') or not (len(sym) > 1 and sym[1].islower()) else sym[:2]
        atoms.append((sym, [float(line[20 + 8 * k:28 + 8 * k]) * 10.0 for k in range(3)]))
    box = [float(v) * 10.0 for v in lines[2 + n].split()[:3]]
    return atoms, box


def read_top_lj(path):
    """Per-atom (sigma A, epsilon kcal/mol) from a GROMACS .top ([atomtypes] + [atoms])."""
    types, per_atom, section = {}, [], None
    for raw in open(path):
        line = raw.split(';')[0].strip()
        if not line:
            continue
        if line.startswith('['):
            section = line.strip('[]').strip(); continue
        p = line.split()
        if section == 'atomtypes':
            types[p[0]] = (float(p[-2]) * 10.0, float(p[-1]) / KJ_PER_KCAL)
        elif section == 'atoms':
            per_atom.append(types[p[1]])
    return per_atom


def species_for(atoms, lj):
    """Distinct QE species per (element, sigma, epsilon)."""
    labels, table = [], {}
    for (sym, _), (sig, eps) in zip(atoms, lj):
        key = (sym, round(sig, 6), round(eps, 8))
        if key not in table:
            count = sum(1 for k in table if k[0] == sym) + 1
            table[key] = f"{sym}{count}"
        labels.append(table[key])
    return labels, table


def pw_input(prefix, cell, atoms, labels, table, *, rism, xc=None, calculation='scf', ecutwfc=30.0, ecutrho=240.0,
             closure='kh', tempv=298.0, ecutsolv=None, mol_file='H2O.tip3p-episol.MOL', solvent_density='55.4999 ',
             density_unit='mol/L', dielectric=None, solute_lj_names=None, rism3d_conv_thr=1e-6, extra_system=""):
    sp = sorted(table.items(), key=lambda kv: kv[1])
    out = [" &control",
           f"    calculation = '{calculation}'", f"    prefix = '{prefix}'", "    pseudo_dir = '../../pseudo/'",
           "    outdir = './tmp/'", "    tprnfor = .true."]
    if rism:
        out.append("    trism = .true.")
    out += [" /", " &system", "    ibrav = 1", f"    A = {cell:.6f}", f"    nat = {len(atoms)}", f"    ntyp = {len(sp)}",
            f"    ecutwfc = {ecutwfc}", f"    ecutrho = {ecutrho}", "    occupations = 'fixed'"]
    if xc:
        out.append(f"    input_dft = '{xc}'")
    if extra_system:
        out.append(extra_system)
    out += [" /", " &electrons", "    conv_thr = 1.0d-9", "    mixing_beta = 0.4", " /"]
    if calculation == 'relax':
        out += [" &ions", "    ion_dynamics = 'bfgs'", " /"]
    if rism:
        out += [" &rism", "    nsolv = 1", f"    closure = '{closure}'", f"    tempv = {tempv}"]
        if ecutsolv:
            out.append(f"    ecutsolv = {ecutsolv}")
        if dielectric:
            out.append(f"    rism1d_dielectric = {dielectric}")
        out += ["    rism1d_conv_thr = 1.0e-8", f"    rism3d_conv_thr = {rism3d_conv_thr:.1e}", "    rism3d_maxstep = 10000"]
        for i, ((sym, sig, eps), lab) in enumerate(sp, start=1):
            if solute_lj_names:
                out.append(f"    solute_lj({i}) = '{solute_lj_names}'")
            else:
                out += [f"    solute_lj({i}) = 'none'", f"    solute_epsilon({i}) = {eps:.8f}", f"    solute_sigma({i}) = {sig:.6f}"]
        out.append(" /")
    out.append("ATOMIC_SPECIES")
    for (sym, sig, eps), lab in sp:
        out.append(f" {lab:4s} {MASS[sym]:8.3f}  {UPF[sym]}")
    out.append("ATOMIC_POSITIONS angstrom")
    for lab, (sym, xyz) in zip(labels, atoms):
        out.append(f" {lab:4s} {xyz[0]:12.6f} {xyz[1]:12.6f} {xyz[2]:12.6f}")
    out.append("K_POINTS gamma")
    if rism:
        out += [f"SOLVENTS {{{density_unit}}}", f" H2O  {solvent_density} {mol_file}"]
    return "\n".join(out) + "\n"


def emit(outdir, case, prefix, text, tasks):
    d = os.path.join(outdir, case)
    os.makedirs(d, exist_ok=True)
    open(os.path.join(d, prefix + '.in'), 'w').write(text)
    tasks.append(f"{case} {prefix}")


def shifted(atoms, box, cell):
    s = [(cell - b) / 2.0 for b in box]
    return [(sym, [x + s[k] for k, x in enumerate(xyz)]) for sym, xyz in atoms]


def main(outdir):
    os.makedirs(os.path.join(outdir, 'pseudo'), exist_ok=True)
    mol_per_L = write_tip3p_mol(os.path.join(outdir, 'pseudo', 'H2O.tip3p-episol.MOL'))
    dens = f"{mol_per_L:.6f}"
    tasks = []

    # Step 3: matched benchmark (PBE, TIP3P, KH, 298 K), solute LJ from the .top, gro geometry
    mols = {'water': ('water.gro', 'water.top'), 'methane': ('methane.gro', 'methane.top'), 'acetic': ('CH3COOH.gro', 'acid.top')}
    for name, (gro, top) in mols.items():
        atoms, box = read_gro(os.path.join(ROOT, gro))
        lj = read_top_lj(os.path.join(ROOT, top))
        assert len(lj) == len(atoms), name
        labels, table = species_for(atoms, lj)
        cells = (20.0, 30.0, 40.0) if name == 'water' else (30.0,)
        for cell in cells:
            at = shifted(atoms, box, cell)
            for rism in (True, False):
                for dielectric in ((78.41, None) if (rism and name == 'water' and cell == 30.0) else ((78.41,) if rism else (None,))):
                    tag = f"{name}_L{int(cell)}" + ("" if not rism else ("_drism" if dielectric else "_xrism"))
                    pref = name + ("_solv" if rism else "_vac")
                    emit(outdir, f"bench/{tag}", pref, pw_input(pref, cell, at, labels, table, rism=rism, xc='pbe',
                         solvent_density=dens, dielectric=dielectric), tasks)
        if name == 'water':   # cutoff checks at 30 A: plane-wave cutoff and solvent cutoff
            at = shifted(atoms, box, 30.0)
            for tag, kw in (("ecut40", dict(ecutwfc=40.0, ecutrho=320.0)), ("esolv240", dict(ecutsolv=240.0))):
                for rism in (True, False):
                    if tag == "esolv240" and not rism:
                        continue
                    pref = "water" + ("_solv" if rism else "_vac")
                    emit(outdir, f"bench/water_L30_drism_{tag}", pref, pw_input(pref, 30.0, at, labels, table, rism=rism, xc='pbe',
                         solvent_density=dens, dielectric=78.41 if rism else None, **kw), tasks)

    # Step 2: calibration against Nishihara & Otani 2017, Table I (BLYP, SPC, KH, 300 K, 20 A, 25/225 Ry, ecutsolv 144, relaxed)
    calib = {
        'H2O': ([('O', [10.0, 10.0, 10.0]), ('H', [10.81649, 10.57736, 10.0]), ('H', [9.18351, 10.57736, 10.0])],
                [(3.1660, 0.1554), (1.0000, 0.0460), (1.0000, 0.0460)], None),
        'HCHO': ([('C', [10.0, 10.609, 10.0]), ('O', [10.0, 9.425, 10.0]), ('H', [9.075, 11.191, 10.0]), ('H', [10.925, 11.191, 10.0])],
                 [(0, 0), (0, 0), (0, 0), (0, 0)], 'opls-aa'),
    }
    for name, (atoms, lj, ljname) in calib.items():
        labels, table = species_for(atoms, lj)
        for rism in (True, False):
            pref = name + ("_solv" if rism else "_vac")
            emit(outdir, f"calib/{name}", pref, pw_input(pref, 20.0, atoms, labels, table, rism=rism, xc='blyp', calculation='relax',
                 ecutwfc=25.0, ecutrho=225.0, closure='kh', tempv=300.0, ecutsolv=144.0, mol_file='H2O.spc.MOL',
                 solvent_density='1.0', density_unit='g/cm^3', solute_lj_names=ljname, rism3d_conv_thr=1e-5), tasks)

    open(os.path.join(outdir, 'tasks.txt'), 'w').write("\n".join(tasks) + "\n")
    print(f"{len(tasks)} pw.x inputs written to {outdir}; TIP3P density {mol_per_L:.6f} mol/L")


if __name__ == "__main__":
    main(sys.argv[1])
