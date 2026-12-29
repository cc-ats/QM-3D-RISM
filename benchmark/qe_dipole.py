"""
Dipole moment (Debye) of a neutral molecule from a pp.x valence-density cube (plot_num=0) and UPF valence charges.
Plain Python (no numpy) so it runs on Swan's system python.

    python3 qe_dipole.py CUBE PSEUDO_DIR LABEL=UPF [LABEL=UPF ...]   (labels in atom order are read from the .in)
Simpler: python3 qe_dipole.py CUBE PW_INPUT PSEUDO_DIR
"""
import sys, re, os

BOHR_TO_ANG = 0.529177210903
EA_TO_DEBYE = 4.80320


def zval(upf):
    m = re.search(r'z_valence="\s*([\d.Ee+-]+)"', open(upf).read())
    if m:
        return float(m.group(1))
    m = re.search(r'([\d.]+)\s+Z valence', open(upf).read())
    return float(m.group(1))


def species_z(pw_input, pseudo_dir):
    txt = open(pw_input).read()
    block = txt.split('ATOMIC_SPECIES')[1].split('ATOMIC_POSITIONS')[0]
    sp = {l.split()[0]: zval(os.path.join(pseudo_dir, l.split()[2])) for l in block.strip().splitlines() if l.strip()}
    pos = txt.split('ATOMIC_POSITIONS')[1].split('K_POINTS')[0].strip().splitlines()[1:]
    return [sp[l.split()[0]] for l in pos if l.strip()]


def main(cube, pw_input, pseudo_dir):
    zs = species_z(pw_input, pseudo_dir)
    with open(cube) as f:
        f.readline(); f.readline()
        p = f.readline().split(); nat = abs(int(p[0])); org = [float(x) for x in p[1:4]]
        ax = [f.readline().split() for _ in range(3)]
        n = [int(a[0]) for a in ax]; v = [[float(x) for x in a[1:4]] for a in ax]
        atoms = [[float(x) for x in f.readline().split()[2:5]] for _ in range(nat)]
        assert nat == len(zs), (nat, len(zs))
        dV = abs(v[0][0] * v[1][1] * v[2][2])            # orthogonal cell
        # Put each coordinate in the periodic image closest to the molecule's centre (minimum image)
        c = [sum(a[k] for a in atoms) / nat for k in range(3)]
        L = [n[k] * v[k][k] for k in range(3)]
        def wrap(x, k):
            d = x - c[k]
            return c[k] + d - L[k] * round(d / L[k])
        coord = [[wrap(org[k] + i * v[k][k], k) for i in range(n[k])] for k in range(3)]
        sx = sy = sz = q = 0.0
        i = j = kk = 0
        for line in f:
            for t in line.split():
                rho = float(t)
                q += rho; sx += rho * coord[0][i]; sy += rho * coord[1][j]; sz += rho * coord[2][kk]
                kk += 1
                if kk == n[2]:
                    kk = 0; j += 1
                    if j == n[1]:
                        j = 0; i += 1
    nel = q * dV
    mu = [sum(z * a[k] for z, a in zip(zs, atoms)) - [sx, sy, sz][k] * dV for k in range(3)]   # e*bohr
    mu_D = [m * BOHR_TO_ANG * EA_TO_DEBYE for m in mu]
    tot = sum(m * m for m in mu_D) ** 0.5
    print(f"{cube}: electrons {nel:.5f} (Z_val {sum(zs):.1f}); dipole D = [{mu_D[0]:.4f}, {mu_D[1]:.4f}, {mu_D[2]:.4f}], |mu| = {tot:.4f}")


if __name__ == '__main__':
    main(*sys.argv[1:4])
