#!/bin/bash
#SBATCH --job-name=amber_rism
#SBATCH --time=01:00:00
#SBATCH --qos=short
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=amber_rism_%j.out
# EPISOL vs AmberTools 3D-RISM on fixed-charge solutes (see amber_compare.py).
# Run from the folder holding the case subfolders.
set -e
module load ambertools/24
export OMP_NUM_THREADS=4
# 1D-DRISM-KH TIP3P matched to EPISOL's tip3p-amber14 file: 298 K, eps 78.41, 33.42288 nm^-3 = 55.50 M
cat > tip3p.inp <<INP
&PARAMETERS
OUTLST='x', THEORY='DRISM', CLOSUR='KH',
NR=16384, DR=0.025, routup=100, toutup=30,
NIS=20, DELVV=0.3, TOLVV=1.e-12,
KSAVE=-1, KSHOW=1, maxste=10000,
SMEAR=1, ADBCOR=0.5,
TEMPER=298, DIEps=78.41,
NSP=1
/
&SPECIES
DENSITY=55.50,
MODEL="$AMBERHOME/dat/rism1d/mdl/cTIP3P.mdl"
/
INP
[ -f tip3p.xvv ] || rism1d tip3p > tip3p.1d.out
for d in */; do d=${d%/}; [ -f $d/solute.parm7 ] || continue
  cd $d
  common="--prmtop solute.parm7 --rst solute.rst7 --xvv ../tip3p.xvv --closure kh --gf --solvbox 30,30,30 --grdspc 0.25,0.25,0.25 --tolerance 1e-8 --notreeDCF --notreeTCF --verbose 1"
  rism3d.snglpnt $common --solvcut 9999 > amber_exact.out 2>&1 || echo "FAIL $d exact"
  rism3d.snglpnt $common --solvcut 10   > amber_cut10.out 2>&1 || echo "FAIL $d cut10"
  echo done $d
  cd ..
done
