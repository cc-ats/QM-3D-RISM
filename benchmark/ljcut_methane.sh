#!/bin/bash
# Methane LJ-cutoff scan with EPISOL (README "Follow-up tests"). Run from a scratch folder holding methane.solute and
# methane50.gro (methane centred in a 5 nm box), next to ../episol_full/methane_L30_augtz_full/.
cd "$(dirname "$0")"; export PATH=~/episol/bin:$PATH
SOLV=/Users/khangluong/miniconda3/envs/iam-plus/lib/python3.11/site-packages/episol/solvents/tip3p-amber14.01A.gaff
cp ../episol_full/methane_L30_augtz_full/methane.gro methane30.gro
run(){ tag=$1; gro=$2; nr=$3; rlj=$4
  eprism3d -f $gro -s methane.solute -p $SOLV -coulomb coulomb -rlj $rlj -rcoul 1 -T 298.0 -log $tag.log -nr ${nr}x${nr}x${nr} -ndiis 5 -errtolrism 1e-08 -delvv 0.5 -dynamic-delvv 1 -pwd ./ -ov $tag -cmd closure=KH rism,step=5000 report:all -nt 4 -v 1 > $tag.out 2>&1; echo done $tag; }
run b30_r1.00 methane30.gro 120 1.0
run b50_r1.00 methane50.gro 200 1.0
run b50_r1.45 methane50.gro 200 1.45
run b50_r1.64 methane50.gro 200 1.64
run b50_r2.00 methane50.gro 200 2.0
