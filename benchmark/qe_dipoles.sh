#!/bin/bash
#SBATCH --job-name=qe_dipoles
#SBATCH --partition=batch
#SBATCH --ntasks=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=%x_%j.log
# Valence-density cubes (pp.x plot_num=0) and dipoles for the vacuum and solvated QE runs. Run from benchmark/.
source /mnt/nrdstor/centurion/kluong3/software/qe-7.6/env.sh
export OMP_NUM_THREADS=1 OMPI_MCA_hwloc_base_binding_policy=none
cd "$SLURM_SUBMIT_DIR"
for pair in bench/water_L30:water_vac bench/water_L30_drism:water_solv bench/acetic_L30:acetic_vac bench/acetic_L30_drism:acetic_solv \
            bench/methane_L30:methane_vac bench/methane_L30_drism:methane_solv; do
  d=${pair%%:*}; p=${pair##*:}
  ( cd $d && cat > $p.rho.in <<EOT
 &inputpp
    prefix = '$p', outdir = './tmp/', filplot = '$p.rho.dat', plot_num = 0
 /
 &plot
    iflag = 3, output_format = 6, fileout = '$p.rho.cube'
 /
EOT
    mpirun -n 8 pp.x -in $p.rho.in > $p.rho.out 2>&1 && python3 ../../qe_dipole.py $p.rho.cube $p.in ../../pseudo && rm -f $p.rho.dat )
done
