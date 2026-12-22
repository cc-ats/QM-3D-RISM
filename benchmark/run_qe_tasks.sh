#!/bin/bash
#SBATCH --job-name=qe_rism_bench
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --ntasks=16
#SBATCH --mem=60G
#SBATCH --time=06:00:00
#SBATCH --output=%x_%j.log
# Run pw.x tasks from a list ("<dir> <prefix>" per line), CONC at a time with NP MPI ranks each.
# Usage: sbatch [--qos=short] run_qe_tasks.sh TASKFILE [CONC]
TASKS=${1:?task file}; CONC=${2:-2}; NP=$(( SLURM_NTASKS / CONC ))
source /mnt/nrdstor/centurion/kluong3/software/qe-7.6/env.sh
export OMP_NUM_THREADS=1 OMPI_MCA_hwloc_base_binding_policy=none
cd "$SLURM_SUBMIT_DIR"
run_one() {
  dir=$1; pref=$2; np=$3
  cd "$dir" || return 1
  mkdir -p tmp
  start=$(date +%s)
  mpirun -n $np pw.x -in $pref.in > $pref.out 2>&1
  rc=$?
  if [ $rc -eq 0 ] && [ -f $pref.post.in ]; then mpirun -n $np pprism.x -in $pref.post.in > $pref.post.out 2>&1; fi
  echo "$(date +%T) $dir $pref rc=$rc $(( $(date +%s) - start ))s"
}
export -f run_one
grep -v '^\s*$' "$TASKS" | xargs -P $CONC -L 1 bash -c 'run_one "$0" "$1" '"$NP"
echo "ALL DONE $(date +%T)"
