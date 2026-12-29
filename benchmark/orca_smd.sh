#!/bin/bash
#SBATCH --job-name=orca_smd
#SBATCH --time=02:00:00
#SBATCH --qos=short
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --output=orca_smd_%j.out
# Gas / CPCM / SMD single points written by orca_smd.py. Run inside the folder holding the .inp files.
module load orca/6.1
for f in *.inp; do /util/opt/orca/6.1/openmpi/4.1/gcc/11/orca $f > ${f%.inp}.out 2>&1; echo done $f; done
