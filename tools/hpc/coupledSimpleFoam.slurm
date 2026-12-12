#!/bin/bash
# SLURM job for coupledSimpleFoam (doc/CLUSTER.md). Submit it from the case directory:
#
#   pure MPI, one rank per core (the measured layout):
#     sbatch --nodes=2 --ntasks-per-node=32 tools/hpc/coupledSimpleFoam.slurm
#   hybrid, 4 OpenMP threads per rank (unmeasured; for meshes too small to split further):
#     sbatch --nodes=2 --ntasks-per-node=8 --cpus-per-task=4 tools/hpc/coupledSimpleFoam.slurm
#
# It sets numberOfSubdomains to the job's task count, decomposes, runs with every rank bound to
# its cores, and reconstructs the last time. Edit the module/environment lines for your site.
#SBATCH --job-name=coupledSimpleFoam
#SBATCH --time=02:00:00
#SBATCH --exclusive
#SBATCH --output=slurm-%j.out
set -euo pipefail

# --- site environment: the same MPI for OpenFOAM, PETSc and srun -----------------------------
# module load openmpi/4.1 petsc/3.21
set +u; . "${FOAM_BASHRC:-/opt/openfoam14/etc/bashrc}"; set -u

# --- threads: one per allocated CPU of a task (1 unless --cpus-per-task) ----------------------
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
export OMP_PROC_BIND=close OMP_PLACES=cores

n=$SLURM_NTASKS
foamDictionary -entry numberOfSubdomains -set "$n" system/decomposeParDict > /dev/null
decomposePar -force > log.decomposePar 2>&1

echo "coupledSimpleFoam: $n ranks on $SLURM_JOB_NUM_NODES node(s), $OMP_NUM_THREADS thread(s) per rank"
srun --cpu-bind=cores coupledSimpleFoam -parallel > log.coupledSimpleFoam 2>&1

reconstructPar -latestTime > log.reconstructPar 2>&1
grep -E 'OpenMP:|converged|ExecutionTime' log.coupledSimpleFoam | tail -4
