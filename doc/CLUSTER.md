# coupledSimpleFoam on a cluster

How to build coupledSimpleFoam with PETSc on a Linux cluster, run it under SLURM or plain
`mpirun`, place its MPI ranks and OpenMP threads, and run it in parallel on Windows. This is step
4.8 of the CPU plan in [CPU-HPC.md](CPU-HPC.md). Nothing here has been run on more than one node
yet; see section 6.

## 1. What a parallel build needs

| Part | Needed for | Notes |
| --- | --- | --- |
| OpenFOAM 14 (openfoam.org) | everything | Built against the cluster's MPI (section 2.3). |
| PETSc 3.19 or newer | every parallel run | `pkg-config` must find it (`PETSc.pc` or `petsc.pc`); `Allwmake` prints `PETSc backend : enabled`. |
| hypre, inside PETSc | the conjugate temperature solve (BoomerAMG) and `preconditioner fieldsplit` | The default p-U preconditioner, `blockAMG`, is coupledSimpleFoam's own and needs no hypre. |
| The same MPI for both | every parallel run | PETSc and OpenFOAM must link one MPI library. Two MPIs in one process fail at start-up or hang in the first collective. |
| Eigen 3 headers | the build | Header-only; serial backend. |

Check the pairing before a long job:

```bash
pkg-config --modversion PETSc            # e.g. 3.19.6
mpicc --showme:link                      # the MPI that PETSc's build used (OpenMPI)
ldd $FOAM_LIBBIN/openmpi-system/libPstream.so | grep -i mpi
ldd $FOAM_USER_APPBIN/coupledSimpleFoam | grep -i -E 'mpi|petsc'
```

The two `ldd` lines must name the same `libmpi`.

## 2. Build recipes

### 2.1 Ubuntu packages (a workstation, or a cluster with Ubuntu nodes)

This is what the CI runs (`.github/workflows/ci.yml`):

```bash
sudo apt-get install -y openfoam14 petsc-dev libeigen3-dev pkg-config
. /opt/openfoam14/etc/bashrc
./Allwmake
```

`petsc-dev` brings PETSc 3.19 with hypre, built against the system OpenMPI, which is also the MPI
of the `openfoam14` package.

### 2.2 Spack

On a cluster without suitable packages, build PETSc and hypre with Spack against the MPI that
OpenFOAM will use, and point `pkg-config` at it:

```bash
spack install petsc +hypre +mpi ~fortran ^openmpi    # or ^mpich, ^intel-oneapi-mpi
spack load petsc openmpi
export PKG_CONFIG_PATH=$(spack location -i petsc)/lib/pkgconfig:$PKG_CONFIG_PATH
pkg-config --modversion PETSc
```

Prefer the site's MPI to a new one: declare it as an external in `packages.yaml`
(`openmpi: externals: [{spec: openmpi@4.1.6, prefix: /opt/openmpi}], buildable: false`), so
PETSc, OpenFOAM and the batch system's launcher all use the one MPI built for the interconnect.

### 2.3 OpenFOAM against that MPI

The Foundation's package uses the system OpenMPI. On a cluster, build OpenFOAM 14 from source with
the same MPI as PETSc:

```bash
spack load openmpi                       # or: module load openmpi/4.1
cd OpenFOAM-14
export WM_MPLIB=SYSTEMOPENMPI            # SYSTEMMPI with MPI_ROOT, MPI_ARCH_FLAGS, MPI_ARCH_INC, MPI_ARCH_LIBS for others
. etc/bashrc
./Allwmake -j
```

Then build coupledSimpleFoam in that environment (`./Allwmake`). `Make/options` takes the MPI
include and link flags from `mpicc --showme`, which OpenMPI understands. With MPICH or Intel MPI,
add the MPI include path through `EXE_INC` (see `doc/INSTALL.md`).

### 2.4 Windows (FoamWin)

FoamWin ships two builds of coupledSimpleFoam:

- `bin/coupledSimpleFoam.exe`: serial, Eigen only.
- `bin/msmpi/coupledSimpleFoam.exe`: PETSc 3.22 with hypre over Microsoft MPI, built by FoamWin's
  `scripts/build-petsc.sh`.

With Microsoft MPI installed, FoamWin's shell runs it in parallel:

```powershell
. "<install>\of14-shell.ps1" -Quiet -Parallel
Invoke-FoamWinParallel -Processes 8 -Application coupledSimpleFoam
```

The FoamWin release decides which coupledSimpleFoam version is inside; the parallel conjugate mode
(step 4.5b) and the defaults below arrive with the first release after this commit.

## 3. Running

### 3.1 mpirun

```bash
decomposePar -force
mpirun -np 32 --bind-to core --map-by core coupledSimpleFoam -parallel > log.coupledSimpleFoam 2>&1
reconstructPar -latestTime
```

### 3.2 SLURM

`tools/hpc/coupledSimpleFoam.slurm` is a complete job script: it sets the decomposition to the
job's task count, decomposes, runs with `srun --cpu-bind=cores`, and reconstructs. Its header
shows the pure-MPI and the hybrid layouts. Submit it from the case directory:

```bash
sbatch --nodes=2 --ntasks-per-node=32 /path/to/coupledSimpleFoam/tools/hpc/coupledSimpleFoam.slurm
```

`srun` needs an MPI built with SLURM's PMI (PMIx or PMI2), as site MPIs are. With an MPI that is
not, use `mpirun` inside the allocation instead; OpenMPI reads the allocation from SLURM.

## 4. Ranks, threads and pinning

coupledSimpleFoam's own loops (assembly, residuals, the block AMG's smoothing) are OpenMP-threaded.
PETSc is not: in the p-U solve, 72% of an iteration at one rank (section 4.2 of
[CPU-HPC.md](CPU-HPC.md)), extra threads per rank sit idle. So:

- **Use one MPI rank per core and one thread per rank.** That is what every measurement in
  CPU-HPC.md uses.
- **Pin the ranks** (`--bind-to core`, `srun --cpu-bind=cores`). A pinned rank also sees only its
  own core, so it starts one OpenMP thread.
- **Hybrid layouts** (fewer ranks, several threads each) only help where the run is limited by
  ranks rather than cores: a mesh too small to split further, or a memory limit per rank. Set
  `--cpus-per-task` (SLURM) or `--map-by slot:PE=N` (OpenMPI) and `OMP_NUM_THREADS` to the same N.
  This layout has not been measured against pure MPI.

### 4.1 The thread default

Before this step, an unset `OMP_NUM_THREADS` gave every rank a thread per hardware thread of the
node. Four ranks on the i9-13900 (24 cores) then ran 4 x 24 threads, and with another job on the
machine the threads, which spin while they wait, fought for the cores. stripChannel's
`Allrun-parallel`, 4 ranks, the same 36 outer iterations and the same answer:

| `OMP_NUM_THREADS` | Wall time |
| --- | ---: |
| unset (before) | 414.1 s |
| 1 | 3.0 s |
| unset (now: 1 thread per rank) | 2.7 s |

Serial, stripChannelRAS (10,920 cells) took 13 s per outer iteration at the old default against
0.08 s with 4 threads, under the same load.

Now, when `OMP_NUM_THREADS` is not set, a rank that the launcher bound to some of the node's
processors uses all of them; an unbound rank takes the node's processors divided by the ranks on
the node (from `OMPI_COMM_WORLD_LOCAL_SIZE`, `MPI_LOCALNRANKS`, `MV2_COMM_WORLD_LOCAL_SIZE`,
`PMI_LOCAL_SIZE` or `SLURM_NTASKS_PER_NODE`; all ranks are taken to share one node when none is
set). Either way it takes at most one thread per 10,000 cells of its mesh. The log says what it chose:

```
OpenMP: 1 threads per rank (OMP_NUM_THREADS unset: 24 processors for 4 rank(s) on this node, 2728 cells, at most one thread per 10000)
```

A set `OMP_NUM_THREADS` is always used as given.

## 5. Checks

`.github/workflows/ci.yml` builds against the Foundation's package and Ubuntu's PETSc on every
pull request and on `main`. It runs cavity serially and stripChannel's `Allrun-parallel` on 4 MPI
ranks with `OMP_NUM_THREADS` unset, and checks each against its reference values (stripChannel's
pressure drop to 1e-5).

## 6. Not done: the multi-node run

The roadmap's measure for this step is a 1-4 node scaling table of the 2.15M-cell duct. It needs
a cluster, which this work has not had. The single-node baseline in CPU-HPC.md section 2 is the
reference to compare against. To produce the table on a SLURM cluster:

```bash
# one job per node count; BENCH_ROOT on a shared file system
for n in 1 2 4; do
  sbatch --nodes=$n --ntasks-per-node=32 --exclusive --wrap \
    "MPI_LAUNCH='srun --cpu-bind=cores -n' ONLY=duct tools/cpu-bench/bench_cpu.sh results/cluster-${n}node $((32*n)) 80 128"
done
```

`bench_cpu.sh` takes the launcher from `MPI_LAUNCH` (default `mpirun --bind-to core -np`).
