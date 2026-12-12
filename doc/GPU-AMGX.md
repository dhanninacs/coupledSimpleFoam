# GPU solving with NVIDIA AmgX

coupledSimpleFoam runs its whole linear-algebra path on one NVIDIA GPU through
[AmgX](https://github.com/NVIDIA/AMGX) (BSD-3-Clause), on Linux and on native
Windows (FoamWin), for plain flow, heat transfer and conjugate heat transfer.
This is a different route from the PETSc device path of `coupledSimpleFoam-gpu`
and replaces it as the GPU option: on the hardware measured there the PETSc
route only matched ten CPU cores, and on the public square duct below its
device preconditioner did not converge at all.

## What runs on the GPU

| Piece | Where | How |
| --- | --- | --- |
| The coupled p-U system | `linearSolver AmgX` | one 4x4 block-CSR matrix, BiCGStab + aggregation block AMG with multicolour block DILU smoothing. No field split, so none of PETSc's host-side submatrix extraction |
| A scalar equation (T, k, omega, ...) | `solver AmgX;` in `fvSolution` | an OpenFOAM `lduMatrix` solver: any equation of any solver linked with it. OpenFOAM's own residuals, measured on the host, so `residualControl` means what it always did |
| Conjugate heat transfer | `COUPLED/solidRegions` | the fluid and every solid region as **one** temperature system (`conjugateEnergy`), the interfaces written into the matrix, solved by AmgX (or Eigen on the CPU) |

The assembly stays on the host and is parallelised with OpenMP where it
dominated: the block scatter of the 4x4 values and the residual products run
over rows of a triplet grouping built once (the pattern is static).

## Using it

```c++
COUPLED
{
    linearSolver     AmgX;      // the coupled p-U system on the GPU
    amgxSmoother     GS;        // AMG smoother: GS (default) or DILU
    // amgxPrecision mixed is refused: AmgX 2.5's mixed mode fails here
    pcReuseInterval  8;         // rebuild the AMG hierarchy every 8 solves
    amgxReuse        resetup;   // refresh its values in between (default)
    // relTolReduction 0.05;   // cut each solve's own initial residual 20x;
    //                         // relTol is then the floor against |b|
    // amgxConfig    "...";     // a full AmgX config; outer scope "main"

    solveEnergy      yes;
    Pr               0.7;
    // conjugate heat transfer: run with -region fluid
    solidRegions     (solid);   // regions from splitMeshRegions -cellZones
    rhoCp            1e5;       // fluid rho*Cp, J/m^3/K
    conjugateSolver  AmgX;      // or PETSc (CPU, BoomerAMG) or Eigen (CPU, ILUT)
    conjugateTolerance 1e-9;
    // conjugateRelTol 1e-3;    // optional: reduce by this factor per outer iteration,
                                // one AmgX solver kept and re-setup (default 0: a new
                                // solver solved to conjugateTolerance every iteration)
    timing           yes;       // per-section wall times in the log, and a
                                // `conjugate timing:` line splitting the energy step
}
```

`relTolReduction` (default 0, off) asks each AmgX solve for a fixed reduction of its own
initial residual, which is what AmgX's `RELATIVE_INI_CORE` test measures. `relTol` then
acts as a floor against |b|, as in the PETSc path: when the warm start is already within
`relTol`*|b|, the solve is skipped and returns zero iterations. It must be below 1.

The backend accepts any interleaved block size, not only the 4x4 p-U blocks: a scalar
system (block size 1) is uploaded as 1x1 blocks.

The temperature of a non-conjugate case goes to the GPU with
`T { solver AmgX; tolerance 1e-12; relTol 0; maxIter 1000; }`.

A conjugate case is the multi-region layout `splitMeshRegions` writes: the
fluid region in coupledSimpleFoam's own format (kinematic `p`, constant `nu`),
solid regions with `kappa` in `constant/<solid>/physicalProperties`
(`mixture/transport/kappa`), the interface patches `<fluid>_to_<solid>` /
`<solid>_to_<fluid>` conformal and `fixedValue` (the solve sets them to the
interface temperature). Run `coupledSimpleFoam -region fluid`.

A case laid out for `foamMultiRun` runs with no `-region` and no change: the
regions come from `regionSolvers`, solid-solid interfaces (`<a>_to_<b>`) and
`heatSource` fvModels in the solids are part of the same system, and
`coupledTemperature` interface patches are accepted. See `doc/USAGE.md`
section 9.8.

## AmgX for any OpenFOAM solver (transient runs, mesh changes)

`src/amgxSolvers` builds the scalar AmgX solver as a library, `libamgxSolvers`
(`./Allwmake` with `AMGX_DIR` set; FoamWin ships it in `bin/amgx`). Any solver can
load it, for example `foamRun -solver incompressibleFluid` in a transient
(PIMPLE) run:

```c++
// system/controlDict
libs ("libamgxSolvers.so");      // ".so" also on Windows: FoamWin loads the .dll

// system/fvSolution
p      { solver AmgX; tolerance 1e-6; relTol 0.05; }
pFinal { $p; relTol 0; }
pcorr  { solver AmgX; tolerance 1e-2; relTol 0; }   // with a topology changer
```

- The solver of each field is kept between solves: the AMG hierarchy is
  refreshed on the new coefficients (`resetup`) and rebuilt in full every
  `amgxSetupInterval` solves (default 10).
- A topology change (`fvMeshTopoChangers` refiner, mesh-to-mesh mapping)
  rebuilds the field's pattern and GPU handles. A 3D lid-driven cavity
  refined and unrefined five times solved its pressure and `pcorr` on AmgX
  throughout, through the same mesh changes as the GAMG run.
- **Parallel runs and cyclic patches.** Under `-parallel` every rank keeps its
  own rows with the columns in global cell numbering; processor, processorCyclic
  and cyclic faces are ordinary off-diagonal entries. The master rank gathers the
  rows, solves the whole system on its GPU and scatters the solution, so all
  ranks share one GPU and the assembly and momentum work is split over the cores.
  No MPI build of AmgX is needed: the gather uses OpenFOAM's own Pstream, so it
  runs with any MPI OpenFOAM runs with (MS-MPI on FoamWin).
  - On the same decomposition the answer is GAMG's: a 262k-cell laminar 3D cavity
    on 3 (scotch) and 4 ranks, the `channel395` mesh (cyclic in x and z, split by
    scotch and by planes, with processorCyclic patches) and a refining cavity
    through three mesh changes all match `GAMG` to 1e-12 at tight tolerances.
  - The gather and scatter cost about 2.5 ms per solve at 262k cells, 13 ms at
    885k on 8 ranks; the AmgX setup and solve are the rest.
  - cyclicAMI and non-conformal couplings, and rotational cyclics for a vector
    component, are refused by name.
- **Use it on large meshes.** Every GPU solve carries a fixed latency of many
  small kernel launches and synchronisations. On the Re 100 cylinder tutorial
  (5,388 cells), AmgX pressure gives the same drag as PCG (Cd to 1e-4 before
  shedding starts) but runs about 9x slower than PCG on one core. On a mesh that
  small the GPU has nothing to hide its latency behind; it pays off at hundreds of
  thousands of cells and up, as for the coupled solver.
- **The recipe follows the matrix.** A symmetric matrix (pressure, `pcorr`) is
  solved with PCG and L1-Jacobi smoothing, an asymmetric one (U, k, T, ...) with
  PBiCGStab and multicolour Gauss-Seidel. The log names the recipe once per field,
  for example `AmgX: p solved with PCG + JACOBI (symmetric matrix)`.
  `amgxSolver PBICGSTAB|PCG` and `amgxSmoother GS|DILU|JACOBI` override either
  part; `PCG` needs a symmetric matrix. On an RTX 4000 Ada, whose FP64 rate is
  1/64 of FP32, PCG + JACOBI took 40 ms per pressure solve on a 262k-cell transient
  cavity against 155 ms for PBiCGStab + GS, with about twice the iterations and the
  same answer. Before 2026-12-10 every matrix defaulted to PBiCGStab + GS; set
  `amgxSolver PBICGSTAB; amgxSmoother GS;` for the old behaviour.
- **Where the time goes.** `amgxTiming yes;` in a field's entry prints, every 20
  solves, the milliseconds per solve spent gathering, uploading, in setup, in the
  solve, scattering and in the host residual check.
- **Measured against GAMG (RTX 4000 Ada, transient laminar 3D cavity, PISO 2
  correctors, p relTol 0.05):**

  | Cells | Run | s per step |
  |---|---|---|
  | 262k | GAMG, 1 rank / 4 ranks | 0.41 / 0.15 |
  | 262k | AmgX default, 1 rank / 4 ranks | 0.67 / 0.47 |
  | 885k | GAMG, 1 rank / 8 ranks | 1.17 / 0.42 |
  | 885k | AmgX PCG + JACOBI, 1 rank / 8 ranks | 1.25 / 0.77 |

  Running in parallel removes the serial floor of the rest of the step, but on
  this card the GPU pressure solve (about 230 ms at 885k cells) is still slower
  than GAMG on 8 cores. A GPU with full-rate FP64, or a larger mesh, changes that
  balance; measure on yours with `amgxTiming`.

## Smoother, configuration and robustness

- `amgxSmoother GS` (the default since 2026-11-28 for the coupled system, and for asymmetric
  matrices under `solver AmgX;`) is multicolour Gauss-Seidel, relaxation 0.9,
  two pre- and post-sweeps. `amgxSmoother DILU` is the earlier multicolour DILU with one sweep.
  GS converged a stretched (aspect ratio ~10) micro-channel conjugate case on which DILU ran every
  linear solve to `maxLinearIter` and diverged (FoamWin #4). On the isotropic cases it costs 5-10 %:
  the 2.1M-cell duct took 52.3 s against 49.7 s, the 80k-cell conjugate duct 5.4 s against 5.0 s,
  with the same iteration counts. The same key sets the scalar (`solver AmgX;`) and conjugate solves
  (`conjugateSmoother` overrides it for the conjugate one).
- A strong implicit momentum source can go the other way. On the 2D porous-blockage tutorial
  (`porosityForce`, Darcy `D 200`, 2,048 cells) GS ran every coupled solve to `maxLinearIter` and
  diverged by the sixth outer iteration, while `amgxSmoother DILU` (32 outer iterations) or
  `pseudoTransient yes; pseudoCo 20;` with GS (31) converged to the Eigen `SparseLU` answer. A 185k-cell
  RANS wind case with a porous vegetation zone ran with GS and `pseudoTransient`.
- A closed domain, where the pressure level is pinned at one cell, is the same: on a laminar 3D
  lid-driven cavity GS stalled at `maxLinearIter` on some solves from 262k cells up and, run to run,
  sometimes diverged (at 262k and 1M cells), while DILU took 8-34 iterations a solve; `pseudoTransient`
  with GS did not help.
- **So the coupled solve falls back.** Unless `COUPLED` names `amgxSmoother` or an `amgxConfig`, a
  coupled solve that does not converge, or returns a non-finite solution, is repeated from the same
  starting point with the other smoother (GS -> DILU, or DILU -> GS), and the rest of the run uses it;
  the log says so once. On the 1M-cell cavity that run converged in 10 outer iterations (125 s) where
  GS alone took 12 with solves of up to 500 iterations (170 s), or diverged. `amgxFallback no` turns it
  off; naming `amgxSmoother` also does, as that is a deliberate choice. The conjugate and scalar
  (`solver AmgX;`) solves do not fall back.
- `amgxConfig "..."` replaces the whole built-in configuration (an AmgX config string, outer scope
  `main`), for the coupled system (in `COUPLED`) or a scalar equation (in its `solvers` entry):

  ```c++
  amgxConfig "config_version=2, exception_handling=1, main:convergence=RELATIVE_INI_CORE, main:norm=L2, main:monitor_residual=1, main:print_solve_stats=0, solver(main)=PBICGSTAB, main:preconditioner(amg)=AMG, amg:algorithm=AGGREGATION, amg:selector=SIZE_2, amg:smoother(sm)=MULTICOLOR_GS, sm:relaxation_factor=0.9, amg:presweeps=2, amg:postsweeps=2, amg:max_iters=1, amg:cycle=V, amg:max_levels=50, amg:coarse_solver=DENSE_LU_SOLVER, amg:dense_lu_num_rows=64, amg:min_coarse_rows=32";
  ```

- A non-finite solution from any AmgX solve stops the run at once with what to try, instead of
  failing later inside AmgX ("solver_resetup failed: Internal error").
- `amgxPrecision mixed` is refused: with AmgX 2.5 the mixed (dDFI) mode failed inside AmgX on every
  case tried (a floating-point exception in its convergence check for the block system, and
  "Configuration feature is not implemented" for scalar systems).
- Outer iterations: laminar ducts converge in 12-15, but cases with stretched cells, thin channels and
  tight `residualControl` (`T 1e-6`) have needed 50-80; the integral quantities (temperatures,
  pressure drop) stop changing well before the residual target. Monitor them, or loosen `T`.
- Mid-size meshes: at ~150k cells the host side (operators, assembly, and the conjugate energy system)
  costs more than the GPU solve, so a conjugate case there may run no faster than `foamMultiRun` on
  4 ranks. The GPU pays off from about a million cells.

## Measured (2026-11-27)

One NVIDIA RTX 4000 Ada (20 GB, 1/64-rate FP64) against an Intel i9-13900
(24 cores, dual-channel DDR5-5600), wall clock, each run alone. Public cases
only, generated by `tools/gpu-bench/`: a square duct 1 x 1 x 8 at Re 20, 64 x
64 x 512 = 2.1 M cells (isothermal, and heated with walls at 350 K, Pr 0.7),
and a conjugate duct (the same duct inside a 0.25-thick solid shell, k_s = 10
k_f, outer surface 350 K), 0.88 M fluid + 1.11 M solid cells.

Native Windows (FoamWin; CPU runs on 10 MS-MPI ranks, the GPU on one rank):

| Case | GPU (AmgX) | Best CPU solver | x | Stokes' default engine | x |
| --- | ---: | ---: | ---: | ---: | ---: |
| Duct, isothermal | **45.8 s** | 166.9 s (coupled, PETSc) | 3.6 | 904.3 s (`foamRun incompressibleFluid`, 810 its) | 19.7 |
| Duct, heated | **73.3 s** | 245.8 s (coupled, PETSc) | 3.4 | 1710.9 s (`foamRun fluid`, 1136 its) | 23.3 |
| Conjugate duct | **33.7 s** | - | - | 474.8 s (`foamMultiRun`, 713 its) | 14.1 |

Linux (WSL2), 10 OpenMPI ranks for the CPU:

| Case | GPU (AmgX) | Best CPU solver | x | Stokes' default engine | x |
| --- | ---: | ---: | ---: | ---: | ---: |
| Duct, isothermal | **55.8 s** | 179 s (coupled) | 3.2 | 998 s (`foamRun incompressibleFluid`, 826 its) | 17.9 |
| Duct, heated | **81.9 s** | 219 s (coupled) | 2.7 | - | - |
| Conjugate duct | **36.5 s** | - | - | 440 s (`foamMultiRun`, 714 its) | 12.1 |

"Best CPU solver" is coupledSimpleFoam itself with its tuned PETSc configuration (its
doc/BENCHMARKS.md 9.2); the conjugate case has no coupled CPU counterpart.

The answers are the CPU's: the heated duct's wall heat flux 76.70728 on every
coupled path, and its outlet temperature 349.9661 K against 349.9586 K from `foamRun fluid`; the isothermal pressure drop 13.167555 against 13.167557 (coupled CPU) and
13.2002 (segregated, its own discretisation); the conjugate interface
temperature 349.318155 K against foamMultiRun's 349.318089 K and the outlet
temperature within 0.005 K, on the same mesh. foamMultiRun's reference uses the
compressible `fluid` module at rho 1, Cp 1e5: with a small Cp its pressure-work
and kinetic-energy terms are worth kelvins and it is no longer a passive scalar.

Per outer iteration on the 2.1 M isothermal duct (Linux) about 4.5 s: the GPU
solve ~0.8 s, AMG resetup ~0.3 s, upload ~0.2 s, and the rest host-side
OpenFOAM assembly (operators ~0.7 s, triplets ~0.5 s) and residuals. The
conjugate case spends ~1.6 s per iteration assembling its energy system on the
host. Those are the next places to look.

The `timing:` line's `energy+rest` section holds the whole conjugate step, including
the temperature system's AmgX setup and Krylov solve on the GPU, so read it with the
`conjugate timing:` line, which splits it into pattern, assembly, scatter, residuals,
distribution (host) and setup / Krylov (GPU). On the 2 M-cell conjugate duct (16
threads) the host part is now 0.24 s per iteration (was 0.32 s; scatter 0.045 -> 0.001 s)
with the matrix unchanged bit for bit: the values go straight into the CSR array, the
solids' constant Laplacian coefficients are kept (only the non-orthogonal correction
and the boundary coefficients are recomputed; `CONJUGATE_CHECK=1` compares them with a
full rebuild), and the fluid's segregated temperature operator is no longer built and
discarded. On a GPU with slow FP64 the setup and Krylov parts dominate: try
`conjugateRelTol 1e-3`, which reached the same answer (6e-9 relative) in the same
number of outer iterations on that duct.

## External RANS: wind around buildings (2026-12-05)

On OpenFOAM's `windAroundBuildings` tutorial with a porous vegetation zone (185k
cells, `kEpsilon`; FoamWin #6), a run with `pseudoCo 50` and AmgX's default tolerance
took 0.975 s per outer iteration and stalled at `Ux` 5e-2, where `foamRun` takes 0.323 s
per iteration and levels off at 2.5e-3. Two settings fix it: `pseudoCo 5` (the stall
level follows `pseudoCo`, on PETSc as well, so it is the outer loop and not the GPU) and
`relTolReduction 0.1`. The run then takes 0.509 s per iteration and reaches the
case's plateau (`Ux` 2.6e-3, `k` 3.5e-3; the wake never settles, for any steady solver)
in about 51 s against `foamRun`'s 81 s. The full recipe and tables are in
[USAGE.md section 4.8](USAGE.md#48-external-rans-on-the-gpu-wind-around-buildings).

Of the 0.509 s, the GPU's setup, upload and solve are about 0.11 s; OpenFOAM's serial
momentum operator and `kEpsilon` update are 0.25 s, as in `foamRun`. The host-side
coupled work was cut from 0.13 to 0.08 s per iteration with the matrix bit for bit
unchanged: the cell and internal-face assembly loops fill their triplets in parallel at
precomputed positions, and a serial run's residuals skip the off-rank column scan and
read the matrix once for both of their products.

## Building

Linux: build AmgX (`cmake -DCMAKE_CUDA_ARCHITECTURES=<sm> -DCMAKE_NO_MPI=True`,
target `amgxsh`, install), then `AMGX_DIR=<prefix> wmake` here.

FoamWin: build `amgxsh.dll` natively with MSVC (Visual Studio Build Tools) and
the CUDA toolkit (same CMake options, Visual Studio generator), then
`AMGX_WINDOWS_BUILD=<folder with amgxsh.dll and amgxsh.lib> tools/build-foamwin-amgx.sh`
in the FoamWin cross-build environment. It installs
`bin/amgx/coupledSimpleFoam.exe` beside `amgxsh.dll`. AmgX's interface is plain
C, which is what lets the MinGW-built solver call the MSVC-built library. At
run time the CUDA toolkit's `bin` (cuBLAS, cuSPARSE, cuSOLVER) must be on PATH,
or those redistributable DLLs placed beside the executable.

## Limits

- One rank, one GPU. A parallel run uses PETSc.
- After a run, `cyclic flux check` lines report, per cyclic pair, the net flux and the largest
  |phi + phi_nbr|; it must be round-off, or mass (and heat) leaks across the pair.
- Conjugate interfaces must be conformal (every face matched by centre).
- Cyclic patches inside a region are coupled in the conjugate temperature system, as in the
  p-U system (conformal cyclic only; cyclicAMI and other coupled types stop the run with an
  error). Conjugate mode with AmgX runs on one rank; with `conjugateSolver PETSc` it also runs
  under `-parallel`.
- The conjugate energy is a passive scalar: constant properties, no buoyancy,
  no radiation, no volumetric sources yet.
- `amgxReuse none` (keep the hierarchy untouched between rebuilds) does not
  converge: AmgX keeps its own reordered copy of the operator, so the
  coefficients must be refreshed with a resetup.
