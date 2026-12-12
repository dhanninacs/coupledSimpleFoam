# coupledSimpleFoam on CPU clusters: research and baseline

Phase 4 of the [FoamWin roadmap](https://github.com/dhanninacs/foamWin/blob/main/ROADMAP.md) aims to make
coupledSimpleFoam the fast choice on CPU workstations and clusters for plain, heat-transfer (CHT) and
multi-region cases. This document records two things: what other OpenFOAM lines and the literature do,
and where coupledSimpleFoam stands today (step 4.1), so that every later step has something to beat.

## 1. What others do

| Where | Pressure-velocity coupling | CHT / multi-region coupling | Linear solver | What it tells us |
| --- | --- | --- | --- | --- |
| **OpenFOAM Foundation v14** (`foamRun`, `foamMultiRun`) | Segregated SIMPLE/PIMPLE | Partitioned. Each region's solver module runs in turn inside one PIMPLE outer loop, and the interface goes through the `coupledTemperature` boundary condition (`applications/solvers/foamMultiRun/foamMultiRun.C`). | GAMG, PCG/PBiCGStab, per field | Our reference. Partitioned coupling needs many outer iterations, because the interface heat balance closes only at convergence. On the smoke case: `foamMultiRun` 55 iterations, coupledSimpleFoam's conjugate mode 13. |
| **OpenFOAM ESI v2112+** | Segregated. External solvers through PETSc4FOAM (PETSc/hypre) and amgx4Foam, plus the Ginkgo layer OGL from the exaFOAM project. | `useImplicit true;` on `cyclic`/`cyclicAMI`/`cyclicACMI`/`mapped` patches turns coupled faces into virtual internal faces, so one temperature matrix spans the solid and fluid regions (tutorial `chtMultiRegionSimpleFoam/cpuCabinet`). Release notes say it converges more easily, without speed-up figures. In parallel, AMI/ACMI pairs must stay on one processor, and GAMG needs `agglomerator assembledFaceAreaPair`. | Same, plus the external libraries | Monolithic temperature across regions is the direction ESI took too. Its parallel limits (the patch pair kept on one rank, agglomeration caveats) are the ones 4.5 must avoid by design. |
| **foam-extend 4.1** (`pUCoupledFoam`, Uroic & Jasak) | Block-coupled p-U | A monolithic CHT solver (the basis Tandis et al. extended) | Block AMG with block-SAMG coarsening and ILUC0 smoothers | The closest relative. Release notes say about 3x faster and 3x the memory on its tutorial; user reports say a coupled iteration can cost more than PISO's. Purpose-built block AMG is what made it work. |
| **Mangani, Buchmayr, Darwish** (fully coupled OpenFOAM solver, 2014 onward) | Block-coupled p-U, Rhie-Chow, k-omega SST, MRF and multi-block | Implicit across mesh-block interfaces | Block-coupled AMG of their own (PETSc in the 2010 prototype) | Same algorithm family as coupledSimpleFoam. They also needed a purpose-built block AMG. |
| **Oliani et al. 2024** (ICSFoam + AmgX, arXiv:2403.07882) | Coupled, density- and pressure-based | - | CPU: GMRES with LU-SGS. GPU: AmgX through `amgxCoupled4Foam`. | On the CPU about 80% of a coupled iteration is the linear solve. Offloading it gave more than 4x overall on the NASA CRM. The linear solver is the lever, as for us. |
| **Tandis, Cardiff, Ashrafizadeh 2025** (OpenFOAM Journal 5, 38-58) | - | Compares OpenFOAM's partitioned CHT solvers with a monolithic one (foam-extend 4.0, extended to many regions) | - | Monolithic beats partitioned, "particularly" with more than two regions. This supports one energy system for all regions (4.5, 4.6). |
| **Brogi et al. 2022** (arXiv:2209.06105) | - | - | OpenFOAM's mixed-precision (SPDP) mode: single precision outside the linear solvers | On CPUs single precision is worth up to 2x where memory-bound (1.9x on the cavity), and 1.1-1.4x overall in mixed mode. The answer matches double precision when the linear algebra stays in double. This supports an FP32 multigrid cycle inside an FP64 Krylov solve (4.3). |
| **exaFOAM** (EU HPC project, 2021-2024) | - | - | Improved I/O, PETSc/Ginkgo layers, load balancing | OpenFOAM ran on 500,000 cores of HLRS Hawk, and memory bandwidth decided strong scaling. The node-count lever only pays if communication stays small. |

Three conclusions shape the plan:

1. **Every successful coupled CPU solver has its own block AMG.** foam-extend, Mangani et al.
   and the hypre systems-AMG experiment in [BENCHMARKS.md](BENCHMARKS.md) 9.3 all point to
   one design: block-aware coarsening, block smoothers, and a Galerkin coarse operator.
   gpuSimpleFoam's gpuAMG is already that design on the GPU, 5-10x faster than block AmgX
   there, so step 4.3 is a port, not a research project.
2. **Monolithic multi-region coupling is the consensus.** ESI added implicit coupled patches,
   and the CHT literature finds monolithic best with more than two regions. coupledSimpleFoam's
   conjugate mode is already monolithic, but serial. Making it parallel (4.5) is the
   largest gap: a CHT case can't use more than one core today.
3. **Memory bandwidth, not flops, limits the CPU.** Single-precision multigrid cycles and fewer
   matrix passes are the levers, more than extra cores.

## 2. Baseline (step 4.1)

Measured with [tools/cpu-bench/bench_cpu.sh](../tools/cpu-bench/bench_cpu.sh) on public,
generated cases (no user geometry). Raw rows, timing sections and the machine description are in
[tools/cpu-bench/results/2026-12-i9-13900](../tools/cpu-bench/results/2026-12-i9-13900).

**Machine:** one i9-13900 (24 cores visible to WSL2, Ubuntu 24.04, OpenFOAM 14, PETSc 3.19.6),
MPI ranks bound to cores, `OMP_NUM_THREADS=1`. Another 8-rank job shared the machine for the whole
run (load 8-12), so the 8-rank rows are pessimistic for both solvers. All runs went to their
`residualControl` targets; wall time includes start-up.

**Cases:**

- **cavity:** lid-driven cube, 80^3 = 512,000 cells, laminar. coupledSimpleFoam uses its tuned
  pseudo-transient PETSc recipe (flexible BiCGStab with a Schur fieldsplit and BoomerAMG on p).
- **duct-energy:** heated laminar duct, 512,000 cells, energy on. Reference `foamRun -solver fluid`.
- **cht:** fluid channel (262,144 cells) over a solid slab (327,680 cells). Reference
  `foamMultiRun`; coupledSimpleFoam runs its monolithic conjugate mode.

| Case | Solver | 1 rank | 4 ranks | 8 ranks | Outer iterations |
| --- | --- | ---: | ---: | ---: | ---: |
| cavity | coupledSimpleFoam | 1997 s | 901 s | 688 s | 98-100 |
| cavity | `foamRun` | **1661 s** | **821 s** | **631 s** | 1242-1251 |
| duct-energy | coupledSimpleFoam | **178 s** | **76 s** | **62 s** | 11 |
| duct-energy | `foamRun -solver fluid` | 1189 s | 437 s | 328 s | 481-485 |
| cht | coupledSimpleFoam, conjugate | 1166 s | refused | refused | 11 |
| cht | `foamMultiRun` | **475 s** | **165 s** | **118 s** | 344-346 |

Where a coupled iteration's time goes (from `timing yes;`, seconds per outer iteration):

| Case, ranks | Total | p-U linear solve | Energy solve and rest | Assembly + operators + residuals |
| --- | ---: | ---: | ---: | ---: |
| cavity, 1 | 20.2 | 19.2 (95%) | - | 1.2 |
| cavity, 8 | 7.0 | 6.7 (95%) | - | 0.4 |
| duct-energy, 1 | 16.2 | 9.0 (56%) | 5.9 (36%) | 1.2 |
| duct-energy, 8 | 5.6 | 3.2 (57%) | 1.9 (35%) | 0.4 |
| cht, 1 | 106 | 3.0 (3%) | **104 (98%)** | 0.6 |

What the numbers say:

1. **Where the coupled method fits, it already wins:** 5-7x faster than `foamRun` on the heated
   duct at every rank count, because it needs 11 outer iterations instead of about 480. On the
   closed cavity it is 1.1-1.2x *slower* than `foamRun`: 100 coupled iterations at 7-20 s each
   do not beat 1250 segregated ones at 0.5-1.3 s.
2. **The linear solve is almost all of the time.** Assembly, operators and residuals are 5-8% of
   an iteration. Step 4.2 (faster assembly) is therefore worth little until the solves are faster;
   it moves down the list.
3. **Strong scaling is weak.** 1 to 8 ranks gives 2.9x for coupledSimpleFoam on both cavity and duct,
   against 3.6-4.0x for the segregated solvers. The p-U solve itself scales 2.9x: the fieldsplit/
   BoomerAMG setup and its global reductions, not assembly, cap it.
4. **The cavity needs ~100 outer iterations** with the tuned pseudo-transient recipe, against 11 on
   the duct. The recipe was tuned on a through-flow duct; a closed recirculating flow wants a
   different pseudo-time step. That is what step 4.4 (defaults chosen from the case) has to fix.
5. **The conjugate mode is the largest gap.** Its temperature system goes to Eigen's serial
   BiCGStab with ILUT: 104 s of every 106 s iteration, and it refuses to run on more than one rank.
   `foamMultiRun` is 2.5x faster on one core and 10x faster on eight, despite needing 31x the
   outer iterations. The coupled method's iteration advantage is being thrown away in one solve.

## 3. The plan, refined

The research and the baseline reorder the steps in the roadmap. New order, with what "done" means:

| Order | Step | Why now | Done when |
| --- | --- | --- | --- |
| 1 | **4.5a Conjugate temperature through PETSc** (done, section 4) (BoomerAMG-preconditioned CG/BiCGStab), serial first | 98% of a conjugate iteration is the Eigen ILUT solve; PETSc is already a dependency | cht case: conjugate mode faster than `foamMultiRun` on one core, same answer to 1e-8 |
| 2 | **4.5b Parallel conjugate assembly** (done, section 4) | The same solve then runs on N ranks; no patch pair has to stay on one processor (the ESI limit) | cht on 8 ranks faster than `foamMultiRun` on 8 |
| 3 | **4.4 Case-aware defaults** (done, section 4) | The cavity's 100 outer iterations; one recipe does not fit closed and through-flow cases | cavity converges in under 30 outer iterations with no hand tuning |
| 4 | **4.3 CPU block AMG** (done, section 4) (port of gpuAMG, FP32 cycle inside FP64 Krylov) | 56-95% of every iteration is the p-U solve, and its scaling is the cap | p-U solve 2x faster than the fieldsplit recipe on 1 and 8 ranks |
| 5 | **4.6 Multi-region** (done, section 4), reading `foamMultiRun`'s layout | Builds on 4.5; monolithic is the consensus beyond two regions | a 3-region public case runs unchanged from `foamMultiRun`'s files |
| 6 | **4.2 Assembly**, MPI + OpenMP (done, section 4; the 3% target not met) | Only 5-8% today; worth it once the solves shrink | assembly under 3% of an iteration |
| 7 | **4.7 Small cases** (done, section 4), **4.8 cluster recipes** (done, [CLUSTER.md](CLUSTER.md)) and a multi-node scaling run (not done) | Needs a cluster; the single-node baseline above is the reference | 1-4 node table in this file |

Every step re-runs `bench_cpu.sh` and adds its rows here, so each claim stays measured.

## 4. Results by step

### 4.3 CPU block AMG

`preconditioner blockAMG` (`src/coupledSimpleFoam/blockAmg.H`, described in
[USAGE.md 3.8](USAGE.md#38-the-blockamg-preconditioner)) ports gpuSimpleFoam's
block solver to the CPU as a PETSc shell preconditioner inside FGMRES, and is now
the PETSc default unless a case gives `petscOptions`. The same case files with
and without `petscOptions` on an idle i9-13900:

| Case | Ranks | p-U solve, fieldsplit | p-U solve, blockAMG | Wall, fieldsplit | Wall, blockAMG |
| --- | --- | --- | --- | --- | --- |
| 512k-cell lid-driven cube | 1 | 138.0 s | **75.3 s** (1.83x) | 160.1 s | **98.1 s** |
| 512k-cell lid-driven cube | 8 | 72.8 s | **42.5 s** (1.71x) | 84.6 s | **55.4 s** |
| 512k-cell heated duct | 1 | 32.9 s | **24.8 s** (1.33x) | 69.1 s | **64.8 s** |
| 512k-cell heated duct | 8 | 18.4 s | **13.3 s** (1.38x) | 33.6 s | **30.6 s** |

With a minimal `COUPLED` dictionary the cube now takes 42.7 s on 8 ranks
(5.1x `foamRun`'s 219.3 s; 62.3 s with the 4.4 defaults) and 81.5 s on one.

The target, a p-U solve 2x faster than the fieldsplit recipe on 1 and 8 ranks,
is **not fully met**: 1.71-1.83x on the cube and 1.33-1.38x on the duct. What
the time is spent on, from `-log_view` and per-level timers:

- **The cycle is memory-bound.** The finest level's four matrix passes ran at
  about 11.5 GB/s on one core, close to what one core draws. Storing the
  off-diagonal blocks as 10 floats instead of 16 (no block couples velocity
  components on any case tried) took 25% off each application. On 8 ranks the
  same application costs three times as much, because the ranks share the
  memory bus.
- **Block Jacobi across ranks** alone quadrupled the iterations on 8 ranks (481
  to 1979). A global coarse correction built from every rank's coarsest level,
  applied multiplicatively with `R A` held by columns (no halo exchange),
  brought it back to about 800, and to 866 with aggregates of 8, which are
  cheaper per iteration.
- **What remains outside the preconditioner** is PETSc's own double-precision
  `MatMult` (AIJ, about 11 ms per product per rank at 64k cells) and the FGMRES
  orthogonalisation: about a third of the solve. A 4x4 block matrix (BAIJ) was
  slower, because AIJ stores only each block's non-zeros.
- **On the duct the temperature solve**, BoomerAMG and unchanged, is now about
  half of the run, which is why the whole-run gain there is small.

Measured and not kept: two smoothing sweeps (40% more per application for
under 10% fewer iterations), aggregates of 4 or 16 (8 was fastest), a K-cycle
on only the first one or two coarse levels, an additive coarse correction,
BAIJ for the Krylov matrix, and flexible BiCGStab instead of FGMRES.

Correctness: every serial tutorial is unchanged (they solve with `SparseLU`);
on 4 ranks stripChannel, finnedDuct and stripChannelRAS take the same outer
iterations as with fieldsplit and their pressure drops moved by under 3e-6
relative, the new values now being the tutorials' parallel references;
sheared ducts up to 80 degrees non-orthogonality converge in the same or fewer
outer iterations, 1.4-1.8x faster.

Not covered: the dense global coarse system, factored on every rank, limits
the parallel path to about 64 ranks. A distributed coarse solve is still to
do; it needs the multi-node run of step 4.8 to measure (section 4.8). (This
note also said FoamWin's Windows build has no PETSc: its `bin/msmpi` build has
PETSc and hypre over MS-MPI; see [CLUSTER.md](CLUSTER.md) section 2.4.)

### 4.4 Case-aware defaults

`COUPLED` entries a case leaves out are now chosen from the case (USAGE 2.7): PETSc above 20,000
cells or in parallel (lowered in 4.7 to 1,000 cells in 2D and 500 in 3D), and on an iterative backend pseudo-time damping at `pseudoCo 10`, the
adaptive inner tolerance and preconditioner reuse every 8 outer iterations. The default
`petscOptions` became the tuned large-case string (USAGE 2.4). Measured on an idle i9-13900 with
a `COUPLED` dictionary holding only `nOuterIterations`, the pressure reference and
`residualControl`, 8 ranks:

| Case | `foamRun` | Earlier hand-tuned recipe | Defaults |
| --- | ---: | ---: | ---: |
| cavity, 512k | 219.3 s (1252 iterations) | 264.0 s (99 outer) | **62.3 s** (68 outer) |
| duct-energy, 512k | 113.1 s (484 iterations) | **20.9 s** (11 outer) | 32.5 s (26 outer) |

On one rank the cavity takes 117.5 s with the defaults, and the duct 66.1 s (47.1 s with the
recipe). The baseline in section 2 put the coupled cavity slower than `foamRun`; it is now 3.5x
faster, as is the duct.

What was found on the way:

- **The cavity was limited by damping, not by the linear solve.** On a 64k-cell cube the outer
  iteration stalls with no pseudo-time damping and at `pseudoCo` 70 and above; it takes 171
  outer iterations at 50, 86 at 30, 65 at 20, 55 at 10 and 64 at 5. The duct barely cares (11 at
  50, 13 at 10, 20 at 5). `10` is the default.
- **Pseudo-time damping changed the answer.** `V/dtau` was in the Rhie-Chow coefficient, so the
  converged pressure drop depended on `pseudoCo` (stripChannel 0.79304 against 0.79285, unmoved
  by tighter residuals). It is now left out of `D_f`; stripChannel, finnedDuct and heatedDuct on
  PETSc match their direct-solve references to 4e-6, 3e-7 and 1e-7.
- **The default PETSc options were the larger cost.** With damping fixed, the earlier default
  (`full`, `selfp`, FGMRES, BoomerAMG defaults) took 99 s on the 64k cube against 9.0 s for the
  tuned string, and 14.7 s against 3.6 s on the 64k duct. On sheared ducts it takes the same
  outer count at 51° and 72° non-orthogonality (2-4x faster) and more at 80° (450 against 259,
  the same wall time).
- **Tried and dropped:** a pseudo-time step that grows as the residual falls (switched evolution
  relaxation, with or without backing off when the residual rises) took the 64k cube from 53 to
  75-119 outer iterations for at most one fewer on the duct; a partial Newton linearisation of
  convection (a 3x3 `V grad(U)^T` block per cell) made the velocity block too hard for the
  block-Jacobi ILU in the fieldsplit and the run diverged.

The target was under 30 outer iterations on the cavity; it takes 67. With Picard linearisation
the damping it needs sets that count, so the remaining lever is the cost of each iteration, which
is step 4.3. The duct runs about 1.5x slower than its hand-tuned recipe, which used less damping
(`pseudoCo 50`); USAGE 2.7 says so.

### 4.5a Conjugate temperature through PETSc

`conjugateSolver PETSc` (now the default when PETSc is built in) solves the combined fluid-solid
temperature system with right-preconditioned BiCGStab and hypre BoomerAMG (HMIS coarsening,
ext+i interpolation), a fresh hierarchy every outer iteration. Options prefixed `-conj_` in
`petscOptions` override any default. Still one rank.

cht case, one core pinned (`taskset -c 0`), same build:

| conjugateSolver | Wall | Outer iterations | Temperature solve per iteration |
| --- | ---: | ---: | ---: |
| Eigen (BiCGStab + ILUT) | 845 s | 11 | about 75 s |
| **PETSc (BiCGStab + BoomerAMG)** | **67 s** | 11 | 1.8 s (1.0 s AMG setup, 0.8 s Krylov) |

13x faster, and now 7x faster than `foamMultiRun` on one core (475 s). U and p are identical and
T agrees to 1.7e-9 of its range (the solve tolerance is 1e-9). The `cyclicConjugate` tutorial
passes with Eigen, PETSc and the default alike (cyclic T mismatch 5.7e-14). The temperature
solve is now a third of an iteration rather than 98%; `foamMultiRun` on 8 ranks (118 s) is still
faster than this one core, which is what 4.5b (parallel assembly) is for.

### 4.5b The conjugate mode under -parallel

With `conjugateSolver PETSc` the conjugate mode now runs under `-parallel`. Each region is
decomposed on its own (`decomposePar -region fluid`, `-region solid`); rows are numbered rank by
rank, processor and processorCyclic patches couple to the neighbour rank's cells like a cyclic,
and interface face pairs are matched by face centre over all ranks, so the two sides of a pair may
sit on different ranks (no "keep the patch pair on one processor" rule, as ESI's `useImplicit`
needs). The system is a PETSc MPIAIJ matrix, solved by the same BiCGStab + BoomerAMG.

cht case. The idle rows ran with nothing else on the machine; the loaded rows ran while another
8-rank `foamMultiRun` job used 8 cores, for both solvers alike
([results](../tools/cpu-bench/results/2026-12-i9-13900-idle/results.csv)):

| Ranks | coupledSimpleFoam conjugate | `foamMultiRun` | Speed-up |
| --- | ---: | ---: | ---: |
| 1, idle | **27.6 s** (11 iterations) | 195.8 s (344) | 7.1x |
| 4, idle | **12.4 s** (11) | - | - |
| 8, idle | **11.8 s** (11) | - | - |
| 4, loaded | 32.0 s (11) | 153.0 s (345) | 4.8x |
| 8, loaded | 27.7 s (12) | 115.5 s (346) | 4.2x |

Against the serial run, the 4- and 8-rank fields agree to 3e-8 (T) and 8e-7 (U) of their ranges:
the parallel p-U solve (block-Jacobi instead of ILU in the fieldsplit) converges to the same
tolerance along a different path. The `cyclicConjugate` tutorial on 3 ranks matches 1 rank to
4e-10. The temperature solve is 0.25 s of a 1.1 s iteration at 4 ranks, so the p-U solve (4.3)
is again the lever.

On this machine the coupled method's conjugate mode is now 4-7x faster than `foamMultiRun` at
every rank count measured; before step 4.5 it was 2.5x slower on one core and could not run on more.

### 4.6 `foamMultiRun` cases, unchanged

With no `-region`, a `controlDict` with `regionSolvers` now selects the conjugate mode:

- one or more `fluid` regions and any number of `solid` ones;
- the fluid from its `thermoType` (`rhoConst` and `const` transport: rho, Cp, mu, Pr);
- `p_rgh` in place of `p`;
- `coupledTemperature` interfaces between any two regions, so a solid-solid interface joins the
  same temperature system;
- `heatSource` fvModels in the solids, as right-hand-side terms;
- `div(phi,h)` as the temperature convection scheme.

It writes `p_rgh`, `p` and `T` as `foamMultiRun` does. `doc/USAGE.md` section 9.8 has the
mapping.

Case: OpenFOAM 14's own `multiRegion/CHT/heatedDuct`, meshed by its `Allrun` and not changed.
It has 124,800 cells: 40,560 water, 67,440 aluminium and 16,800 heater with 525 W, and one
fluid-solid and one solid-solid interface. It is the new
[`foamMultiRunHeatedDuct`](../tutorials/foamMultiRunHeatedDuct/) tutorial.

The reference is `foamMultiRun` in steady mode (`steadyState` in every region, the relaxation of
OpenFOAM's steady `shellAndTubeHeatExchanger` tutorial: `p_rgh` 0.7, U 0.3, h 0.7), timed to the
first write within 0.1 K of its own final state. The tutorial's transient settings (Co 1) never
settle: after 600 s of simulated time T was still 100 K off and U oscillating. i9-13900, idle:

| Ranks | coupledSimpleFoam | `foamMultiRun`, steady | Speed-up |
| --- | ---: | ---: | ---: |
| 1 | **6.4 s** (15 iterations) | 100.1 s (2300) | 15.6x |
| 4 | **2.9 s** (15) | - | - |
| 8 | **2.6 s** (15) | 25.9 s (2300) | 10.0x |

How close the answers are, against `foamMultiRun`'s transient run converged to a steady state
(tight time steps, t = 300 and 450 s identical to 1e-9):

- the solid temperatures agree to 0.05 K (means 0.02 K apart) over a 113 K range;
- the fluid temperature agrees to 0.3 K maximum and 0.04 K rms;
- U agrees to 0.2% rms.

The largest U difference, 1%, is in the first cells at the velocity inlet, where `foamMultiRun`'s
`fixedFluxPressure` and this solver's zero-gradient p differ. `foamMultiRun`'s own steady mode
lands further from its transient answer: 0.7 K and 2.7% in U.

The heat crossing into the fluid equals the heater's 525 W to 4e-7, and the 4-rank run gives
the same heat balance digit for digit.

#### Several fluid regions

With constant properties and no buoyancy the flow does not depend on T, so the fluids are solved
one after another, each to its own `residualControl`, and then the temperature of every region
is solved as one system. This is exact for these cases, not a partitioned approximation: no
fluid's flow depends on another's except through T, and T is solved monolithically.

Case: OpenFOAM 14's own `multiRegion/CHT/shellAndTubeHeatExchanger`, meshed by its `Allmesh` and
not changed: 1,132,924 cells, `shell` 554,456, `tube` 343,124 and `solid` 235,344, kEpsilon in
both fluids, `flowRateInletVelocity` inlets, `pressureInletOutletVelocity` outlets, 85,968 faces
on the shell-solid interface, 65 degrees maximum non-orthogonality. The tutorial decomposes the
mesh before it splits the regions, which leaves one rank with 141,569 tube cells and another
with none, so both solvers ran on each region decomposed on its own (`decomposePar -allRegions`,
scotch, 8 ranks). The machine was shared with another 8-rank job throughout, for both solvers
alike, so the times compare with each other only:

| | coupledSimpleFoam | `foamMultiRun`, steady |
| --- | --- | --- |
| Iterations | shell 208, tube 355, then 9 temperature solves | 1000: still 44 K from its own steady state; 500 more and still moving 2.4 K per 100 |
| Wall time, 8 ranks | **1109 s**, converged | 1550 s for 1000, 2464 s for 1500 (not settled) |

The AmgX build on one GPU (RTX 4000 Ada, serial) takes the same path: shell 208, tube 353, 9
temperature solves, 10,625.6 W, with temperatures within 0.08 K of the 8-rank PETSc run (1830 s,
on a machine shared with another job). gpuSimpleFoam's GPU-resident coupled mode runs the case
unchanged as well (see its README).

Against `foamMultiRun` restarted from this solver's answer and run 500 iterations further (it
moves away from it, so the two steady states differ):

- the heat exchanged agrees to 0.12%: 10,626 W shell to solid to tube here, 10,638 W there
  (OpenFOAM's `wallHeatFlux` on both sides);
- mean temperatures agree to 0.5 K in the shell, 0.01 K in the tube and 0.1 K in the solid;
  rms differences are 2.7 K, 0.24 K and 0.68 K;
- U agrees to 0.7% rms in both fluids.

The largest differences are local. In the shell, T differs by up to 41 K in nearly stagnant
pockets between baffles (|U| about 1 mm/s), where conduction and a very weak recirculation set
the temperature; 3% of shell cells differ by more than 5 K. U differs most in the inlet jet,
where the two solvers' recirculation turns opposite ways. Both point to a flow with more than
one near-steady state there rather than to a modelling difference: the thermal boundary
treatment (`alphat` = rho nut / Prt, `calculated`) is the same in both.

Two fixes came out of this case:

- **Stale preconditioner:** with `pcReuseInterval 8`, the shell's p-U solves diverged from the
  second outer iteration (5000 iterations, `KSP_DIVERGED_ITS`); `pcReuseInterval 1` converged in
  4. A solve that fails with a reused preconditioner is now repeated once with a fresh one, and
  a reused one is given at most 10x the iterations of the last fresh solve before that happens.
- **`phi` on disk:** a `foamMultiRun` fluid's `phi` is a mass flux. This solver wrote the volume
  flux, which `foamPostProcess -solver fluid` and a `foamMultiRun` restart reject. It now writes
  rho*phi, and never reads `phi` back in a `foamMultiRun` fluid.

Parallel runs of this solver are not bit-reproducible: `stripChannel` on 4 ranks takes 35 or 36
outer iterations and lands between 0.7928478 and 0.7928485, with and without this step. Serial
runs are bit-reproducible.

### 4.2 Cheaper iterations

Where an outer iteration goes now, measured with `timing yes` on the 512k-cell cavity (bare
`COUPLED`, PETSc and the CPU block AMG, 15 outer iterations, the last 13 averaged) and with
PETSc's `-log_view`:

| Part | 1 rank | 8 ranks |
| --- | ---: | ---: |
| OpenFOAM operators (`fvm::div`, `divDevSigma`, `grad(p)`, `Df`) | 0.62 s, 13% | 0.21 s, 12% |
| Our assembly | 0.25 s, 5% | 0.066 s, 4% |
| Residuals before the solve | 0.42 s, 9% | 0.17 s, 10% |
| The p-U solve, PETSc's matrix fill included | 3.5 s, 72% | 1.25 s, 73% |

Inside the solve, at 1 rank: PETSc's matrix fill from our entries (`MatSetValuesCOO`) 0.33 s, the
block AMG preconditioner 1.6 s, and the Krylov method's matrix-vector products 0.77 s. Most of what
the roadmap listed for 4.2 was already in place: the face loops are OpenMP-threaded, and PETSc
gets the pattern once (`MatSetPreallocationCOO`) and only values after that. Two changes paid:

- **Each cell's own block written once.** The pressure-gradient and continuity loops wrote the
  diagonal-block entries of both cells on every internal face, so each cell's own block came in
  six or more pieces. Those duplicates were 40% of the 51M entries on this mesh, and every
  consumer copied, sorted and summed them again: PETSc's matrix fill, the residual's row-ordered
  copy, and the block AMG's fill. The face loops now write only the neighbour blocks, and a
  threaded loop over cells sums each cell's own block over its faces and writes it once: 35M
  entries.
- **One pass for the parallel residual.** In parallel, the residual took two passes over the
  entries and a hash-table lookup for every entry pointing at another rank's cell, plus a scan of
  all entries for missing values. Off-rank columns are now numbered once, with the pattern, and
  the residual reads them from one array in the same single pass the serial run uses.

The same cavity, the old and new solver run one after the other twice, while an unrelated 8-rank
job shared the machine (seconds per outer iteration, mean of the two rounds):

| | 1 rank, before | after | 8 ranks, before | after |
| --- | ---: | ---: | ---: | ---: |
| Whole iteration | 4.87 | **4.58** (-6%) | 1.72 | **1.58** (-8%) |
| Residuals | 0.42 | 0.29 | 0.17 | 0.10 |
| Assembly | 0.25 | 0.22 | 0.066 | 0.056 |

Every tutorial gives the same outer iterations and the same printed results, serial and on 4
ranks. The 3% target is not met: assembly is still 5% at one rank. What is left there is writing
each entry's row and column again every iteration although the pattern never changes; freezing
the pattern after the first iteration would remove two of the three writes, for about 2% more.
PETSc's 4x4 block matrix format (`-mat_type baij`) was tried and rejected: its matrix fill took
38 s instead of 4.9 s over 15 iterations, and its products were slower too.

On the heated duct (512k cells, `solveEnergy yes`), 64% of each iteration is the temperature
solve. That is the benchmark case's own setting, `PBiCGStab` DILU to tolerance 1e-12 with
`relTol 0` (84-143 iterations each time), which `foamRun` pays as well. A steady run needs only
`relTol 0.01` to 0.1 there.

### 4.7 Small cases

The roadmap expected the crossover with SIMPLE near 300k cells and aimed for 100k. Measuring it
first found the main cause elsewhere: the case-aware defaults (4.4) chose the SparseLU direct
solver for every serial run up to 20,000 cells, and in 3-D its fill-in grows so fast that this
was the slowest choice by far above a few hundred cells. Lid-driven cavity, one core, to the same
tolerances:

| Cells | PETSc (defaults) | SparseLU |
| ---: | ---: | ---: |
| 216 (3-D) | 0.26 s | 0.37 s |
| 1,000 (3-D) | 0.53 s | 6.7 s |
| 4,096 (3-D) | 1.2 s | 535 s, not converged |
| 13,824 (3-D) | 5.5 s | 254 s for 3 outer iterations |
| 1,024 (2-D) | 0.33 s | 0.37 s |
| 2,025 (2-D) | 0.23 s | 0.47 s |

The direct solve now applies up to 1,000 cells in 2-D and 500 in 3-D, where it is still as fast
and gives the exact-solve answer. The shipped tutorials were all above that and ran 3-100x faster:
finnedDuct 232 s to 2.0 s, stripChannelRAS 46 s to 13 s, stripChannel 7.4 s to 1.9 s, heatedDuct
2.5 s to 0.9 s, cavity 1.2 s to 0.4 s, porousBlockage 1.2 s to 0.4 s. Their serial reference
values are now PETSc's; the iterative solve stops a few outer iterations from the direct one
(stripChannel 36 against 25) at the same `residualControl`, and the results differ in the 5th to
7th digit (the READMEs give both). The roadmap's other ideas (reusing the symbolic factorisation,
which SparseLU already did, and skipping the Schur split) were not needed.

The crossover, measured after the change: the lid-driven cavity (pressure pinned) and the kEpsilon
duct of `tools/gpu-bench`, one core each, a bare `COUPLED` dictionary against `foamRun` with the
case's SIMPLE settings, both run to the case's `residualControl`, on a machine shared with an
unrelated 8-rank job. gpuSimpleFoam (RTX 4000 Ada) for comparison, in its coupled mode (the same
`COUPLED` dictionary) and as SIMPLE (`COUPLED` removed). Wall time with start-up, outer
iterations in brackets:

| Case | Cells | coupledSimpleFoam | `foamRun` | gpuSimpleFoam coupled | gpuSimpleFoam SIMPLE |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cavity | 1,728 | 1.1 s (35) | **0.5 s** (83) | 1.2 s (37) | 1.6 s (85) |
| Cavity | 13,824 | 5.4 s (48) | 5.2 s (205) | 2.6 s (52) | **2.4 s** (210) |
| Cavity | 32,768 | 13.2 s (53) | 21.2 s (304) | **2.0 s** (54) | 3.8 s (307) |
| Cavity | 110,592 | 53.7 s (54) | 156.7 s (556) | **5.3 s** (58) | 8.2 s (557) |
| Cavity | 262,144 | 117.3 s (61) | 670.6 s (870) | **11.3 s** (62) | 19.4 s (871) |
| Duct, kEpsilon | 4,096 | 1.1 s (14) | **0.6 s** (55) | 1.0 s (13) | 1.4 s (52) |
| Duct, kEpsilon | 13,824 | 1.8 s (14) | 2.1 s (66) | **1.2 s** (12) | 1.5 s (66) |
| Duct, kEpsilon | 32,768 | 3.4 s (14) | 7.0 s (94) | **1.3 s** (12) | 2.2 s (94) |
| Duct, kEpsilon | 110,592 | 16.3 s (19) | 51.5 s (169) | **2.8 s** (14) | 3.8 s (169) |

- **The CPU crossover is now about 14k cells** on both cases, well below the 100k target: from
  there coupledSimpleFoam is faster than `foamRun` on one core, 3x at 110k cells and 5.7x on the
  262k cavity.
- Below it, `foamRun`'s cheap iterations win: a few thousand cells converge in under a second
  either way.
- On the GPU the coupled mode is faster than SIMPLE from 32k cells and about 2x faster than
  coupledSimpleFoam on one core even at 13,824 cells; below that, start-up (about 0.5 s) and each
  solve's fixed cost dominate.

### 4.8 Cluster recipes

[CLUSTER.md](CLUSTER.md) covers building PETSc with hypre (Ubuntu packages, Spack), matching the
MPI of OpenFOAM, PETSc and the launcher, a SLURM job script (`tools/hpc/coupledSimpleFoam.slurm`),
rank and thread placement, and FoamWin's MS-MPI build. A CI workflow builds against the
Foundation's package and runs cavity serially and stripChannel on 4 MPI ranks on every pull
request.

**The OpenMP thread default.** With `OMP_NUM_THREADS` unset, every rank used to start a thread
per hardware thread of the node. stripChannel's `Allrun-parallel` on 4 ranks took 414.1 s,
against 3.0 s with `OMP_NUM_THREADS=1`, with an unrelated 8-rank job on the machine. Each rank
now takes its share of the node's processors (all of its own if the launcher bound it to
several), at most one per 10,000 cells; the same run takes 2.7 s, with the same 36 iterations
and pressure drop. A set `OMP_NUM_THREADS` is used as given.

**Not done: the multi-node run.** The 1-4 node table of the 2.15M-cell duct needs a cluster;
CLUSTER.md section 6 gives the commands. Until then the scaling past one node, the MPI
interconnect's effect, and the ~64-rank limit of the dense coarse solve are unmeasured.
