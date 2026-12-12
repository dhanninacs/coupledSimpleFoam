# cylinderTurek: vortex shedding behind a cylinder (Schäfer–Turek 2D-2)

The laminar benchmark of Schäfer & Turek (1996), test case 2D-2, run with the transient coupled
p-U solver. It's a channel of 2.2 × 0.41 m with a cylinder of diameter 0.1 m at (0.2, 0.2) and a
parabolic inlet with a mean of 1 m/s (peak 1.5 m/s). With ν = 1e-3 m²/s, Re = 100 on the
diameter, and the wake sheds vortices periodically.

| File | What it does |
|---|---|
| `makeMesh.py` | Writes `system/blockMeshDict`: an O-grid of four blocks around the cylinder and eight blocks for the rest of the channel, 24,520 cells. `makeMesh.py 2` gives about four times the cells. |
| `setInlet.py` | Puts the parabolic profile into `0/U` at the inlet's face centres, read from `constant/polyMesh`. |
| `benchmark.py` | Reads `postProcessing/forceCoeffs` and reports Cd max, Cl max and the Strouhal number over t ≥ 5 s against the benchmark's ranges. |

## Run

```sh
./Allrun     # serial, about 12-25 minutes
./Allclean
```

`system/fvSolution` carries both solvers' settings:
- coupledSimpleFoam reads `COUPLED { transient yes; nOuterCorrectors 3; }`;
- `foamRun -solver incompressibleFluid` reads `PIMPLE`.

The shipped Δt of 0.005 s gives a Courant number of about 5 next to the cylinder, which only the
coupled solver takes. For a `foamRun` reference, set `deltaT 0.001`.

## Results

i9-13900, serial, with an unrelated 8-rank job on the machine (wall times are only a rough
comparison). Periodic window t ≥ 5 s:

| Run | Δt | Steps | Wall time | Cd max | Cl max | St |
|---|---:|---:|---:|---:|---:|---:|
| coupledSimpleFoam, 3 correctors | 0.005 s | 1,600 | 743 s | 3.211 | 0.978 | 0.2977 |
| coupledSimpleFoam, 2 correctors | 0.002 s | 4,000 | 811 s | 3.213 | 0.984 | 0.2986 |
| coupledSimpleFoam, 2 correctors | 0.001 s | 8,000 | 1008 s | 3.211 | 0.977 | 0.2987 |
| `foamRun` PISO, 2 pressure correctors | 0.001 s | 8,000 | 765 s | 3.245 | 1.101 | 0.2957 |
| Schäfer & Turek (1996) | | | | 3.22–3.24 | 0.99–1.01 | 0.295–0.305 |

- **Time step:** the coupled results barely change from Δt 0.001 to 0.005 s (St within 0.3%),
  so the large step costs no accuracy here.
- **Against the benchmark:** on this 24.5k-cell mesh the coupled drag and lift maxima are
  0.3% and 1.2% below the benchmark's ranges, and the Strouhal number is inside its range.
  `foamRun`'s lift maximum on the same mesh is 9% high. `Allrun` accepts values within 2% of
  the published ranges.
- **Cost:** the coupled step costs about five PISO steps on this mesh, so its advantage is
  the step size.

Reference: M. Schäfer and S. Turek, "Benchmark computations of laminar flow around a cylinder",
in *Flow Simulation with High-Performance Computers II*, Notes on Numerical Fluid Mechanics 52,
Vieweg, 1996, pp. 547–566.
