# Chemistry on the GPU

`src/gpuChemistry` is an OpenFOAM 14 chemistry model, `type gpu;`, that
integrates every cell's reactions at once on one NVIDIA GPU. It is a drop-in
for the `standard` model of `multicomponentFluid` (laminar, EDC or any
combustion model that asks the chemistry model for its rates): the solver, the
mechanism files and the case stay as they are.

It is separate from coupledSimpleFoam's own solver and from the AmgX backend
([GPU-AMGX.md](GPU-AMGX.md)); it is in this repository because it is built and
shipped the same way, into FoamWin's `bin/amgx`.

> **Experimental: its flame is not yet `seulex`'s.** On a 2-D H2/air counter-flow flame run from a
> cold start to steady state (0.5 s) it settles on a different flame (nearer the fuel, about a third
> less hydrogen in the domain). It is not the integrator: Rodas34 at relTol 0.1 is within 2e-3 of a
> relTol 1e-10 solution on that flame's cells and holds `seulex`'s steady flame, and runs of each model
> at relTol 0.1 and 1e-6 agree with each other but part from the other model's within the first 5 ms,
> while `gpuCompare` at relTol 1e-9 finds the same rates to 1e-6 per step. The cause is open; see
> **Diagnosis** below.

## What it does

Each cell is an adiabatic constant-pressure reactor in (Y, T), integrated over
the flow time step on its own GPU thread in double precision:

- **Integrator:** OpenFOAM's `rodas34` (L-stable, stiffly accurate, order 4
  with an embedded order 3; its coefficients and its step-size control) with
  error control on `absTol` and `relTol` from the `ode` dictionary. The
  Shampine-Reichelt pair (`ode23s`) stays behind bit 2 of `gpuchem_solve`'s
  flags; at relTol 0.1 it is about 15x less accurate at the same cost.
- **Jacobian:** analytic for the species columns (including the dependence of
  third-body and fall-off rates on the mixture's concentration), one finite
  difference for the temperature column.
- **Rates:** OpenFOAM's rules: concentrations floored at zero in the rates,
  reverse rates from Kc at `pStd`, JANAF thermo.
- **Mechanism:** read from the chemistry model's own reactions and species
  thermo when the run starts, so the GPU integrates exactly what `seulex`
  would. Supported: `Arrhenius`, `ThirdBodyArrhenius`,
  `ArrheniusLindemannFallOff`, `ArrheniusTroeFallOff` (with `Tss`), each
  `reversible`, `irreversible` or `nonEquilibriumReversible`; up to 63
  species. Anything else stops the run at start, naming the reaction.
- **Not applied:** reduction (`reduction`) and tabulation (`tabulation`).
- **Windows display driver:** a launch advances each cell a bounded number of
  steps (about 0.2 s of work) and is repeated, so no launch nears the 2 s
  WDDM timeout.

It is two libraries:

| Library | Built with | What |
| --- | --- | --- |
| `gpuchem.dll` | nvcc + MSVC (`gpuchem/build.ps1`) | the CUDA integrator behind a plain C API (`gpuchem.h`); C and CUDA runtimes linked statically, so it needs only the NVIDIA driver |
| `libgpuChemistry.dll` | MinGW `wmake libso` against FoamWin | `chemistryModels::gpu<Thermo>`, the standard model with its cell loop replaced by one call |

## Using it

`constant/chemistryProperties`:

```c++
type            gpu;        // the only change from a seulex case
chemistry       on;
initialChemicalTimeStep 1e-7;

ode
{
    solver      seulex;     // kept as it was; the GPU takes only the tolerances
    absTol      1e-8;
    relTol      1e-4;       // see Accuracy
}

// gpuReport   yes;         // print "gpu chemistry: N cells in t s" each step
```

Load the library on the command line (`-libs '("libgpuChemistry.dll")'`, or
`libs` in `controlDict`), with `bin/amgx` on `PATH`. One process only: on
Windows `-libs` does not survive mpiexec's command line.

## Accuracy

Against Cantera (`gpuchem/check.py`, h2o2): rates of change agree to 1.2e-9
relative; 4,096 random reactors (950-2400 K, equivalence ratio 0.3-3) over
1e-4 s at relTol 1e-6 end within 8e-4 K and 1.6e-7 in mass fraction (ode23s:
0.09 K); the analytic Jacobian matches central differences to 4e-7 of each
row's scale; the GPU and the library's CPU path agree to 1e-7 K.

On every cell of a counter-flow flame over one flow step, against the same
cells at relTol 1e-10 (worst species rate error, as a fraction of the cell's
largest rate): Rodas34 1.9e-3 at relTol 0.1 and 3.6e-4 at 1e-4; ode23s 2.8e-2
and 8.7e-3.

In a counter-flow H2/air flame against `seulex` at relTol 1e-5: the GPU at
relTol 1e-4 ends within 3.9 K everywhere (0.16 % of the range), every species
within 0.03 % of its range. At relTol 0.1 both `seulex` and the GPU are about
600 K off at the ignition front: that tolerance is too loose for either.

## Measured

RTX 4000 Ada (FP64 at 1/64 of FP32), FoamWin win.12, h2o2 (10 species, 29
reactions), 10,000-cell 2-D counter-flow flame, first 2 ms (123 steps), one
process:

| Chemistry | Pressure | Wall | Chemistry part |
| --- | --- | --- | --- |
| seulex | GAMG | 85.7 s | about 81 s |
| **gpu** | GAMG | **13.7 s** | 4.4 s |
| seulex | AmgX | 132 s | |
| gpu | AmgX | 63.7 s | 4.4 s |

Rodas34 from a steady flame: 235 s per 0.05 s of flow on one process
(`seulex` on eight cores: about 370 s); 0 to 0.5 s in 1,556 s (`seulex`, eight
cores: 3,662 s).

Throughput at tight tolerance (relTol 1e-6), Rodas34: 273 µs per cell at 4k
cells; with ode23s it was 696 µs per cell at 4k cells,
417 µs at 64k (saturated), against 12 ms per cell on one CPU core: about
29 cores' worth.

## Building (FoamWin)

1. `gpuchem.dll`, on Windows with Visual Studio 2022 Build Tools and CUDA 12:

   ```powershell
   .\src\gpuChemistry\gpuchem\build.ps1 -Arch 89 -Out C:\path\to\prefix\lib
   ```

   Put `gpuchem.h` in `prefix/include`; `-Arch` is the GPU's compute
   capability (PTX is included, so newer GPUs compile it at load).
2. `libgpuChemistry.dll`, in the MinGW cross-build environment:

   ```bash
   source ~/winbuild/foamWin/OpenFOAM-14/etc/pre-bashrc-mingw_w64.sh
   cd src/gpuChemistry/chemistryModel
   FOAM_USER_LIBBIN=<out> GPUCHEM_DIR=<prefix> GPUCHEM_RPATH= wmake libso
   ```

3. Copy both DLLs into FoamWin's
   `platforms/linuxmingw-w64GccDPInt32Opt/bin/amgx`.

Check the integrator with `python src/gpuChemistry/gpuchem/check.py`
(Cantera, numpy).

## Diagnosis: `gpuCompare`

```c++
gpuCompare  gpu;    // also run the standard model each step; report; keep the GPU's rates
// gpuCompare std;  // the same, but keep the standard model's rates
```

Each step prints the largest relative difference in any species' rate (with its cell and
temperature), the largest heat-release difference and both models' summed heat release. It costs a
`seulex` solve per step: for diagnosis only.

## Limits and next steps

- **The different flame from a cold start** (above): the cause is open. Next is
  writing both models' tight runs every 0.1 ms over the first 5 ms to find the
  first step and cells where they part.
- One process; several ranks sharing one GPU need the library loaded under
  MPI.
- Windows only so far; a Linux build (`libgpuchem.so`, `libgpuChemistry.so`)
  is the same sources with nvcc and gcc.
- One cell per thread is bound by FP64 throughput on workstation cards; a warp
  per cell is the next step for large mechanisms (GRI-Mech, 53 species).
