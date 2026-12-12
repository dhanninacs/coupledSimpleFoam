# foamMultiRunHeatedDuct

`coupledSimpleFoam` on a case written for `foamMultiRun`, with no file changed.

`Allrun` copies OpenFOAM 14's own tutorial `multiRegion/CHT/heatedDuct` from
`$FOAM_TUTORIALS`. It meshes the case the way that tutorial's `Allrun` does
(`blockMesh`, `snappyHexMesh`, `splitMeshRegions -cellZones all -defaultRegion fluid`),
then runs `coupledSimpleFoam` where the tutorial runs `foamMultiRun`. The case has
three regions:

| Region | Cells | What it is |
|---|---:|---|
| `fluid` | 40 560 | water, laminar, 1 mm/s inlet |
| `metal` | 67 440 | aluminium wall, kappa 200 |
| `heater` | 16 800 | a solid inside the wall, kappa 80, with a 1e7 W/m^3 `heatSource` (525 W) |

The interfaces are `fluid_to_metal` and `metal_to_heater`, so one of them is
solid–solid.

```sh
./Allrun              # serial, about 7 s
./Allrun -parallel    # 4 ranks, decomposePar -allRegions, about 3 s
```

## What coupledSimpleFoam reads from the case

| From | What is read |
|---|---|
| `system/controlDict` `regionSolvers` | the fluid region (`fluid`) and the solid regions (`solid`) |
| `constant/fluid/physicalProperties` | `rhoConst` + `const` transport: rho, Cp, mu, Pr; nu = mu/rho |
| `0/fluid/p_rgh` | the pressure; fixed-value patches stay fixed, the rest become zero-gradient |
| `0/<region>/T` | temperature in every region; `coupledTemperature` patches are the interfaces |
| `constant/<solid>/physicalProperties` | kappa |
| `constant/<solid>/fvModels` | `heatSource` (q in W/m^3 or Q in W, over a cellZone or all cells) |
| `system/fluid/fvSchemes` `div(phi,h)` | the scheme for the temperature convection term |

It writes `p_rgh` and `p` in Pa, as `foamMultiRun` does, and `T` in every region.

## Checks

`Allrun` passes when the run converges and the heat crossing into the fluid
equals the heater's 525 W to 1e-4. It also prints the outer iteration count,
which is 15.

Against `foamMultiRun` run to steady state on the same mesh:

- the solid temperatures agree to 0.05 K (mean 0.02 K) over a 113 K range;
- the fluid temperature agrees to 0.3 K maximum and 0.04 K rms;
- U agrees to 0.2% rms.

The largest U difference, 1%, is in the first cell layer at the inlet.
`foamMultiRun` there uses `fixedFluxPressure` on `p_rgh`, where this solver uses
zero-gradient p.

The case is steady here, so `foamMultiRun`'s time history is not reproduced,
only the state it tends to.
