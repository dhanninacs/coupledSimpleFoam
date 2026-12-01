# porousBlockage — fvModels and fvConstraints, Re = 200

The case for `fvModels` and `fvConstraints` (FoamWin issue #6). A porous block
sits in a 2D channel. Without the porous zone the flow stays uniform and the
inlet pressure is zero, so any regression that drops the source shows at once.
A second run adds an active `limitMag` and checks that the coupled solution
respects it.

It is OpenFOAM 14's `incompressibleFluid/porousBlockage` tutorial, made steady:
Darcy coefficient `D 200` (the setting the OpenFOAM tutorial marks as "some
blockage but steady flow"), `steadyState` time scheme, and a `zeroGradient`
velocity outlet in place of `pressureInletOutletVelocity`.

## What it demonstrates

- **`constant/fvModels` with `porosityForce`** (Darcy-Forchheimer) in the
  coupled momentum rows. Its implicit part sits on the momentum diagonal and
  therefore in the Rhie-Chow coefficient, as in the segregated solver.
- **`system/fvConstraints` with `limitMag` on `U`**, applied as an implicit
  drag (`limitMagImplicit`, `limitMagGain`; doc/USAGE.md 1.6). The limit is set
  below the velocity the porous run reaches, so it is active, and the run still
  converges, with continuity exact.
- **A gated regression test.** `Allrun` fails if either run does not converge,
  if a model is reported as unused, if `max|U|` exceeds the limit, or if the
  inlet pressure or the mean velocity in the porous zone is more than 1 % off
  its reference.

## Geometry and boundary conditions

An 8 m x 4 m channel, 64 x 32 x 1 cells, with the 1 m x 1 m porous zone
centred at the origin (64 cells). Uniform 1 m/s inlet, `fixedValue` zero
pressure outlet, `symmetryPlane` top and bottom, `nu = 5e-3` (Re = 200 on the
block).

## Running

```sh
./Allrun      # both runs, about 15 s in total
./Allclean
```

The second run is in `limitMag/`, a copy of the case with
`system/fvConstraints.limitMag` in place as `system/fvConstraints`.

## Results and references

| | coupledSimpleFoam | `foamRun` (SIMPLE) |
|---|---|---|
| **Porous zone alone** | | |
| Outer iterations | 32 | 3000 (plateau at 1e-6) |
| Inlet pressure, m^2/s^2 | 0.2555257 | 0.2555351 |
| Mean \|U\| in the zone, m/s | 0.705035 | 0.705106 |
| max \|U\|, m/s | 1.249559 | 1.249517 |
| **With limitMag max 1.15** | | |
| Outer iterations | 188 | 3000 (plateau) |
| Inlet pressure, m^2/s^2 | 0.346082 | — |
| Mean \|U\| in the zone, m/s | 0.725766 | — |
| max \|U\|, m/s | 1.150000 | 1.150000 |

With the limit, SIMPLE limits `U` inside its predictor-corrector loop and the
coupled solver through a drag, so the two do not agree exactly: the mean
pressure differs by 2 % and the largest local velocity by 0.039 m/s. The same
case with the limit applied only as a post-solve clip (`limitMagImplicit no`)
does not converge, and leaves the pressure of the unlimited flow.

The reference run is `foamRun` from this directory (it reads `PIMPLE` and
`relaxationFactors` in `system/fvSolution`).
