# transientTwoFluids

Transient conjugate heat transfer with two fluid regions: hot water (350 K) and
cold water (300 K) in counter-flow at 0.05 m/s on the two sides of a 1 mm steel
wall. 2-D, laminar, 1,000 cells, 0.5 s at a time step of 5 ms, from a uniform start.
The case is in `foamMultiRun`'s layout and runs in either solver.

```sh
./Allrun              # serial, about 3 s
./Allrun -parallel    # 3 ranks
```

Each time step solves the p-U system of each fluid, then the temperature of the
three regions as one system. Every fluid's `COUPLED` needs `transient yes`.

## Check

`Allrun` compares each region's mean temperature at 0.5 s with `foamMultiRun` on
the same mesh at a step of 0.5 ms. Largest difference in any cell from that reference:

| Run | hot | wall | cold |
|---|---:|---:|---:|
| `foamMultiRun`, 5 ms | 0.137 K | 0.097 K | 0.147 K |
| `foamMultiRun`, 1 ms | 0.016 K | 0.010 K | 0.016 K |
| coupledSimpleFoam, 5 ms | 0.172 K | 0.033 K | 0.019 K |
| coupledSimpleFoam, 2.5 ms | 0.081 K | 0.011 K | 0.006 K |
| coupledSimpleFoam, 1 ms | 0.023 K | 0.008 K | 0.011 K |
