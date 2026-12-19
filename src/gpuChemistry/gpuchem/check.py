"""Check gpuchem against Cantera: rates at states, then constant-pressure ignition of a batch of cells.

usage: python check.py [mech.yaml] [--cells N]
"""

import ctypes as C
import sys
import time
from pathlib import Path

import cantera as ct
import numpy as np

HERE = Path(__file__).parent
RXI, RXD = 16, 40
R = 8314.462618


def flatten(gas: ct.Solution, pstd: float):
    n = gas.n_species
    W = gas.molecular_weights.copy()
    nasa = np.zeros((n, 15))
    for i, sp in enumerate(gas.species()):
        c = sp.thermo.coeffs
        nasa[i, 0] = c[0]
        nasa[i, 1:8] = c[8:15]
        nasa[i, 8:15] = c[1:8]
    rx = gas.reactions()
    ints = np.zeros((len(rx), RXI), dtype=np.int32)
    reals = np.zeros((len(rx), RXD))
    eff = np.zeros((len(rx), n))
    for r, reac in enumerate(rx):
        t = reac.reaction_type
        rate = reac.rate
        if t.startswith("falloff"):
            kind = 3 if "Troe" in t else 2
            hi, lo = rate.high_rate, rate.low_rate
            reals[r, 0:3] = hi.pre_exponential_factor, hi.temperature_exponent, hi.activation_energy / R
            reals[r, 3:6] = lo.pre_exponential_factor, lo.temperature_exponent, lo.activation_energy / R
            if kind == 3:
                fc = list(rate.falloff_coeffs)
                reals[r, 6:10] = (fc + [0.0])[:4]
        else:
            kind = 1 if "three-body" in t else 0
            reals[r, 0:3] = rate.pre_exponential_factor, rate.temperature_exponent, rate.activation_energy / R
        if kind:
            tb = reac.third_body
            if tb.name == "M":
                eff[r, :] = tb.default_efficiency
                for s, e in tb.efficiencies.items():
                    eff[r, gas.species_index(s)] = e
            else:
                eff[r, gas.species_index(tb.name)] = 1.0
        ints[r, 0], ints[r, 1] = kind, 1 if reac.reversible else 0
        for side, (io, ro) in ((reac.reactants, (4, 13)), (reac.products, (10, 25))):
            for s, (name, nu) in enumerate(side.items()):
                ints[r, io + s] = gas.species_index(name)
                reals[r, ro + s] = nu
                reals[r, ro + 6 + s] = reac.orders.get(name, nu) if side is reac.reactants else nu
        ints[r, 2], ints[r, 3] = len(reac.reactants), len(reac.products)
    return W, nasa, ints, reals, eff


def load():
    lib = C.CDLL(str(HERE / "gpuchem.dll"))
    P = C.POINTER(C.c_double)
    lib.gpuchem_error.restype = C.c_char_p
    lib.gpuchem_create.argtypes = [C.c_int, C.c_int, P, P, C.POINTER(C.c_int), P, P, C.c_double]
    lib.gpuchem_solve.argtypes = [C.c_int, C.c_int, P, P, P, P, P, C.c_double, C.c_double, C.c_int, C.c_int]
    lib.gpuchem_rates.argtypes = [C.c_int, C.c_double, C.c_double, P, P, P]
    return lib


def ptr(a, t=C.c_double):
    return a.ctypes.data_as(C.POINTER(t))


def main() -> None:
    mech = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else "h2o2.yaml"
    cells = int(sys.argv[sys.argv.index("--cells") + 1]) if "--cells" in sys.argv else 4096
    gas = ct.Solution(mech)
    fuel = "H2:1" if "h2o2" in mech else "CH4:1"
    lib = load()
    W, nasa, ints, reals, eff = flatten(gas, ct.one_atm)
    h = lib.gpuchem_create(gas.n_species, len(ints), ptr(W), ptr(np.ascontiguousarray(nasa)),
                           ptr(np.ascontiguousarray(ints), C.c_int), ptr(np.ascontiguousarray(reals)),
                           ptr(np.ascontiguousarray(eff)), ct.one_atm)
    assert h > 0, lib.gpuchem_error()

    # 1. Rates at states along an ignition.
    worst = 0.0
    for T0, phi in ((1100, 1.0), (1500, 0.5), (2200, 2.0), (800, 1.0)):
        gas.set_equivalence_ratio(phi, fuel, "O2:1, N2:3.76")
        gas.TP = T0, ct.one_atm
        r = ct.IdealGasConstPressureReactor(gas)
        net = ct.ReactorNet([r])
        for t in np.linspace(0, 2e-4, 6):
            net.advance(t)
            Y = np.ascontiguousarray(r.thermo.Y)
            dY, dT = np.zeros(gas.n_species), C.c_double()
            lib.gpuchem_rates(h, ct.one_atm, r.thermo.T, ptr(Y), ptr(dY), C.byref(dT))
            ref = r.thermo.net_production_rates * W / r.thermo.density
            refT = -np.dot(r.thermo.partial_molar_enthalpies, r.thermo.net_production_rates) / (
                r.thermo.density * r.thermo.cp_mass)
            scale = max(abs(ref).max(), 1e-12)
            worst = max(worst, abs(dY - ref).max() / scale, abs(dT.value - refT) / max(abs(refT), 1e-3))
    print(f"rates: worst relative difference to Cantera {worst:.2e}")

    # 2. A batch of reactors over one step, against Cantera's reactors.
    rng = np.random.default_rng(1)
    T0 = rng.uniform(950, 2400, cells)
    phi = rng.uniform(0.3, 3.0, cells)
    dt = np.full(cells, 1e-4)
    Y0 = np.zeros((cells, gas.n_species))
    for k in range(cells):
        gas.set_equivalence_ratio(phi[k], fuel, "O2:1, N2:3.76")
        Y0[k] = gas.Y
    p = np.full(cells, ct.one_atm)
    out = {}
    for name, cpu in (("gpu", 0), ("cpu", 1)):
        T, Y, hc = T0.copy(), Y0.copy(), np.full(cells, 1e-7)
        if name == "cpu" and cells > 128:
            T, Y, hc, pp, dd = T[:128].copy(), Y[:128].copy(), hc[:128].copy(), p[:128].copy(), dt[:128].copy()
        else:
            pp, dd = p, dt
        n = len(T)
        lib.gpuchem_solve(h, n, ptr(pp), ptr(T), ptr(Y), ptr(dd), ptr(hc), 1e-12, 1e-6, 100000, cpu)  # warm
        T, Y, hc = T0[:n].copy(), Y0[:n].copy(), np.full(n, 1e-7)
        t0 = time.perf_counter()
        failed = lib.gpuchem_solve(h, n, ptr(pp), ptr(T), ptr(Y), ptr(dd), ptr(hc), 1e-12, 1e-6, 100000, cpu)
        out[name] = (T, Y, time.perf_counter() - t0, n, failed)
    check = range(0, cells, max(1, cells // 64))
    errT, errY = 0.0, 0.0
    for k in check:
        gas.TPY = T0[k], ct.one_atm, Y0[k]
        r = ct.IdealGasConstPressureReactor(gas)
        net = ct.ReactorNet([r])
        net.rtol, net.atol = 1e-10, 1e-16
        net.advance(dt[k])
        T, Y = out["gpu"][0][k], out["gpu"][1][k]
        errT = max(errT, abs(T - r.thermo.T))
        errY = max(errY, abs(Y - r.thermo.Y).max())
    print(f"batch of {cells}: against Cantera |dT| max {errT:.3e} K, |dY| max {errY:.3e}")
    g, c = out["gpu"], out["cpu"]
    print(f"gpu {g[2]*1e3:.1f} ms for {g[3]} cells ({g[2]/g[3]*1e6:.2f} us/cell), failed {g[4]}")
    print(f"cpu {c[2]*1e3:.1f} ms for {c[3]} cells ({c[2]/c[3]*1e6:.2f} us/cell, one core), failed {c[4]}")
    print(f"gpu vs cpu same cells: |dT| max {abs(g[0][:c[3]] - c[0]).max():.2e}")


if __name__ == "__main__":
    main()
