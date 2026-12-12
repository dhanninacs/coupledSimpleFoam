#!/usr/bin/env python3
"""Drag and lift maxima and the Strouhal number from postProcessing/forceCoeffs, compared with
the Schaefer-Turek 2D-2 benchmark ranges (Schaefer & Turek 1996, Table 4).

Usage: benchmark.py [case dir, default .] [start of the periodic window, default 5 s]
Exits 1 if a value lies outside its published range widened by --tol (default 2 %).
"""
import glob
import os
import sys

args = [a for a in sys.argv[1:] if not a.startswith("--")]
case = args[0] if args else "."
t0 = float(args[1]) if len(args) > 1 else 5.0
tol = 0.02
for a in sys.argv[1:]:
    if a.startswith("--tol="):
        tol = float(a.split("=")[1])

files = sorted(glob.glob(os.path.join(case, "postProcessing", "forceCoeffs", "*", "forceCoeffs.dat")))
if not files:
    sys.exit("no postProcessing/forceCoeffs/*/forceCoeffs.dat in " + case)
cols, rows = None, {}
for f in files:
    for line in open(f):
        if line.startswith("#"):
            h = line[1:].split()
            if h and h[0] == "Time":
                cols = h
            continue
        v = line.split()
        if v:
            rows[float(v[0])] = [float(x) for x in v]
t = sorted(rows)
iCd, iCl = cols.index("Cd"), cols.index("Cl")
w = [x for x in t if x >= t0]
if len(w) < 10:
    sys.exit("too little data after t = {} (last time {})".format(t0, t[-1] if t else None))
cd = [rows[x][iCd] for x in w]
cl = [rows[x][iCl] for x in w]

# upward zero crossings of the lift, linearly interpolated
cross = []
for i in range(1, len(w)):
    if cl[i - 1] < 0 <= cl[i]:
        cross.append(w[i - 1] + (w[i] - w[i - 1])*(-cl[i - 1])/(cl[i] - cl[i - 1]))
if len(cross) < 3:
    sys.exit("fewer than 3 lift periods after t = {}".format(t0))
periods = [b - a for a, b in zip(cross, cross[1:])]
T = sum(periods)/len(periods)
D, Umean = 0.1, 1.0
St = D/(Umean*T)

ref = {"Cd max": (3.22, 3.24, max(cd)), "Cl max": (0.99, 1.01, max(cl)), "St": (0.295, 0.305, St)}
print("window t >= {:g} s: {} samples, {} lift periods (spread {:.2e} s)".format(
    t0, len(w), len(periods), max(periods) - min(periods)))
bad = False
for k, (lo, hi, v) in ref.items():
    ok = lo*(1 - tol) <= v <= hi*(1 + tol)
    bad |= not ok
    print("  {:7s} {:.4f}   benchmark {:.3f}-{:.3f}   {}".format(k, v, lo, hi, "ok" if ok else "OUTSIDE"))
print("  Cd mean {:.4f}, Cl min {:.4f}".format(sum(cd)/len(cd), min(cl)))
sys.exit(1 if bad else 0)
