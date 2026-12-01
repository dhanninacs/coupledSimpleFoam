#!/usr/bin/env python3
"""Velocity checks for tutorials/porousBlockage.

Reads the ASCII internalField of U from one case/time directory and the cell
list of one cellZone from constant/polyMesh/cellZones, and prints

    max |U| over the domain
    mean |U| over the zone cells (unweighted; the mesh is uniform)

With a limit given it also checks max |U| <= limit (to a relative 1e-9) and
exits 1 if not, which is how the tutorial's limitMag run is gated.

Usage:
    porous_blockage_check.py <case> <time> <zone> [limit]
"""

import math
import re
import sys


def read_vectors(path):
    """Return the internalField of an ascii volVectorField as tuples."""
    with open(path) as fh:
        txt = fh.read()

    m = re.search(
        r"internalField\s+nonuniform\s+List<vector>\s*\n?\s*(\d+)\s*\(", txt)
    if not m:
        raise RuntimeError("%s: no nonuniform vector internalField" % path)

    n = int(m.group(1))
    body = txt[m.end():]
    vals = [tuple(float(x) for x in t.split())
            for t in re.findall(r"\(([^()]*)\)", body)[:n]]

    if len(vals) != n:
        raise RuntimeError("%s: expected %d vectors, parsed %d"
                           % (path, n, len(vals)))
    return vals


def read_zone(path, name):
    """Return the cell labels of one zone in an ascii cellZones file."""
    with open(path) as fh:
        txt = fh.read()

    m = re.search(r"\b%s\s*\{[^}]*?cellLabels\s+List<label>\s*(\d+)\s*\("
                  % re.escape(name), txt, re.S)
    if not m:
        raise RuntimeError("%s: no cellZone %s" % (path, name))

    n = int(m.group(1))
    labels = [int(v) for v in txt[m.end():].split(')')[0].split()]

    if len(labels) != n:
        raise RuntimeError("%s: expected %d labels, parsed %d"
                           % (path, n, len(labels)))
    return labels


def main(argv):
    if len(argv) not in (4, 5):
        sys.stderr.write(__doc__)
        return 2

    case, time, zone = argv[1:4]
    limit = float(argv[4]) if len(argv) == 5 else None

    U = read_vectors("%s/%s/U" % (case, time))
    cells = read_zone("%s/constant/polyMesh/cellZones" % case, zone)

    mags = [math.sqrt(u[0]**2 + u[1]**2 + u[2]**2) for u in U]
    maxU = max(mags)
    zoneU = sum(mags[c] for c in cells)/len(cells)

    print("max |U| = %.9f" % maxU)
    print("mean |U| in %s = %.6f (%d cells)" % (zone, zoneU, len(cells)))

    if limit is not None:
        if maxU > limit*(1 + 1e-9):
            print("FAIL: max |U| %.9f exceeds the limit %g" % (maxU, limit))
            return 1
        print("limit %g held" % limit)

    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
