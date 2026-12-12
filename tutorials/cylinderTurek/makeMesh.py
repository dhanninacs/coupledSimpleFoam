#!/usr/bin/env python3
"""Write system/blockMeshDict for the Schaefer-Turek 2D cylinder benchmark.

Channel 2.2 x 0.41 m, cylinder of diameter 0.1 m centred at (0.2, 0.2), one cell deep.
An O-grid of four blocks joins the cylinder to the square [0.1, 0.3]^2, and eight blocks fill
the rest of the channel.  Usage: makeMesh.py [refinement factor, default 1] (about 24,500 cells
at 1; cells scale with its square).
"""
import math
import sys

f = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
n = lambda m: max(1, int(round(m*f)))

nt = n(40)      # cells along each quarter of the cylinder (and each side of the square)
nr = n(30)      # cells from the cylinder to the square
nxl = n(20)     # upstream of the square, 0.1 m
nyb = n(20)     # below the square, 0.1 m
nyt = n(22)     # above the square, 0.11 m
nxr = n(200)    # downstream of the square, 1.9 m
gr = 0.1        # O-grid: cell size at the cylinder / at the square
gx = 6.0        # downstream: cell size at the outlet / at the square
Lz = 0.01

c, r = 0.2, 0.05
a = r/math.sqrt(2)
pts2 = [
    (0, 0), (0.1, 0), (0.3, 0), (2.2, 0),
    (0, 0.1), (0.1, 0.1), (0.3, 0.1), (2.2, 0.1),
    (0, 0.3), (0.1, 0.3), (0.3, 0.3), (2.2, 0.3),
    (0, 0.41), (0.1, 0.41), (0.3, 0.41), (2.2, 0.41),
    (c - a, c - a), (c + a, c - a), (c + a, c + a), (c - a, c + a),
]
N = len(pts2)


def hexb(v, cells, grading):
    v = list(v)
    return "    hex ({}) ({} {} 1) simpleGrading ({} {} 1)".format(
        " ".join(str(i) for i in v + [i + N for i in v]), cells[0], cells[1], grading[0], grading[1])


blocks = [
    hexb((0, 1, 5, 4), (nxl, nyb), (1, 1)),
    hexb((1, 2, 6, 5), (nt, nyb), (1, 1)),
    hexb((2, 3, 7, 6), (nxr, nyb), (gx, 1)),
    hexb((4, 5, 9, 8), (nxl, nt), (1, 1)),
    hexb((6, 7, 11, 10), (nxr, nt), (gx, 1)),
    hexb((8, 9, 13, 12), (nxl, nyt), (1, 1)),
    hexb((9, 10, 14, 13), (nt, nyt), (1, 1)),
    hexb((10, 11, 15, 14), (nxr, nyt), (gx, 1)),
    # the O-grid: first direction along the square, second from the square to the cylinder
    hexb((5, 6, 17, 16), (nt, nr), (1, gr)),
    hexb((6, 10, 18, 17), (nt, nr), (1, gr)),
    hexb((10, 9, 19, 18), (nt, nr), (1, gr)),
    hexb((9, 5, 16, 19), (nt, nr), (1, gr)),
]

arcs = []
for (i, j, mid) in ((16, 17, (c, c - r)), (17, 18, (c + r, c)), (18, 19, (c, c + r)), (19, 16, (c - r, c))):
    for z, off in ((0, 0), (Lz, N)):
        arcs.append("    arc {} {} ({} {} {})".format(i + off, j + off, mid[0], mid[1], z))


def face(v):
    return "({} {} {} {})".format(v[0], v[1], v[1] + N, v[0] + N)


patches = {
    "inlet": ("patch", [face((4, 0)), face((8, 4)), face((12, 8))]),
    "outlet": ("patch", [face((3, 7)), face((7, 11)), face((11, 15))]),
    "walls": ("wall", [face((0, 1)), face((1, 2)), face((2, 3)),
                       face((13, 12)), face((14, 13)), face((15, 14))]),
    "cylinder": ("wall", [face((17, 16)), face((18, 17)), face((19, 18)), face((16, 19))]),
}
front = []
for b in ((0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (4, 5, 9, 8), (6, 7, 11, 10), (8, 9, 13, 12),
          (9, 10, 14, 13), (10, 11, 15, 14), (5, 6, 17, 16), (6, 10, 18, 17), (10, 9, 19, 18),
          (9, 5, 16, 19)):
    front.append("({} {} {} {})".format(b[3], b[2], b[1], b[0]))
    front.append("({} {} {} {})".format(b[0] + N, b[1] + N, b[2] + N, b[3] + N))

out = ["""/*--------------------------------*- C++ -*----------------------------------*\\
  =========                 |
  \\\\      /  F ield         | OpenFOAM: The Open Source CFD Toolbox
   \\\\    /   O peration     | Website:  https://openfoam.org
    \\\\  /    A nd           | Version:  14
     \\\\/     M anipulation  |
\\*---------------------------------------------------------------------------*/
FoamFile
{
    format      ascii;
    class       dictionary;
    object      blockMeshDict;
}
// Written by makeMesh.py (Schaefer-Turek 2D cylinder, refinement %g)

convertToMeters 1;

vertices
(""" % f]
for z in (0, Lz):
    for (x, y) in pts2:
        out.append("    ({:.10g} {:.10g} {})".format(x, y, z))
out += [");", "", "blocks", "("] + blocks + [");", "", "edges", "("] + arcs + [");", "", "boundary", "("]
for name, (kind, faces) in patches.items():
    out += ["    " + name, "    {", "        type " + kind + ";", "        faces", "        ("]
    out += ["            " + fc for fc in faces]
    out += ["        );", "    }"]
out += ["    frontAndBack", "    {", "        type empty;", "        faces", "        ("]
out += ["            " + fc for fc in front]
out += ["        );", "    }", ");", "", "// ************************************************************************* //"]
open("system/blockMeshDict", "w").write("\n".join(out) + "\n")
print("blockMeshDict: refinement", f)
