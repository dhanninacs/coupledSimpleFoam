#!/usr/bin/env python3
"""Put the benchmark's parabolic inlet profile into 0/U.

U(y) = 4 Um y (H - y) / H^2 with Um = 1.5 m/s and H = 0.41 m (mean 1 m/s, Re = 100 on the
cylinder diameter), evaluated at the inlet's face centres in the order of the inlet patch,
read from constant/polyMesh (ASCII). Needs only the Python standard library.
"""
import re

Um, H = 1.5, 0.41


def body(path):
    txt = open(path).read()
    txt = re.sub(r"/\*.*?\*/", "", txt, flags=re.S)
    txt = re.sub(r"//[^\n]*", "", txt)
    return txt[txt.index("}", txt.index("FoamFile")) + 1:]


def ascii_list(path):
    txt = body(path)
    m = re.search(r"(\d+)\s*\(", txt)
    return txt[m.end():txt.rindex(")")]


points = [tuple(map(float, p.split())) for p in re.findall(r"\(([^()]*)\)", ascii_list("constant/polyMesh/points"))]
faces = [list(map(int, f.split())) for f in re.findall(r"\d+\s*\(([^()]*)\)", ascii_list("constant/polyMesh/faces"))]
bnd = body("constant/polyMesh/boundary")
blk = re.search(r"inlet\s*\{([^}]*)\}", bnd).group(1)
nFaces = int(re.search(r"nFaces\s+(\d+)", blk).group(1))
start = int(re.search(r"startFace\s+(\d+)", blk).group(1))

vals = []
for f in faces[start:start + nFaces]:
    y = sum(points[i][1] for i in f)/len(f)
    vals.append("({:.12g} 0 0)".format(4*Um*y*(H - y)/H**2))
lst = "nonuniform List<vector>\n{}\n(\n{}\n)".format(len(vals), "\n".join(vals))

u = open("0/U").read()
u = re.sub(r"(inlet\s*\{[^}]*?value\s+)uniform \(1 0 0\);[^\n]*", lambda m: m.group(1) + lst + ";", u, count=1)
open("0/U", "w").write(u)
print("inlet: {} faces, max U {}".format(len(vals), max(float(v[1:].split()[0]) for v in vals)))
