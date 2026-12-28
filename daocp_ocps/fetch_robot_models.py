"""
Download and convert the robot models behind the atlas and quadruped_arm
problems, for the robot views of animate_solutions.py. Run once; the output
(daocp_ocps/data/robots, about 1 MB) is git-ignored and must not be committed
(no license, see below).

Source: ReLUQP.jl (github.com/RoboticExplorationLab/ReLUQP.jl, pinned to
SOURCE_COMMIT), from which DAOCP's examples/data/{atlas,quadruped}.npz stem:
  - Atlas: examples/atlas/urdf/atlas_all.urdf (Boston Dynamics Atlas, the
    model distributed with Drake) and its OBJ meshes
  - quadruped with arm: examples/quadruped_with_arm/widowGo1 (Unitree Go1 with a
    Trossen WidowX 250s arm): widowGo1.urdf, the Go1 leg meshes (COLLADA) and
    the arm meshes (STL). The Go1 trunk mesh (64 MB) is not used: the
    animation draws the trunk's collision box instead.
  - the quadruped's reference state x_ref (base quaternion, position, joint
    angles), u_ref and lam_ref, read from examples/quadruped_with_arm/
    quadruped_ref.jld2 (the Atlas reference is in DAOCP's atlas.npz already)
The models are not our work. ReLUQP.jl has no license file at this commit, so the
terms for redistributing them are unclear (see daocp_ocps/data/README.md).

Conversion: every mesh is reduced to at most --max-faces triangles by vertex
clustering (matplotlib cannot render the original 2k-30k triangles per link
fast enough), in the units and frame the URDF expects (the URDF's mesh scale
and visual origin are applied at drawing time, by robot_models.py).

Output (daocp_ocps/data/robots):
  atlas.urdf, widowGo1.urdf     the URDFs, unchanged
  atlas_meshes.npz              per mesh file name (as in the URDF): <name>|V
  widowGo1_meshes.npz             (vertices, float32) and <name>|F (faces, int32)
  widowGo1_ref.npz              x_ref (53), u_ref (20), lam_ref (12)

Usage (from fatrop-QP-benchmark; needs internet access):
    python3 daocp_ocps/fetch_robot_models.py
"""

import argparse
import io
import sys
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / 'data' / 'robots'
SOURCE_COMMIT = '2b174a02ae188f8e4a4b56a9f8f3e6b25e8e6232'
RAW = f'https://raw.githubusercontent.com/RoboticExplorationLab/ReLUQP.jl/{SOURCE_COMMIT}/examples/'

ROBOTS = {
    'atlas': {
        'urdf': 'atlas/urdf/atlas_all.urdf',
        'mesh_dir': 'atlas/urdf/',  # 'package://mesh/x.obj' -> atlas/urdf/mesh/x.obj
    },
    'widowGo1': {
        'urdf': 'quadruped_with_arm/widowGo1/urdf/widowGo1.urdf',
        'mesh_dir': 'quadruped_with_arm/widowGo1/meshes/',
        'skip': {'trunk.dae'},  # 64 MB; drawn as its collision box
    },
}
QUADRUPED_REF = 'quadruped_with_arm/quadruped_ref.jld2'


def download(rel_path):
    url = RAW + rel_path
    with urllib.request.urlopen(url, timeout=120) as r:
        return r.read()


# ----------------------------------------------------------------------
# mesh readers: (V (n, 3) float, F (m, 3) int)
# ----------------------------------------------------------------------
def fan(poly):
    return [(poly[0], poly[i], poly[i + 1]) for i in range(1, len(poly) - 1)]


def read_obj(data):
    V, F = [], []
    for line in data.decode('utf-8', errors='replace').splitlines():
        parts = line.split()
        if not parts:
            continue
        if parts[0] == 'v':
            V.append([float(c) for c in parts[1:4]])
        elif parts[0] == 'f':
            idx = [int(p.split('/')[0]) for p in parts[1:]]
            idx = [i - 1 if i > 0 else len(V) + i for i in idx]
            F.extend(fan(idx))
    return np.array(V, dtype=float), np.array(F, dtype=np.int64)


def read_stl(data):
    n = int(np.frombuffer(data[80:84], dtype='<u4')[0]) if len(data) >= 84 else -1
    if n >= 0 and len(data) == 84 + 50 * n:  # binary
        rec = np.dtype([('normal', '<f4', 3), ('v', '<f4', (3, 3)), ('attr', '<u2')])
        tri = np.frombuffer(data[84:], dtype=rec, count=n)['v'].astype(float)
    else:  # ASCII
        pts = [[float(c) for c in line.split()[1:4]] for line in data.decode().splitlines()
               if line.strip().startswith('vertex')]
        tri = np.array(pts, dtype=float).reshape(-1, 3, 3)
    V = tri.reshape(-1, 3)
    return merge_duplicate_vertices(V, np.arange(len(V)).reshape(-1, 3))


def _matrix_of(node, ns):
    """Local transform of a COLLADA <node> (matrix / translate / rotate / scale)."""
    M = np.eye(4)
    for el in node:
        tag = el.tag.split('}')[-1]
        vals = [float(v) for v in (el.text or '').split()]
        if tag == 'matrix':
            M = M @ np.array(vals).reshape(4, 4)
        elif tag == 'translate':
            T = np.eye(4)
            T[:3, 3] = vals
            M = M @ T
        elif tag == 'scale':
            M = M @ np.diag(vals + [1.0])
        elif tag == 'rotate':
            axis, ang = np.array(vals[:3]), np.radians(vals[3])
            axis = axis / np.linalg.norm(axis)
            K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
            R = np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * K @ K
            T = np.eye(4)
            T[:3, :3] = R
            M = M @ T
    return M


def read_dae(data):
    """Triangles of every <instance_geometry> of a COLLADA file, with its node
    transforms and the asset unit applied (the up_axis is ignored, as by
    MeshCat / three.js and RViz, which display these URDFs)."""
    root = ET.parse(io.BytesIO(data)).getroot()
    ns = {'c': root.tag.split('}')[0].strip('{')}
    unit = root.find('c:asset/c:unit', ns)
    meter = float(unit.get('meter', 1.0)) if unit is not None else 1.0

    geoms = {}
    for geom in root.findall('.//c:library_geometries/c:geometry', ns):
        mesh = geom.find('c:mesh', ns)
        if mesh is None:
            continue
        sources = {}
        for src in mesh.findall('c:source', ns):
            arr = src.find('c:float_array', ns)
            acc = src.find('c:technique_common/c:accessor', ns)
            stride = int(acc.get('stride', 1)) if acc is not None else 1
            sources[src.get('id')] = np.array(arr.text.split(), dtype=float).reshape(-1, stride)
        verts = mesh.find('c:vertices', ns)
        pos_src = next(i.get('source') for i in verts.findall('c:input', ns) if i.get('semantic') == 'POSITION')
        P = sources[pos_src.lstrip('#')][:, :3]
        faces = []
        for prim in list(mesh):
            tag = prim.tag.split('}')[-1]
            if tag not in ('triangles', 'polylist'):
                continue
            inputs = prim.findall('c:input', ns)
            stride = max(int(i.get('offset', 0)) for i in inputs) + 1
            voff = next(int(i.get('offset', 0)) for i in inputs if i.get('semantic') == 'VERTEX')
            p = np.array(prim.find('c:p', ns).text.split(), dtype=np.int64).reshape(-1, stride)[:, voff]
            if tag == 'triangles':
                faces.append(p.reshape(-1, 3))
            else:
                vcount = np.array(prim.find('c:vcount', ns).text.split(), dtype=np.int64)
                start = 0
                tris = []
                for c in vcount:
                    tris.extend(fan(list(p[start:start + c])))
                    start += c
                faces.append(np.array(tris, dtype=np.int64))
        geoms[geom.get('id')] = (P, np.concatenate(faces) if faces else np.zeros((0, 3), np.int64))

    V_all, F_all = [], []

    def visit(node, M):
        M = M @ _matrix_of(node, ns)
        for inst in node.findall('c:instance_geometry', ns):
            P, F = geoms[inst.get('url').lstrip('#')]
            Pw = P @ M[:3, :3].T + M[:3, 3]
            F_all.append(F + sum(len(v) for v in V_all))
            V_all.append(Pw)
        for child in node.findall('c:node', ns):
            visit(child, M)

    for scene in root.findall('.//c:library_visual_scenes/c:visual_scene', ns):
        for node in scene.findall('c:node', ns):
            visit(node, np.eye(4))
    V = np.concatenate(V_all) * meter
    return merge_duplicate_vertices(V, np.concatenate(F_all))


def merge_duplicate_vertices(V, F, decimals=9):
    key = np.round(V, decimals)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    inv = np.asarray(inv).ravel()
    return V[first], inv[F]


def cluster(V, F, n_cells):
    """Vertex clustering on a grid with n_cells along the longest bbox side."""
    lo = V.min(axis=0)
    cell = max(np.ptp(V, axis=0).max(), 1e-12) / n_cells
    keys = np.floor((V - lo) / cell).astype(np.int64)
    _, inv = np.unique(keys, axis=0, return_inverse=True)
    inv = np.asarray(inv).ravel()
    counts = np.bincount(inv)
    Vc = np.zeros((len(counts), 3))
    np.add.at(Vc, inv, V)
    Vc /= counts[:, None]
    Fc = inv[F]
    Fc = Fc[(Fc[:, 0] != Fc[:, 1]) & (Fc[:, 1] != Fc[:, 2]) & (Fc[:, 0] != Fc[:, 2])]
    _, idx = np.unique(np.sort(Fc, axis=1), axis=0, return_index=True)
    Fc = Fc[np.sort(idx)]
    used = np.unique(Fc)
    remap = np.full(len(Vc), -1, dtype=np.int64)
    remap[used] = np.arange(len(used))
    return Vc[used], remap[Fc]


def decimate(V, F, max_faces):
    """At most max_faces triangles: the finest clustering grid that achieves it."""
    if len(F) <= max_faces:
        return V, F
    lo, hi = 2, 400
    best = cluster(V, F, lo)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        Vc, Fc = cluster(V, F, mid)
        if len(Fc) <= max_faces:
            best, lo = (Vc, Fc), mid
        else:
            hi = mid - 1
    return best


READERS = {'.obj': read_obj, '.stl': read_stl, '.dae': read_dae}


def mesh_files(urdf_text):
    root = ET.fromstring(urdf_text)
    names = set()
    for mesh in root.iter('mesh'):
        names.add(mesh.get('filename').removeprefix('package://'))
    return sorted(names)


def fetch_robot(name, spec, max_faces):
    urdf_text = download(spec['urdf'])
    (OUT_DIR / f'{name}.urdf').write_bytes(urdf_text)
    arrays, report = {}, []
    for mesh in mesh_files(urdf_text):
        if mesh in spec.get('skip', set()):
            report.append(f"    {mesh}: skipped")
            continue
        data = download(spec['mesh_dir'] + mesh)
        V, F = READERS[Path(mesh).suffix.lower()](data)
        Vd, Fd = decimate(V, F, max_faces)
        arrays[f'{mesh}|V'] = Vd.astype(np.float32)
        arrays[f'{mesh}|F'] = Fd.astype(np.int32)
        ext = np.ptp(V, axis=0)
        report.append(f"    {mesh}: {len(F)} -> {len(Fd)} faces, bbox {np.round(ext, 3).tolist()} "
                      f"(file units), {len(data) / 1e6:.1f} MB")
    np.savez_compressed(OUT_DIR / f'{name}_meshes.npz', **arrays)
    return report


def quadruped_reference():
    """x_ref (53), u_ref (20), lam_ref (12) from quadruped_ref.jld2 (JLD2 stores
    them as contiguous float64 arrays): x_ref is located by its unit base
    quaternion followed by a standing height, and checked against DAOCP's data
    (u_ref and lam_ref of quadruped.npz)."""
    raw = download(QUADRUPED_REF)
    daocp = np.load(HERE / 'data' / 'quadruped.npz')

    def find(values):
        b = np.asarray(values, dtype='<f8').tobytes()
        i = raw.find(b)
        assert i >= 0, "array not found in quadruped_ref.jld2"
        return i

    find(daocp['lam_ref'])
    find(daocp['u_ref'])
    for off in range(0, len(raw) - 53 * 8 + 1):
        x = np.frombuffer(raw[off:off + 53 * 8], dtype='<f8')
        if np.all(np.isfinite(x)) and abs(np.linalg.norm(x[:4]) - 1) < 1e-9 and x[0] > 0.5 \
                and 0.2 < x[6] < 0.5 and np.all(x[27:] == 0) and np.all(np.abs(x[7:27]) < 4):
            return x, daocp['u_ref'], daocp['lam_ref']
    raise RuntimeError("x_ref not found in quadruped_ref.jld2")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--max-faces', type=int, default=500, help="triangles per mesh (default: %(default)s)")
    args = ap.parse_args(argv)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, spec in ROBOTS.items():
        print(f"{name}:")
        for line in fetch_robot(name, spec, args.max_faces):
            print(line)
    x_ref, u_ref, lam_ref = quadruped_reference()
    np.savez(OUT_DIR / 'widowGo1_ref.npz', x_ref=x_ref, u_ref=u_ref, lam_ref=lam_ref)
    print(f"widowGo1 reference: quaternion {x_ref[:4].tolist()}, position {x_ref[4:7].round(4).tolist()}, "
          f"joints {x_ref[7:27].round(4).tolist()}")
    print(f"Written to {OUT_DIR}")


if __name__ == '__main__':
    sys.exit(main())
