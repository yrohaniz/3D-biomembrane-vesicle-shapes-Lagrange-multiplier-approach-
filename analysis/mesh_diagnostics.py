"""Read the II-B.2b archives and write supplementary diagnostics only."""
import json
from itertools import permutations

import numpy as np

from .mesh_geometry import OUT, SIZES, load_field


def quantiles(x):
    """Return unweighted distribution summaries over faces or unique edges."""
    return dict(zip(("min", "median", "p95", "p99", "max"),
                    np.percentile(x, [0, 50, 95, 99, 100])))


def face_metrics(tri, gradient):
    """Areas, outward cosines and stable angular errors in radians for (N,3,3)."""
    a, b, c = tri.transpose(1, 0, 2)
    cross = np.cross(b-a, c-a)
    twice_area = np.linalg.norm(cross, axis=1)
    outward = -gradient((a+b+c)/3)
    norm = np.linalg.norm(outward, axis=1)
    if not np.all(np.isfinite(norm) & (norm > 0) & (twice_area > 0)):
        raise ValueError("Undefined face or field normal")
    u = cross/twice_area[:, None]
    v = outward/norm[:, None]
    cosine = np.sum(u*v, axis=1)
    angle = np.arctan2(np.linalg.norm(np.cross(u, v), axis=1), cosine)
    return twice_area/2, cosine, angle


def quality(vertices, faces, gradient):
    """Measure the oriented archived mesh and return its worst zero-based face index."""
    edges = np.stack((faces, np.roll(faces, -1, axis=1)), axis=-1).reshape(-1, 2)
    unique = np.unique(np.sort(edges, axis=1), axis=0)
    lengths = np.linalg.norm(vertices[unique[:, 0]]-vertices[unique[:, 1]], axis=1)
    area, cosine, angle, aspect = np.empty((4, len(faces)))
    for i in range(0, len(faces), 8192):
        part = slice(i, i+8192)
        tri = vertices[faces[part]]
        area[part], cosine[part], angle[part] = face_metrics(tri, gradient)
        squared = np.sum((tri-np.roll(tri, -1, axis=1))**2, axis=2)
        aspect[part] = squared.max(axis=1)/(2*area[part])

    def subset(mask):
        return dict(count=int(mask.sum()), area_fraction=area[mask].sum()/area.sum())

    return dict(area=quantiles(area), edge=quantiles(lengths), aspect=quantiles(aspect),
                slender=subset(aspect > 100), outliers=subset(cosine < .99),
                max_deg=np.degrees(angle.max()), median_deg=np.degrees(np.median(angle)),
                rms_deg=np.degrees(np.sqrt(np.average(angle**2, weights=area))),
                worst_face=int(cosine.argmin()))


def investigate(triangle, row, field, gradient):
    """Probe the three sign-changing edges at a common near-grid corner.

    Reproduce this isolated corner case on temporary coordinates. Require a
    single crossing per Cartesian axis and match by vertex permutation.
    """
    h, origin = np.array(row["spacing"]), np.array(row["origin"])
    corners = np.rint((triangle-origin)/h).astype(int)
    node = corners[0]
    if np.any(corners != node) or np.any(node <= 0) or np.any(node >= np.array(row["shape"])-1):
        raise ValueError("Expected a triangle close to one interior grid node")
    steps = np.vstack((np.eye(3, dtype=int), -np.eye(3, dtype=int)))
    indices = np.vstack((node, node+steps))
    values = field(origin+indices*h)
    selected = values[0]*values[1:] < 0
    if not np.all(selected.reshape(2, 3).sum(axis=0) == 1):
        raise ValueError("Expected one bracket per axis")
    offsets = steps[selected]
    fraction = values[0]/(values[0]-values[1:][selected])
    index64 = node + fraction[:, None]*offsets
    index32 = index64.astype(np.float32)
    scaled = index32.astype(np.float64)*h
    scaled32 = scaled.astype(np.float32)
    emulated = scaled32.astype(np.float64)+origin
    order = min(permutations(range(3)),
                key=lambda p: np.linalg.norm(triangle-emulated[list(p)]))

    def describe(points):
        a, cos, angle = face_metrics(points[None], gradient)
        return dict(xyz=points.tolist(), area=a[0], cosine=cos[0],
                    degrees=np.degrees(angle[0]), max_error=np.max(abs(points-triangle)))

    return dict(node=node.tolist(), xyz=(origin+node*h).tolist(), phi=values[0],
                endpoints=(node+offsets).tolist(), endpoint_phi=values[1:][selected].tolist(),
                fraction=fraction.tolist(), index64=index64.tolist(), index32=index32.tolist(),
                scaled=scaled.tolist(), scaled32=scaled32.tolist(), order=order,
                archived=describe(triangle), linear64=describe((origin+index64*h)[list(order)]),
                emulated=describe(emulated[list(order)]))


def richardson(cartesian, reference):
    """Empirical second-order estimates and Cartesian-only three-grid orders."""
    result = {}
    for key in ("area", "volume", "reduced"):
        q = np.array([cartesian[f"checkpoint_{n}"][key] for n in SIZES])
        estimate = (4*q[-1]-q[-2])/3
        diff = np.diff(q)
        orders = [float(np.log2(abs(a/b))) if a*b > 0 else None
                  for a, b in zip(diff, diff[1:])]
        ref = reference[key]
        result[key] = dict(estimate=estimate, reference=ref, orders=orders)
        for name, value in (("fine", q[-1]), ("extrapolated", estimate)):
            result[key][name] = dict(absolute=abs(value-ref), relative=abs(value/ref-1))
    return result


def main():
    import torch
    torch.set_num_threads(1)
    cartesian = json.loads((OUT/"cartesian.json").read_text())
    ref = json.loads((OUT/"comparison.json").read_text())["GL96"]
    row = cartesian["checkpoint_401"]
    with np.load(OUT/"checkpoint_401.npz") as data:
        vertices, raw = data["vertices"], data["faces"]
    faces = raw[:, ::-1] if row["reversed"] else raw
    field, gradient = load_field()
    report = quality(vertices, faces, gradient)
    ids = faces[report["worst_face"]]
    report["outward_vertex_ids"] = ids.tolist()
    report["precision"] = investigate(vertices[ids], row, field, gradient)
    report["richardson"] = richardson(cartesian, ref)
    (OUT/"diagnostics.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
