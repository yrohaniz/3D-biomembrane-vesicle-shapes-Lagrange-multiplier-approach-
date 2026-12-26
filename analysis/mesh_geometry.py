"""Cartesian zero-level extraction and signed polyhedral integration.

Run python -m analysis.mesh_geometry in vesicle-geometry.
"""
import json
from time import perf_counter

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.special import ellipeinc, ellipkinc
from skimage.measure import marching_cubes, mesh_surface_area

from .checkpoint_geometry import ROOT, load_field

OUT = ROOT / "outputs" / "mesh_geometry"
BOX = ((-1.5,)*3, (1.5,)*3)
SIZES = (51, 101, 201, 401)


def grid(field, shape, bounds=BOX):
    """Evaluate (N,3) -> (N,) in ij Cartesian order, last index fastest."""
    lo, hi = np.array(bounds, dtype=np.float64)
    h = (hi-lo)/(np.array(shape)-1)
    values = np.empty(shape, dtype=np.float64)
    flat = values.ravel()
    for start in range(0, flat.size, 65536):
        stop = min(start+65536, flat.size)
        idx = np.column_stack(np.unravel_index(np.arange(start, stop), shape))
        flat[start:stop] = field(lo + h*idx)
        if not np.isfinite(flat[start:stop]).all():
            raise ValueError("Nonfinite field sample")
    boundary = max(np.take(values, [0, -1], axis=i).max() for i in range(3))
    if boundary >= 0 or values.max() <= 0:
        raise ValueError("Need negative boundary and positive interior")
    return values, lo, h, boundary


def extract(values, origin, spacing):
    """Raw descent winding; return physical float64 vertices and integer faces."""
    v, f, _, _ = marching_cubes(values, level=0., spacing=tuple(spacing),
                                gradient_direction="descent", method="lewiner",
                                step_size=1, allow_degenerate=False)
    return v.astype(np.float64)+origin, f


def components(i, j, n):
    graph = coo_matrix((np.ones(len(i), dtype=np.int8), (i, j)), shape=(n, n))
    return connected_components(graph.tocsr(), directed=False)


def topology(v, f):
    """Validate a closed oriented (V,3), (F,3) triangulation without dense adjacency."""
    if (v.ndim != 2 or v.shape[1] != 3 or not np.isfinite(v).all()
            or f.ndim != 2 or f.shape[1] != 3 or not len(f)):
        raise ValueError("Invalid vertices or face array")
    if f.dtype.kind not in "iu" or f.min() < 0 or f.max() >= len(v):
        raise ValueError("Invalid index")
    f = f.astype(np.int64, copy=False)
    nv, nf = len(v), len(f)
    if np.any(np.diff(np.sort(f, axis=1), axis=1) == 0):
        raise ValueError("Repeated vertex")
    if not np.bincount(f.ravel(), minlength=nv).all():
        raise ValueError("Unused vertex")
    if len(np.unique(np.sort(f, axis=1), axis=0)) != nf:
        raise ValueError("Duplicate face")
    for start in range(0, nf, 32768):
        a, b, c = v[f[start:start+32768]].transpose(1, 0, 2)
        if np.any(np.linalg.norm(np.cross(b-a, c-a), axis=1) == 0):
            raise ValueError("Zero area")
    # Half-edge number is also its starting corner number.
    source = f.ravel()
    target = np.roll(f, -1, axis=1).ravel()
    key = np.minimum(source, target)*nv + np.maximum(source, target)
    order = key.argsort()
    counts = np.diff(np.r_[0, np.flatnonzero(np.diff(key[order]))+1, len(key)])
    if (counts != 2).any():
        raise ValueError(f"Boundary edges {sum(counts == 1)}, nonmanifold {sum(counts > 2)}")
    i, j = order[::2], order[1::2]
    if np.any(source[i] != target[j]):
        raise ValueError("Inconsistent winding")
    number, _ = components(i//3, j//3, nf)
    # Each corner has two neighbours around its vertex. A pinched vertex
    # splits into multiple cycles even when all edge incidences are two.
    opposite = np.empty_like(order)
    opposite[i], opposite[j] = j, i
    following = 3*(opposite//3) + (opposite+1)%3
    cycles, _ = components(np.arange(len(source)), following, len(source))
    if cycles != nv:
        raise ValueError(f"Nonmanifold vertex links: {cycles} cycles for {nv} vertices")
    chi = nv-len(counts)+nf
    return dict(vertices=nv, faces=nf, edges=len(counts), components=int(number),
                boundary_edges=0, nonmanifold_edges=0, nonmanifold_vertices=0,
                degenerate=0, duplicate=0, consistent=True, chi=chi,
                genus=(2-chi)//2 if number == 1 else None)


def moments(v, f, reference=(0., 0., 0.)):
    """Area, signed volume, centroid and covariance from oriented tetrahedra."""
    area = volume = 0.
    first = np.zeros(3)
    second = np.zeros((3, 3))
    for start in range(0, len(f), 32768):
        a, b, c = (v[f[start:start+32768]]-reference).transpose(1, 0, 2)
        area += np.linalg.norm(np.cross(b-a, c-a), axis=1).sum()/2
        t = np.einsum("ij,ij->i", a, np.cross(b, c))/6
        volume += t.sum()
        s = a+b+c
        first += t @ s / 4
        for x in (s, a, b, c):
            second += (x.T*t) @ x / 20
    if not np.isfinite(volume) or volume == 0:
        raise ValueError("Invalid signed volume")
    center = first/volume
    cov = second/volume - np.outer(center, center)
    return area, volume, center+reference, (cov+cov.T)/2


def measure(v, f, gradient):
    """Check topology and phase orientation before reporting solid moments.

    Gradient callable maps (N,3) points to increasing-phase directions.
    Raw faces are never mutated. Reject nested or disjoint inputs pending review.
    """
    v = np.asarray(v, dtype=np.float64)
    info = topology(v, f)
    if info["components"] != 1:
        raise ValueError(f"Multiple components require nesting analysis: {info}")
    raw = moments(v, f)[1]
    orientation = []
    for start in range(0, len(f), 8192):
        a, b, c = v[f[start:start+8192]].transpose(1, 0, 2)
        cross = np.cross(b-a, c-a)
        grad = gradient((a+b+c)/3)
        scale = np.linalg.norm(cross, axis=1)*np.linalg.norm(grad, axis=1)
        if not np.all(np.isfinite(scale) & (scale > 0)):
            raise ValueError("Undefined orientation")
        orientation.append(-np.sum(cross*grad, axis=1)/scale)
    cos = np.concatenate(orientation)
    reverse = bool(np.all(cos < 0))
    if not (reverse or np.all(cos > 0)) or reverse != (raw < 0):
        raise ValueError(f"Ambiguous phase orientation {cos.min()}, {cos.max()}, V={raw}")
    outward = f[:, ::-1] if reverse else f
    area, volume, center, cov = moments(v, outward)
    ref = moments(v, outward, (2., -2., 1.8))
    check = mesh_surface_area(v, outward)
    if volume <= 0 or not np.isclose(check, area, rtol=1e-12, atol=0):
        raise ValueError("Orientation or triangle area mismatch")
    for x, y in zip((volume, center, cov), ref[1:]):
        np.testing.assert_allclose(x, y, rtol=1e-11, atol=1e-12)
    vals, vec = np.linalg.eigh(cov)
    vals, axes = vals[::-1], vec.T[::-1]
    if vals.min() <= 0:
        raise ValueError("Invalid covariance")
    for axis in axes:
        if axis[np.argmax(abs(axis))] < 0:
            axis *= -1
    angles = [np.degrees(np.arctan2(np.linalg.norm(np.cross(axis, np.eye(3)), axis=1),
                                    abs(axis))).tolist() for axis in axes]
    reduced = 6*np.sqrt(np.pi)*volume/area**1.5
    gap = 1 - 36*np.pi*volume**2/area**3
    if gap < -1e-12:
        raise ValueError("Isoperimetric inequality violated")
    info.update(raw_volume=raw, reversed=reverse, raw_cos=[cos.min(), cos.max()],
                corrected_cos_min=(-cos if reverse else cos).min(),
                area=area, volume=volume, reduced=reduced, gap=gap,
                rv=np.cbrt(3*volume/(4*np.pi)), ra=np.sqrt(area/(4*np.pi)),
                centroid=center.tolist(), offset=np.linalg.norm(center),
                covariance=cov.tolist(), eigenvalues=vals.tolist(),
                axes=axes.tolist(), inclinations=angles, lengths=np.sqrt(5*vals).tolist(),
                area_check=abs(check-area), reference_volume=abs(ref[1]-volume),
                reference_center=np.max(abs(ref[2]-center)),
                reference_covariance=np.max(abs(ref[3]-cov)))
    return info


def benchmark(name):
    """Return analytic field, increasing-phase gradient and continuous references."""
    if name == "torus":
        major, minor = .83, .283

        def torus(p):
            return minor**2 - (np.hypot(*p[:, :2].T)-major)**2 - p[:, 2]**2

        def gradient(p):
            g = -2*p
            g[:, :2] *= (1-major/np.hypot(*p[:, :2].T))[:, None]
            return g

        transverse = major**2/2 + 3*minor**2/8
        vals = np.array([transverse, transverse, minor**2/4])
        return torus, gradient, dict(area=4*np.pi**2*major*minor,
                                     volume=2*np.pi**2*major*minor**2, centroid=[0.]*3,
                                     covariance=np.diag(vals).tolist(),
                                     lengths=np.sqrt(5*vals).tolist())
    lengths = np.array({"quadratic": [1.]*3, "tanh": [1.]*3, "scaled": [.81]*3,
                        "translated": [.82]*3, "prolate": [1.23, .82, .82],
                        "oblate": [1.15, 1.15, .76], "rotated": [1.27, .96, .69]}[name])
    center = np.array([.18, -.13, .073]) if name == "translated" else np.zeros(3)
    rotation = (np.array([[1, 8, 4], [8, 1, -4], [-4, 4, -7]])/9
                if name == "rotated" else np.eye(3))

    def field(p):
        squared = np.sum((((p-center)@rotation)/lengths)**2, axis=1)
        if name == "tanh":
            return np.tanh((1-np.sqrt(squared))/(np.sqrt(2)*.0375))
        return 1-squared

    def gradient(p):
        if name == "tanh":
            return -p*((1-field(p)**2)/(np.sqrt(2)*.0375*np.linalg.norm(p, axis=1)))[:, None]
        return -2*((p-center)@rotation/lengths**2)@rotation.T

    a, b, c = lengths
    exact = dict(volume=4*np.pi*a*b*c/3, centroid=center.tolist(), lengths=lengths.tolist(),
                 covariance=((rotation*(lengths**2/5))@rotation.T).tolist())
    e = np.sqrt(1-(c/a)**2)
    if a == c:
        exact["area"] = 4*np.pi*a*a
    elif b == c:
        exact["area"] = 2*np.pi*c*c*(1+a*np.arcsin(e)/(c*e))
    elif a == b:
        exact["area"] = 2*np.pi*a*a*(1+(1-e*e)*np.arctanh(e)/e)
    else:
        # Incomplete elliptic integrals take the parameter m, not modulus k.
        angle = np.arccos(c/a)
        m = (1-(c/b)**2)/e**2
        exact["area"] = 2*np.pi*(c*c + a*b/e*(
            e**2*ellipeinc(angle, m) + (c/a)**2*ellipkinc(angle, m)))
    return field, gradient, exact


def differences(row, ref):
    """Absolute and relative component errors; avoid ratios to roundoff."""
    out = {}
    for key in ("area", "volume", "reduced", "centroid", "covariance", "lengths",
                "eigenvalues", "inclinations", "rv", "ra"):
        if key not in ref:
            continue
        b = np.asarray(ref[key])
        diff = abs(np.asarray(row[key])-b)
        keep = abs(b) > np.sqrt(np.finfo(float).eps)
        rel = np.divide(diff, abs(b), where=keep, out=np.zeros_like(diff))
        out[key] = dict(absolute=diff.tolist(), relative=np.where(keep, rel, None).tolist())
    if "axes" in ref:
        a, b = np.array(row["axes"]), np.array(ref["axes"])
        dot = np.sum(a*b, axis=1)
        angle = np.arctan2(np.linalg.norm(np.cross(a, b), axis=1), abs(dot))
        distance = np.minimum(np.linalg.norm(a-b, axis=1), np.linalg.norm(a+b, axis=1))
        out["axes"] = dict(degrees=np.degrees(angle).tolist(), relative=distance.tolist())
    return out


def distribution(values):
    """Unweighted mesh-vertex magnitude statistics."""
    x = abs(values)
    return dict(mean=x.mean(), rms=np.sqrt(np.mean(x*x)), maximum=x.max(),
                p50_p90_p95_p99=np.percentile(x, [50, 90, 95, 99]).tolist())


def reconstruct(field, gradient, shape, bounds=BOX, neural=False):
    """Sample one grid and retain only the raw physical mesh and diagnostics."""
    t0 = perf_counter()
    values, origin, spacing, boundary = grid(field, shape, bounds)
    t1 = perf_counter()
    vertices, faces = extract(values, origin, spacing)
    del values
    t2 = perf_counter()
    mesh = dict(vertices=vertices, faces=faces)
    row = measure(vertices, faces, gradient)
    row.update(shape=shape, origin=origin.tolist(), spacing=spacing.tolist(),
               boundary_max=boundary, extent=np.max(abs(vertices), axis=0).tolist())
    if neural:
        residual = field(vertices)
        norm = np.concatenate([np.linalg.norm(gradient(vertices[i:i+8192]), axis=1)
                               for i in range(0, len(vertices), 8192)])
        if not np.all(np.isfinite(norm) & (norm > 1e-8) & np.isfinite(residual)):
            raise ValueError("Unreliable localization")
        shift = -residual/norm
        row.update(residual=distribution(residual), displacement=distribution(shift),
                   min_gradient=norm.min())
        mesh.update(residual=residual, displacement=shift)
    row["seconds"] = [t1-t0, t2-t1, perf_counter()-t2]
    return row, mesh


def experiment():
    """Persist each Cartesian run before loading any angular analysis."""
    import torch
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True, parents=True)
    field, grad = load_field()
    rows = {}
    jobs = [("survey", 101)] + [(name, 81) for name in
                               ("scaled", "translated", "prolate", "oblate", "rotated", "torus")]
    jobs += [(name, n) for n in SIZES for name in ("quadratic", "tanh", "checkpoint")]
    for name, n in jobs:
        key = f"{name}_{n}"
        shape = (n, 85, 89) if name == "translated" else (n,)*3
        bounds = ((-2.7,)*3, (2.7,)*3) if name == "survey" else BOX
        neural = name in ("survey", "checkpoint")
        if neural:
            fn, derivative = field, grad
        else:
            fn, derivative, exact = benchmark(name)
        print("Starting", key, flush=True)
        row, mesh = reconstruct(fn, derivative, shape, bounds, neural)
        if not neural:
            if "area" in exact:
                exact["reduced"] = 6*np.sqrt(np.pi)*exact["volume"]/exact["area"]**1.5
            row.update(exact=exact, errors=differences(row, exact))
        np.savez(OUT / (key+".npz"), **mesh)
        del mesh
        rows[key] = row
        (OUT / "cartesian.json").write_text(json.dumps(rows, indent=2, allow_nan=False))
        print(key, row["vertices"], row["raw_volume"], row["area"], row["seconds"], flush=True)
    return rows


def compare(rows):
    """Generate GL96 independently after all Cartesian records have been saved."""
    from .radial_geometry import integrate, quadrature, sample
    d, w = quadrature("GL", 96)
    r, g, phi = sample(*load_field(), d)
    reference = integrate(d, w, r, g, phi)[0]
    reference["inclinations"] = np.degrees(np.arccos(abs(np.array(reference["axes"])))).tolist()
    for name in ("checkpoint", "quadratic", "tanh"):
        previous = None
        for n in SIZES:
            row = rows[f"{name}_{n}"]
            if name == "checkpoint":
                row["errors"] = differences(row, reference)
            if previous:
                row["orders"] = {}
                for key in ("area", "volume", "reduced", "centroid", "covariance", "lengths"):
                    if key == "centroid" and name != "checkpoint":
                        continue  # symmetric sphere centroid is at the noise floor
                    a, b = (np.max(x["errors"][key]["absolute"]) for x in (previous, row))
                    if min(a, b) > 1e-13:
                        row["orders"][key] = np.log2(a/b)
            previous = row
    (OUT / "comparison.json").write_text(json.dumps(dict(GL96=reference, meshes=rows),
                                                   indent=2, allow_nan=False))
    return reference


if __name__ == "__main__":
    start = perf_counter()
    records = experiment()
    compare(records)
    print("Seconds including comparison", perf_counter()-start)
