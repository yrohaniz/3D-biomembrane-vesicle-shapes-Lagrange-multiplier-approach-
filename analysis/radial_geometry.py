"""Solid-angle moments of a single radial surface. Run as a module."""
import json
from time import perf_counter

import numpy as np

from .checkpoint_geometry import BOUND, ROOT, crossings, fibonacci, load_field

OUT = ROOT / "outputs" / "radial_geometry"
OMEGA = 4*np.pi


def quadrature(method, order):
    """Return (N,3) unit directions and (N,) solid angles summing to 4 pi.

    F uses N=order. GL uses order south-to-north rings of 2*order samples.
    """
    if order < 1:
        raise ValueError("Positive order required")
    if method == "F":
        return fibonacci(order), np.full(order, OMEGA/order)
    if method != "GL":
        raise ValueError("Unknown quadrature")
    mu, w = np.polynomial.legendre.leggauss(order)
    step = np.pi/order
    az = step*np.arange(2*order)
    rho = np.sqrt(1 - mu**2)
    d = np.stack((np.outer(rho, np.cos(az)), np.outer(rho, np.sin(az)),
                  np.broadcast_to(mu[:, None], (order, len(az)))), axis=-1)
    return d.reshape(-1, 3), np.repeat(w*step, len(az))


def check_directions(d):
    if (d.ndim != 2 or d.shape[1] != 3 or len(d) == 0 or
            not np.allclose(np.linalg.norm(d, axis=1), 1, atol=1e-13, rtol=0)):
        raise ValueError("Expected finite unit directions")


def sample(field, gradient, d, intervals=512):
    """Find one crossing per unit ray in d (N,3), positive phase inside.

    Return radii (N,), gradients (N,3) and residuals (N,) in input order.
    Both callables take Cartesian rows. Reject ambiguous or unresolved rays.
    """
    check_directions(d)
    edge = d * (BOUND / np.max(abs(d), axis=1))[:, None]
    if not (field(np.zeros((1, 3)))[0] > 0 and np.all(field(edge) < 0)):
        raise ValueError("Expected positive origin and negative boundary")
    ids, r = crossings(field, d, intervals)
    if (ids.ndim != 1 or r.shape != ids.shape or ids.dtype.kind not in "iu"
            or np.any(ids < 0) or np.any(ids >= len(d))):
        raise ValueError("Invalid crossing IDs or mismatched radii")
    ids = ids.astype(np.intp, copy=False)
    counts = np.bincount(ids, minlength=len(d))
    if np.any(counts != 1):
        raise ValueError(f"Missing: {sum(counts == 0)}, multiple: {sum(counts > 1)}")
    ordered = np.empty(len(d), dtype=np.float64)
    ordered[ids] = r
    r = ordered
    p = r[:, None]*d
    phi = field(p)
    if not np.all(np.isfinite(phi)) or np.max(abs(phi)) > 1e-9:
        raise ValueError("Unresolved zero level")
    grad = np.concatenate([gradient(p[i:i+2048]) for i in range(0, len(p), 2048)])
    return r, grad, phi


def width_stats(width, weights):
    mean = np.average(width, weights=weights)
    return [mean, np.sqrt(np.average((width-mean)**2, weights=weights))]


def integrate(d, w, r, grad, phi):
    """Integrate a star-shaped surface with one verified root per unit ray.

    Directions d and field gradients grad have shape (N,3). Solid angles w,
    radii r and residuals phi have shape (N,). Return a summary dictionary,
    outward normals (N,3), area weights (N,) and local widths (N,).
    """
    d, w, r, grad, phi = [np.asarray(x, dtype=np.float64) for x in (d, w, r, grad, phi)]
    check_directions(d)
    if grad.shape != d.shape or any(x.shape != (len(d),) for x in (r, w, phi)):
        raise ValueError("Inconsistent sample shapes")
    if not all(np.isfinite(x).all() for x in (w, r, grad, phi)):
        raise ValueError("Nonfinite samples")
    if np.any(w <= 0) or abs(w.sum()-OMEGA) > 1e-12:
        raise ValueError("Invalid solid angles")
    if np.any(r <= 0) or np.max(abs(phi)) > 1e-9:
        raise ValueError("Invalid radial root")
    g = np.linalg.norm(grad, axis=1)
    if not np.all(np.isfinite(g) & (g > 0)):
        raise ValueError("Invalid gradient magnitude")
    normal = -grad/g[:, None]
    dot = (normal*d).sum(axis=1)
    if np.any(dot <= 0):
        raise ValueError("Inward or grazing normal")
    da = w*r**2/dot
    width = (1-phi**2)/(np.sqrt(2)*g)
    area = da.sum()
    volume = w @ r**3 / 3
    center = (w*r**4) @ d / (4*volume)
    second = (d.T*(w*r**5)) @ d / (5*volume)
    cov = (second+second.T)/2 - np.outer(center, center)
    vals, vec = np.linalg.eigh(cov)
    vals, axes = vals[::-1], vec.T[::-1].copy()
    if vals.min() <= 0:
        raise ValueError("Degenerate volume covariance")
    # Canonical signs for reporting only. Rows are unoriented axes.
    for axis in axes:
        if axis[np.argmax(abs(axis))] < 0:
            axis *= -1
    lengths = np.sqrt(5*vals)
    a, b, c = lengths
    inclination = np.degrees(np.arctan2(np.linalg.norm(np.cross(axes[0], np.eye(3)),
                                                       axis=1), abs(axes[0])))
    rv, ra = np.cbrt(3*volume/OMEGA), np.sqrt(area/OMEGA)
    reduced = 6*np.sqrt(np.pi)*volume/area**1.5
    mean = np.average(r, weights=w)
    variance = np.average((r-mean)**2, weights=w)
    third = np.average((r-mean)**3, weights=w)
    terms = [mean**3, 3*mean*variance, third]
    cube = np.average(r**3, weights=w)
    gap = (area**3 - 36*np.pi*volume**2)/area**3
    # A negative excess beyond accumulation roundoff needs investigation.
    if gap < -1e-12:
        raise ValueError(f"Isoperimetric deficit {gap}, refine quadrature")
    if abs(reduced-(rv/ra)**3) > 1e-12 or abs(cube-sum(terms)) > 1e-12*cube:
        raise ArithmeticError("Geometric identity failed")
    result = dict(area=area, volume=volume, reduced=reduced, gap=gap,
                  centroid=center.tolist(), offset=np.linalg.norm(center),
                  covariance=cov.tolist(), eigenvalues=vals.tolist(), axes=axes.tolist(),
                  lengths=lengths.tolist(), ratios=[a/b, a/c, b/c],
                  major_angles=inclination.tolist(), rv=rv, ra=ra,
                  radius_moments=[mean, np.average(r*r, weights=w), cube],
                  variance=variance, cube_terms=terms, cube_error=cube-sum(terms),
                  reduced_error=reduced-(rv/ra)**3, omega=w.sum(),
                  projection=[dot.min(), dot.max(), np.average(dot, weights=w)],
                  solid_width=width_stats(width, w), area_width=width_stats(width, da),
                  residual=np.max(abs(phi)))
    return result, normal, da, width


def changes(current, previous):
    """Absolute and relative changes for scalar or array measurements.

    Mask reference magnitudes at or below sqrt(machine epsilon) in solver units.
    """
    ref = np.abs(np.asarray(previous, dtype=np.float64))
    delta = np.abs(np.asarray(current, dtype=np.float64) - previous)
    valid = ref > np.sqrt(np.finfo(np.float64).eps)
    ratio = np.divide(delta, ref, out=np.zeros_like(delta), where=valid)
    return dict(absolute=delta.tolist(), relative=np.where(valid, ratio, None).tolist())


def ellipsoid_radius(d, center, covariance):
    """Positive ray distances (N,) to the uniform moment ellipsoid.

    d contains (N,3) unit vectors. The origin must be strictly inside the
    ellipsoid defined by center (3,) and positive definite covariance (3,3).
    """
    check_directions(d)
    cov = np.asarray(covariance, dtype=np.float64)
    center = np.asarray(center, dtype=np.float64)
    if (cov.shape != (3, 3) or not np.isfinite(cov).all()
            or not np.allclose(cov, cov.T, atol=1e-14, rtol=0)
            or np.linalg.eigvalsh(cov).min() <= 0):
        raise ValueError("Expected symmetric positive definite covariance")
    metric = np.linalg.inv(5*cov)
    # A R^2 - 2 B R - H = 0. H > 0 gives opposite-sign roots.
    h = 1 - center @ metric @ center
    if not np.isfinite(h) or h <= 0:
        raise ValueError("Origin must be strictly inside the ellipsoid")
    a = np.sum((d @ metric)*d, axis=1)
    b = d @ (metric @ center)
    disc = b*b + a*h
    if not np.all((a > 0) & (disc > 0) & np.isfinite(disc)):
        raise ValueError("Invalid ellipsoid intersection")
    # Rationalize the numerator where b is negative to avoid cancellation.
    root = np.sqrt(disc)
    radius = (root + b)/a
    negative = b < 0
    radius[negative] = h/(root[negative] - b[negative])
    if not np.all(np.isfinite(radius) & (radius > 0)):
        raise ValueError("Invalid ellipsoid radius")
    return radius


def deviations(d, w, r, row):
    """Compare (N,) radii with the same rule's moments along d (N,3).

    Return solid-angle statistics using w (N,) and signed radial differences.
    """
    delta = r - ellipsoid_radius(d, row["centroid"], row["covariance"])
    volume = OMEGA*np.prod(row["lengths"])/3
    summary = dict(mean=np.average(delta, weights=w),
                   mean_absolute=np.average(abs(delta), weights=w),
                   rms=np.sqrt(np.average(delta**2, weights=w)),
                   ellipsoid_volume=volume,
                   relative_volume=(row["volume"]-volume)/volume)
    for name, values in (("min", delta), ("max", delta), ("max_absolute", abs(delta))):
        index = values.argmin() if name == "min" else values.argmax()
        summary[name] = values[index]
        summary[name+"_direction"] = d[index].tolist()
    return summary, delta


def experiment():
    """Recompute checkpoint quadratures and save JSON and per-rule archives.

    Return summaries, F4096 scatter data and closed GL surface, normal and
    deviation grids for plotting. Pole and seam copies carry no extra weight.
    """
    import torch
    torch.set_num_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    field, gradient = load_field()
    results = {}
    for method, orders in (("F", (256, 1024, 4096, 16384)), ("GL", (12, 24, 48, 96))):
        previous = None
        for order in orders:
            start = perf_counter()
            key = f"{method}{order}"
            d, w = quadrature(method, order)
            r, grad, phi = sample(field, gradient, d)
            row, normal, da, width = integrate(d, w, r, grad, phi)
            row.update(n=len(r), seconds=perf_counter()-start)
            if key == "F4096":
                row["pearson"] = np.corrcoef(r, width)[0, 1]
                scatter = r, width
            row["deviation"], delta = deviations(d, w, r, row)
            if previous:
                keys = ("area", "volume", "reduced", "centroid", "eigenvalues",
                        "lengths", "projection", "area_width", "offset")
                row["changes"] = {k: changes(row[k], previous[k]) for k in keys}
            previous = results[key] = row
            np.savez(OUT / (key+".npz"), directions=d, weights=w, radius=r,
                     gradient=grad, residual=phi, outward=normal, area_weights=da,
                     epsilon_eff=width, delta_R=delta)
            print(key, row["area"], row["volume"], row["reduced"], row["seconds"], flush=True)
    (OUT / "geometry.json").write_text(json.dumps(results, indent=2, allow_nan=False),
                                      encoding="utf8")
    # Close the ordered GL grid at the seam and evaluate the two poles separately.
    poles = np.array([[0., 0., -1.], [0., 0., 1.]])
    pr, pg, _ = sample(field, gradient, poles)
    pn = -pg/np.linalg.norm(pg, axis=1)[:, None]

    def close(values, ends):
        grid = values.reshape(order, 2*order, -1)
        grid = np.concatenate([np.broadcast_to(ends[:1], grid[:1].shape), grid,
                               np.broadcast_to(ends[1:], grid[:1].shape)])
        return np.concatenate([grid, grid[:, :1]], axis=1)

    mesh = close(d*r[:, None], poles*pr[:, None])
    normals = close(normal, pn)
    pole_delta = pr - ellipsoid_radius(poles, row["centroid"], row["covariance"])
    deviation = close(delta, pole_delta[:, None])[..., 0]
    return results, scatter, mesh, normals, deviation



if __name__ == "__main__":
    import matplotlib
    from .radial_figures import figures

    matplotlib.use("Agg")
    start = perf_counter()
    figures(OUT, *experiment())
    print(f"Total including plots: {perf_counter()-start:.2f} s")
