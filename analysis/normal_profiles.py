"""Fixed outward normal profiles. Run python -m analysis.normal_profiles."""
import csv
import json
from time import perf_counter

import numpy as np
from scipy.optimize import minimize_scalar

from .checkpoint_geometry import BOUND, EPS, ROOT, SHA256, fibonacci, load_field
from .normal_preactivation import evaluate, prediction_metrics, ratio
from .radial_geometry import check_directions, sample

OUT = ROOT / "outputs" / "normal_profiles"
BOUNDS = (EPS/10, EPS*10)
XTOL = 1e-12


def reference(s, width=EPS):
    return -np.tanh(s/(np.sqrt(2)*width))


def sample_lines(field, points, grad, count=481):
    """Return signed distances, profile rows, outward normals and gradient norms."""
    if count < 3 or count % 2 == 0:
        raise ValueError("Expected an odd sample count including the center")
    g = np.linalg.norm(grad, axis=1)
    if not np.all(np.isfinite(g) & (g > 0)):
        raise ValueError("Invalid gradient magnitude")
    normals = -grad/g[:, None]
    check_directions(normals)
    half = count//2
    s = np.arange(-half, half+1)*(6*EPS/half)
    phi = np.empty((len(points), count))
    for start in range(0, len(points), 32):
        rows = slice(start, start+32)
        xyz = points[rows, None, :] + s[None, :, None]*normals[rows, None, :]
        if not np.all(abs(xyz) <= BOUND):
            raise ValueError("Normal line outside solver domain")
        phi[rows] = field(xyz.reshape(-1, 3)).reshape(-1, count)
    if not np.isfinite(phi).all() or np.max(abs(phi[:, half])) > 1e-9:
        raise ValueError("Nonfinite profile or unresolved center")
    if not np.all((phi[:, half-1] > 0) & (phi[:, half+1] < 0)):
        raise ValueError("Unexpected phase orientation at center")
    return s, phi, normals, g


def fit_widths(s, phi, bounds=BOUNDS, xtol=XTOL):
    """Equal sample weights with center and amplitude fixed. Track constrained fits."""
    lo, hi = bounds
    if not 0 < lo < hi or xtol <= 0:
        raise ValueError("Invalid fit bounds or tolerance")
    widths = np.empty(len(phi))
    failures, boundary = [], []
    for i, row in enumerate(phi):
        def mse(width):
            return np.mean((row-reference(s, width))**2)

        result = minimize_scalar(mse, bounds=bounds, method="bounded",
                                 options={"xatol": xtol})
        if not result.success or not np.isfinite([result.x, result.fun]).all():
            failures.append(i)
            continue
        # Include closed endpoints and flag fits within numerical stopping distance.
        widths[i] = min((result.x, lo, hi), key=mse)
        margin = xtol + 4*np.sqrt(np.finfo(float).eps)*widths[i]
        if min(widths[i]-lo, hi-widths[i]) <= margin:
            boundary.append(i)
    if failures:
        raise RuntimeError(f"Fit failures at rows {failures}, boundary rows {boundary}")
    return widths, dict(bounds=bounds, xatol=xtol, failures=failures, boundary=boundary)


def discrepancies(delta):
    return abs(delta).max(axis=1), np.sqrt(np.mean(delta**2, axis=1))


def decomposition(s, phi, fit, fit_rms):
    """Separate the fitted residual on a symmetric, equally weighted grid."""
    if not np.array_equal(s, -s[::-1]):
        raise ValueError("Expected symmetric signed distances")
    even = (phi+phi[:, ::-1])/2
    odd = (phi-phi[:, ::-1])/2
    remaining = odd-reference(s, fit[:, None])
    even_ms = np.mean(even**2, axis=1)
    odd_ms = np.mean(remaining**2, axis=1)
    total = fit_rms**2
    error = abs(total-even_ms-odd_ms)
    u = np.finfo(float).eps
    if not np.all(error <= 32*u*(fit_rms+u)):
        raise ArithmeticError("Even and odd squared residuals do not close")
    metrics = dict(even_rms=np.sqrt(even_ms), odd_residual_rms=np.sqrt(odd_ms),
                   even_fraction=ratio(even_ms, total), odd_fraction=ratio(odd_ms, total),
                   orthogonality_error=error)
    pooled = {}
    for key, component in (("even", even_ms), ("odd", odd_ms)):
        share = ratio(component.mean(), total.mean())
        pooled[key+"_fraction"] = float(share) if np.isfinite(share) else None
    return even, metrics, pooled


def increments(phi):
    delta = np.diff(phi, axis=1)
    return dict(max_increment=delta.max(axis=1),
                zero_increments=np.count_nonzero(delta == 0, axis=1))


def refinement(s, phi, g, derivatives, values):
    fit = values["fit"]
    even, extra, pooled = decomposition(s, phi, fit, values["fit_rms"])
    predicted, quality = prediction_metrics(s, even, g, derivatives["F_nn"])
    gap = (fit-values["slope"])/values["slope"]
    extra.update(increments(phi), signed_relative_gap=gap, **predicted, **derivatives)
    extra["rms_reduction"] = values["source_rms"]-values["fit_rms"]
    report = dict(pooled=pooled, approximation=quality,
                  strictly_decreasing=int(np.sum(extra["max_increment"] < 0)),
                  zero_increments=int(extra["zero_increments"].sum()),
                  widths=dict(positive=int(np.sum(gap > 0)), negative=int(np.sum(gap < 0)),
                              equal=int(np.sum(gap == 0))))
    return extra, report


def measure(s, phi, g, fit):
    """One value per direction. All discrepancy magnitudes are absolute."""
    ref = reference(s)
    source_max, source_rms = discrepancies(phi-ref)
    fit_max, fit_rms = discrepancies(phi-reference(s, fit[:, None]))
    slope = 1/(np.sqrt(2)*g)
    rises = np.maximum(np.diff(phi, axis=1), 0)
    return dict(source_max=source_max, source_rms=source_rms, fit_max=fit_max,
                fit_rms=fit_rms, slope=slope, fit=fit,
                relative_gap=abs(fit-slope)/slope,
                odd_max=abs(phi+phi[:, ::-1]).max(axis=1),
                rises=np.count_nonzero(rises, axis=1), largest_rise=rises.max(axis=1),
                total_rise=rises.sum(axis=1),
                inside_saturation=abs(phi[:, 0]-1), outside_saturation=abs(phi[:, -1]+1),
                inside_reference=abs(phi[:, 0]-ref[0]),
                outside_reference=abs(phi[:, -1]-ref[-1]))


def summarize(values, points):
    """Equal direction weights. Locations refer to the central interface point."""
    def location(i):
        return dict(ray=int(i), xyz=points[i].tolist())

    result = {}
    for key, v in values.items():
        ids = np.flatnonzero(np.isfinite(v))
        if not len(ids):
            result[key] = dict(defined=0, mean=None)
            continue
        valid = v[ids]
        low, median, high, tail = np.percentile(valid, [5, 50, 95, 99])
        result[key] = dict(mean=valid.mean(), sd=valid.std(), p05=low, median=median,
                           p95=high, p99=tail, min=float(valid.min()), max=float(valid.max()),
                           minimum_at=location(ids[valid.argmin()]),
                           maximum_at=location(ids[valid.argmax()]), defined=len(ids))
    return result


def peak_locations(s, phi, fit, points, normal):
    """Retain signs and off-interface coordinates at absolute extrema."""
    def peak(delta):
        i, j = np.unravel_index(abs(delta).argmax(), delta.shape)
        return dict(ray=int(i), s=s[j], signed=delta[i, j],
                    xyz=(points[i]+s[j]*normal[i]).tolist())

    return dict(source=peak(phi-reference(s)), fitted=peak(phi-reference(s, fit[:, None])),
                odd=peak(phi+phi[:, ::-1]))


def experiment():
    import torch

    start = perf_counter()
    torch.set_num_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    field, gradient = load_field()
    d = fibonacci(4096)
    r, grad, residual = sample(field, gradient, d)
    points = d*r[:, None]
    s, phi, normal, g = sample_lines(field, points, grad)
    projection = (normal*d).sum(axis=1)
    if not np.all((r > 0) & (projection > 0)):
        raise ValueError("Invalid radial root or outward projection")
    report = dict(cpu_sha256=SHA256, epsilon_reference=EPS, weighting="equal directions",
                  directions=len(d), max_root_residual=abs(residual).max(),
                  max_unit_error=abs(np.linalg.norm(normal, axis=1)-1).max(),
                  min_projection=projection.min(), gradient_range=[g.min(), g.max()],
                  max_abs_coordinate=(abs(points)+s[-1]*abs(normal)).max(),
                  resolutions={}, sensitivity={})
    f, derivatives, report["preactivation"] = evaluate(points, normal, s, phi, g)
    np.savez_compressed(OUT/"profiles.npz", directions=d, points=points, gradient=grad,
                        normal=normal, residual=residual, s=s, phi=phi, reference=reference(s),
                        preactivation=f, **derivatives)

    for step in (4, 2, 1):
        grid, rows = s[::step], phi[:, ::step]
        fit, status = fit_widths(grid, rows)
        values = measure(grid, rows, g, fit)
        extra, diagnostics = refinement(grid, rows, g, derivatives, values)
        report["resolutions"][len(grid)] = dict(
            optimizer=status, statistics=summarize({**values, **extra}, points), **diagnostics,
            peaks=peak_locations(grid, rows, fit, points, normal),
            profiles_with_rises=int(np.count_nonzero(values["rises"])))
        report["resolutions"][len(grid)]["examples"] = {
            i: {key: float(x[i]) if np.isfinite(x[i]) else None
                for key, x in {**values, **extra}.items()}
            for i in (2761, 2438, 2449)}
        if step == 2:
            for name, half_window, bounds, tol in (
                    ("window2", 2, BOUNDS, XTOL), ("window4", 4, BOUNDS, XTOL),
                    ("wider", 6, (EPS/20, EPS*20), XTOL), ("looser", 6, BOUNDS, 1e-10)):
                half = (len(grid)//2)*half_window//6
                window = slice(len(grid)//2-half, len(grid)//2+half+1)
                widths, info = fit_widths(grid[window], rows[:, window], bounds, tol)
                values[name] = widths
                report["sensitivity"][name] = dict(
                    optimizer=info, samples=2*half+1, half_window=half_window,
                    statistics=summarize(dict(width=widths, change=abs(widths-fit)), points))
        table = dict(ray=np.arange(len(d)), x=points[:, 0], y=points[:, 1], z=points[:, 2],
                     **values, **extra)
        with (OUT/f"metrics_{len(grid)}.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(table)
            for row in zip(*table.values()):
                writer.writerow("" if np.isnan(x) else format(x, ".17g") for x in row)
    report["seconds"] = perf_counter()-start
    (OUT/"summary.json").write_text(json.dumps(report, indent=2, allow_nan=False),
                                    encoding="utf8")
    print(f"Numerical experiment took {report['seconds']:.2f} s")


if __name__ == "__main__":
    from .normal_profile_figures import figures

    experiment()
    start = perf_counter()
    figures(OUT)
    print(f"Figure export took {perf_counter()-start:.2f} s")
