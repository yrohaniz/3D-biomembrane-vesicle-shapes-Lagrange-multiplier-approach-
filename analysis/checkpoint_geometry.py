"""Run from repository root with python -m analysis.checkpoint_geometry."""
import hashlib
import io
import json
from pathlib import Path
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "checkpoint_geometry"
CHECKPOINT = ROOT / "saved_model_0" / "prime_PhaseField_150000Epoch_cpu.pt"
SHA256 = "c65921c6cb42cb32a8852351883878dbd7141fa42d74e7481f59fc796a308853"
BOUND = 2.7
TOL = 1e-12
EPS = 0.0375


def fibonacci(n):
    i = np.arange(n)
    z = 1 - (2*i + 1)/n
    theta = i * np.pi * (3 - np.sqrt(5))
    r = np.sqrt(1 - z*z)
    return np.column_stack((r*np.cos(theta), r*np.sin(theta), z))


def crossings(field, directions, intervals, bound=BOUND, tol=TOL):
    """Return ray indices and sorted radii for exact zeros and sign changes.

    Each unit ray ends on the first face of the origin-centered cube.
    The field accepts (N,3) and returns (N,). No root-count assumption.
    """
    exact, brackets = [], []
    for start in range(0, len(directions), 64):
        d = directions[start:start+64]
        end = bound / np.max(np.abs(d), axis=1)
        grid = end[:, None] * np.linspace(0, 1, intervals+1)
        samples = (grid[..., None] * d[:, None, :]).reshape(-1, 3)
        values = field(samples).reshape(grid.shape)
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite scan")
        i, j = np.where(values == 0)
        exact.append((start + i, grid[i, j]))
        a, b = values[:, :-1], values[:, 1:]
        i, j = np.where(((a < 0) & (b > 0)) | ((a > 0) & (b < 0)))
        brackets.append((start + i, grid[i, j], grid[i, j+1], a[i, j] < 0))
    # Bisect all sign-changing brackets together, keeping exact samples separate.
    rays, lo, hi, neg = map(np.concatenate, zip(*brackets))
    while len(lo) and np.max(hi - lo) > tol:
        mid = (lo + hi)/2
        y = field(mid[:, None] * directions[rays])
        if not np.isfinite(y).all():
            raise ValueError("Nonfinite bisection")
        same = (y < 0) == neg
        lo = np.where(same | (y == 0), mid, lo)
        hi = np.where(~same | (y == 0), mid, hi)
    exact.append((rays, (lo + hi)/2))
    rays, radii = map(np.concatenate, zip(*exact))
    order = np.lexsort((radii, rays))
    return rays[order], radii[order]


def load_field():
    import torch
    import phase_field_nn_v3 as solver

    data = CHECKPOINT.read_bytes()
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError("Unexpected CPU checkpoint")
    state = torch.load(io.BytesIO(data), weights_only=True, map_location="cpu")
    if any(v.dtype != torch.float64 or not torch.isfinite(v).all()
           for v in state.values()):
        raise ValueError("Expected finite float64 parameters")
    with torch.device("cpu"):
        model = solver.PhaseFieldNet().double().eval()
    model.load_state_dict(state, strict=True)

    @torch.inference_mode()
    def field(x):
        return np.concatenate([model(batch).numpy().ravel()
                               for batch in torch.from_numpy(x).split(16384)])

    def gradient(x):
        p = torch.from_numpy(x).requires_grad_()
        return solver.auto_diff(model(p), p).detach().numpy()

    return field, gradient


def stats(x):
    return dict(min=x.min(), max=x.max(), mean=x.mean(), std=x.std(),
                median=np.median(x), cv=x.std()/x.mean())


def measure(field, gradient, directions, intervals, label):
    rays, r = crossings(field, directions, intervals)
    n = len(directions)
    counts = np.bincount(rays, minlength=n)
    p = directions[rays] * r[:, None]
    phi = field(p) if len(r) else np.empty(0)
    # Local quantities belong to each crossing, even on a multi-root ray.
    grad = gradient(p) if len(r) else np.empty((0, 3))
    g = np.linalg.norm(grad, axis=1)
    if not np.all(np.isfinite(g) & (g > 0)):
        raise ValueError("Invalid interface gradient")
    thickness = (1-phi**2)/(np.sqrt(2)*g)
    np.savetxt(OUT / f"{label}.csv",
               np.column_stack((rays, directions[rays], r, phi, grad, thickness)),
               delimiter=",", comments="",
               header="ray,dx,dy,dz,r,phi,dphi_dx,dphi_dy,dphi_dz,epsilon_eff")
    result = dict(missing=np.flatnonzero(counts == 0).tolist(),
                  multiple=np.flatnonzero(counts > 1).tolist(), roots=len(r),
                  residual=float(np.max(abs(phi), initial=0)))
    end = BOUND / np.max(np.abs(directions), axis=1)
    result["nonnegative_boundary"] = np.flatnonzero(
        field(end[:, None] * directions) >= 0).tolist()
    if label == "axes":
        result["intercepts"] = np.column_stack((rays, r, phi)).tolist()
    if (np.any(counts != 1) or result["nonnegative_boundary"]
            or field(np.zeros((1, 3)))[0] <= 0):
        return result, None, None
    if label == "axes":
        result["diameters"] = (r[::2]+r[1::2]).tolist()
        result["midpoints"] = ((r[::2]-r[1::2])/2).tolist()
    result.update(radius=stats(r), shortest=directions[r.argmin()].tolist(),
                  longest=directions[r.argmax()].tolist(), thickness=stats(thickness),
                  mean_departure=thickness.mean()/EPS - 1)
    return result, r, thickness


def main():
    import matplotlib
    import torch
    matplotlib.use("Agg")
    torch.set_num_threads(1)
    start = perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    field, gradient = load_field()
    axes = np.repeat(np.eye(3), 2, axis=0) * np.tile([1, -1], 3)[:, None]
    report = {}
    report["axes"], _, _ = measure(field, gradient, axes, 8192, "axes")
    for n in (256, 1024, 4096):
        directions = fibonacci(n)
        report[str(n)], radii, thickness = measure(field, gradient, directions, 512, str(n))
    fine, refined, _ = measure(field, gradient, directions, 1024, "refined")
    report["refined"] = fine
    if refined is not None and radii is not None:
        report["scan_difference"] = float(np.max(abs(radii-refined)))
    print(json.dumps(report))
    (OUT / "measurements.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    plot(field, report["axes"]["intercepts"], thickness)
    print(f"Analysis took {perf_counter()-start:.2f} s")

def plot(field, intercepts, thickness):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42})
    colors = ["#0072B2", "#D55E00", "#008568"]
    styles = ["-", "--", "-."]

    def save(fig, name):
        for extension in ("png", "pdf"):
            fig.savefig(OUT / f"{name}.{extension}", dpi=300,
                        bbox_inches="tight", pad_inches=0.16)
        plt.close(fig)

    planes = ("xy", "xz", "yz")
    u = np.linspace(-1.5, 1.5, 601)
    x, y = np.meshgrid(u, u)
    sections = []
    fig, panels = plt.subplots(1, 3, figsize=(11.5, 4), layout="constrained")
    for ax, plane, fixed in zip(panels, planes, "zyx"):
        points = np.zeros((x.size, 3))
        points[:, "xyz".index(plane[0])] = x.ravel()
        points[:, "xyz".index(plane[1])] = y.ravel()
        values = field(points).reshape(x.shape)
        image = ax.imshow(values, origin="lower", extent=(-1.5025, 1.5025)*2,
                          vmin=-1, vmax=1, cmap="RdBu_r", interpolation="bilinear")
        lines = ax.contour(u, u, values, levels=[0], colors="#181818", linewidths=1.3)
        sections.append(lines.allsegs[0])
        ax.set(xlabel=plane[0], ylabel=plane[1], title=f"{plane} plane   |   {fixed} = 0",
               xlim=(-1.5, 1.5), ylim=(-1.5, 1.5), aspect="equal")
        ax.xaxis.set_major_locator(MaxNLocator(5))
    fig.colorbar(image, ax=panels, label="Phase field $\\phi$", shrink=.8)
    fig.suptitle("Central sections   |   Black lines mark the zero level", fontsize=14)
    save(fig, "01_sections")

    fig = plt.figure(figsize=(8, 5.8), layout="constrained")
    grid = fig.add_gridspec(2, 2, height_ratios=[2, 1])
    ax = fig.add_subplot(grid[0, :])
    zoom = [fig.add_subplot(grid[1, k]) for k in range(2)]
    s = np.linspace(-BOUND, BOUND, 5401)
    for k, name in enumerate("xyz"):
        values = field(s[:, None]*np.eye(3)[k])
        positions = [r*(-1)**int(i) for i, r, _ in intercepts if int(i)//2 == k]
        for panel in [ax, *zoom]:
            panel.plot(s, values, styles[k], color=colors[k], label=f"{name} axis", lw=1.8)
            panel.scatter(positions, np.zeros(len(positions)), color=colors[k], marker="os^"[k],
                          s=42, edgecolor="white", linewidth=.6, zorder=4)
    for panel in [ax, *zoom]:
        panel.axhline(0, color=".4", lw=.85)
    for panel, limits in zip(zoom, [(-1.22, -.86), (.86, 1.22)]):
        panel.set(xlim=limits, ylim=(-.85, .85), xlabel="Signed coordinate")
    zoom[0].set_ylabel("Phase field $\\phi$")
    ax.set(xlim=(-BOUND, BOUND), ylim=(-1.12, 1.12), xlabel="Signed coordinate",
           ylabel="Phase field $\\phi$", title="Cartesian profiles and zero crossings")
    ax.legend(loc="center", bbox_to_anchor=(.5, .72), frameon=False)
    save(fig, "02_profiles")

    fig, (ax, key) = plt.subplots(1, 2, figsize=(7.6, 5.4), width_ratios=[4, 1.5],
                                  layout="constrained")
    key.set_axis_off()
    fig.suptitle("Zero-level contours of the central cross sections", fontsize=14)
    angle = np.linspace(0, 2*np.pi, 1001)
    ax.plot(np.cos(angle), np.sin(angle), ":", color=".25", lw=2, label="Unit circle")
    for k, paths in enumerate(sections):
        for j, path in enumerate(paths):
            ax.plot(*path.T, styles[k], color=colors[k], lw=1.7,
                    label=f"{planes[k]} plane" if j == 0 else None)
    ax.set(aspect="equal", xlim=(-1.35, 1.35), ylim=(-1.35, 1.35),
           xlabel="First coordinate", ylabel="Second coordinate")
    key.legend(*ax.get_legend_handles_labels(), loc="center left", frameon=False,
               title="Reference and slices", labelspacing=1)
    save(fig, "03_contours")

    if thickness is None:
        return
    fig, ax = plt.subplots(figsize=(7.5, 4), layout="constrained")
    ax.hist(thickness, bins=40, color=colors[0], edgecolor="white", linewidth=.5)
    ax.axvline(EPS, ls="--", color=colors[1], lw=2, label="Source reference  0.0375")
    ax.set(xlabel=r"Local interface-width parameter $\epsilon_{\mathrm{eff}}$",
           ylabel="Direction count",
           title=f"Zero-level slope estimates for {len(thickness):,} directions")
    ax.legend(frameon=False, loc="upper right")
    ax.text(.97, .85, f"Mean  {thickness.mean():.6f}\nSD  {thickness.std():.6f}\n"
            f"Median  {np.median(thickness):.6f}", transform=ax.transAxes,
            ha="right", va="top", linespacing=1.5)
    save(fig, "04_thickness")


if __name__ == "__main__":
    main()
