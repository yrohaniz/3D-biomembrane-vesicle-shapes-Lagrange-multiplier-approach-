"""Orthographic views and diagnostics for the radial geometry experiment."""
import numpy as np

from .checkpoint_geometry import EPS


def principal_view(axes):
    """Return a unit camera vector equally inclined to three orthonormal rows."""
    axes = np.asarray(axes, dtype=np.float64)
    camera = np.array([-1., 1., 1.]) @ axes
    camera /= np.linalg.norm(camera)
    projected = axes - (axes @ camera)[:, None]*camera
    if not np.allclose(np.linalg.norm(projected, axis=1), np.sqrt(2/3),
                       rtol=0, atol=1e-13):
        raise ValueError("Unequal principal-axis foreshortening")
    return camera


def figures(out, results, scatter, mesh, normals, deviation):
    """Export five PNG/PDF pairs from experiment results and (R, width) samples.

    Mesh and normals are closed (rings, azimuths, 3) grids. Signed radial
    deviations share their first two dimensions. No measurements are recomputed.
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    plt.rcParams.update({"font.size": 10, "pdf.fonttype": 42, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.titlepad": 10})
    blue, orange, navy = "#006994", "#c85513", "#142f48"

    def save(fig, name):
        for ext in ("png", "pdf"):
            fig.savefig(out / f"{name}.{ext}", dpi=300, bbox_inches="tight", pad_inches=.2)
        plt.close(fig)

    def view(fig, position, camera=None):
        ax = fig.add_subplot(position, projection="3d", proj_type="ortho",
                             computed_zorder=False)
        ax.set_box_aspect((1, 1, 1), zoom=1.06)
        if camera is None:
            ax.view_init(elev=24, azim=-36)
        else:
            x, y, z = camera
            ax.view_init(elev=np.degrees(np.arctan2(z, np.hypot(x, y))),
                         azim=np.degrees(np.arctan2(y, x)))
        for axis, label in zip((ax.xaxis, ax.yaxis, ax.zaxis), "xyz"):
            axis.set_ticks([-1, 0, 1])
            axis.set_label_text(label)
            axis.set_pane_color((.95, .97, .98, .45))
        ax.set(xlim=(-1.3, 1.3), ylim=(-1.3, 1.3), zlim=(-1.3, 1.3))
        return ax

    # Fixed diffuse light in data coordinates. Color carries no scalar measurement.
    light = np.array([.4, -.45, .8])
    intensity = np.maximum(0, normals @ (light/np.linalg.norm(light)))
    colors = plt.get_cmap("GnBu")(.94-.59*intensity)
    xyz = mesh.transpose(2, 0, 1)

    def surface(ax, alpha):
        ax.plot_surface(*xyz, rstride=1, cstride=1, facecolors=colors, shade=False,
                        alpha=alpha, linewidth=0, antialiased=False, rasterized=True)

    fig = plt.figure(figsize=(6.2, 6.2))
    ax = view(fig, 111)
    surface(ax, 1)
    ax.set_title("Zero-level surface from radial crossings", fontsize=15)
    save(fig, "01_surface")

    row = results["GL96"]
    center = np.array(row["centroid"])
    axes = np.array(row["lengths"])[:, None]*row["axes"]
    theta, az = np.meshgrid(np.linspace(0, np.pi, 81), np.linspace(0, 2*np.pi, 161))
    unit = np.stack((np.sin(theta)*np.cos(az), np.sin(theta)*np.sin(az),
                     np.cos(theta)), axis=-1)
    ellipsoid = center + unit@axes
    fig = plt.figure(figsize=(11, 5.8))
    camera = principal_view(row["axes"])
    left, right = view(fig, 121, camera), view(fig, 122, camera)
    left.set_title("Radial surface and volume axes")
    right.set_title("Moment-equivalent ellipsoid overlay")
    surface(left, .26)
    surface(right, .27)
    right.plot_wireframe(*ellipsoid.transpose(2, 0, 1), rstride=8, cstride=8,
                         color=orange, lw=.7, zorder=3)
    for vector, name, color in zip(axes, "abc", (navy, "#84327c", "#105d39")):
        left.plot(*np.stack((center-vector, center+vector)).T, color=color, lw=2.5,
                  zorder=4)
        label_point = center + 1.16*vector
        left.text(*label_point, name, color=color, weight="bold",
                  ha="center", va="center", fontsize=13, zorder=6)
    left.scatter(*center, color="black", edgecolor="white", s=48, zorder=5)
    handles = [Line2D([], [], color=blue, lw=6, alpha=.5, label="Zero level"),
               Line2D([], [], color="black", marker="o", ls="", label="Centroid"),
               Line2D([], [], color=orange, label="Equivalent ellipsoid")]
    fig.legend(handles=handles, loc="lower center", ncols=3, frameon=False)
    save(fig, "02_moments")

    fig, panels = plt.subplots(1, 3, figsize=(11, 4.2), sharey=True)
    fig.subplots_adjust(top=.77, bottom=.24, wspace=.15)
    for ax, key in zip(panels, ("area", "volume", "reduced")):
        for method, style, label, color in (("F", "o-", "Fibonacci", blue),
                                            ("GL", "s--", "Gauss-Legendre", orange)):
            rows = [v for k, v in results.items() if k.startswith(method) and "changes" in v]
            ax.loglog([v["n"] for v in rows], [v["changes"][key]["relative"] for v in rows],
                      style, color=color, label=label)
        ax.set_title({"area": "Area", "volume": "Volume", "reduced": "Reduced volume"}[key])
        ax.grid(axis="y", alpha=.25)
        ax.set_xlabel("Directions at finer resolution")
    panels[0].set_ylabel("Absolute relative change")
    fig.suptitle("Angular quadrature convergence of geometric measurements", fontsize=15)
    fig.legend(*panels[0].get_legend_handles_labels(), loc="lower center",
               ncols=2, frameon=False)
    save(fig, "03_convergence")

    fig, ax = plt.subplots(figsize=(7, 4.6), layout="constrained")
    ax.scatter(*scatter, s=6, alpha=.34, color=blue, linewidths=0)
    ax.axhline(EPS, ls="--", color=orange, lw=1.5,
               label=fr"Source reference $\epsilon$ = {EPS}")
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.14), frameon=False)
    ax.set(xlabel=r"Radial distance from the origin, $R$",
           ylabel=r"Effective interface-width parameter, $\epsilon_{\mathrm{eff}}$",
           title="Effective interface width versus radial distance\n"
                 f"4,096 Fibonacci directions   |   Pearson r = {results['F4096']['pearson']:.4f}")
    save(fig, "04_width")

    # Average scalar values before mapping to colors, with no lighting.
    face = (deviation[:-1, :-1] + deviation[1:, :-1] +
            deviation[:-1, 1:] + deviation[1:, 1:])/4
    limit = np.max(abs(deviation))
    scale = plt.cm.ScalarMappable(norm=plt.Normalize(-limit, limit), cmap="bwr")
    fig = plt.figure(figsize=(11, 6.6))
    fig.subplots_adjust(bottom=.20, top=.89)
    fig.suptitle("Signed radial deviation from the moment-equivalent ellipsoid", fontsize=15)
    for pos, direction in ((121, camera), (122, -camera)):
        ax = view(fig, pos, direction)
        ax.plot_surface(*xyz, rstride=1, cstride=1, facecolors=scale.to_rgba(face),
                        shade=False, linewidth=0, antialiased=False, rasterized=True)
    bar = fig.colorbar(scale, cax=fig.add_axes([.23, .08, .54, .025]),
                       orientation="horizontal")
    bar.set_label(r"Inside $\leftarrow$    $\Delta R = R_{\mathrm{NN}} - R_{\mathrm{ell}}$"
                  r"  (solver length units)    $\rightarrow$ Outside")
    save(fig, "05_deviation")
