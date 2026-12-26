"""Plot the unmodified Cartesian meshes after python -m analysis.mesh_geometry."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from .mesh_geometry import OUT, SIZES

BLUE, ORANGE = "#006899", "#c5520c"


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300, bbox_inches="tight", pad_inches=.22)
    plt.close(fig)


def view(fig, pos, limit=1.3):
    ax = fig.add_subplot(pos, projection="3d", proj_type="ortho")
    ax.view_init(elev=29, azim=-37)
    ax.set_box_aspect((1, 1, 1), zoom=1.06)
    for axis, name in zip((ax.xaxis, ax.yaxis, ax.zaxis), "xyz"):
        axis.set_ticks([-1, 0, 1])
        axis.set_label_text(name)
        axis.set_pane_color((.96, .97, .99, .5))
    ax.set(xlim=(-limit, limit), ylim=(-limit, limit), zlim=(-limit, limit))
    return ax


def outward_faces(faces, metadata):
    """Apply the verified orientation decision without changing archived indices."""
    return faces[:, ::-1] if metadata["reversed"] else faces


def illumination(normal):
    """Map outward unit normals to a common illustrative diffuse color."""
    light = np.array([.3, -.5, .8])
    return plt.get_cmap("GnBu")(.94-.57*np.maximum(0, normal@light))


def render(ax, tri, colors=None):
    """Draw all triangles. Use illumination only for nonquantitative views."""
    if colors is None:
        a, b, c = tri.transpose(1, 0, 2)
        normal = np.cross(b-a, c-a)
        normal /= np.linalg.norm(normal, axis=1)[:, None]
        colors = illumination(normal)
    poly = Poly3DCollection(tri, facecolors=colors, linewidths=0,
                            antialiased=False, shade=False, rasterized=True)
    ax.add_collection3d(poly)


def convergence(rows, sphere):
    fig, panels = plt.subplots(1, 3, figsize=(11, 4.1))
    fig.subplots_adjust(bottom=.26, top=.77, wspace=.32)
    names = [("quadratic", "Quadratic", BLUE, "o-"), ("tanh", "Tanh", ORANGE, "s--")]
    if not sphere:
        names = [("checkpoint", "Marching cubes vs GL96", BLUE, "o-")]
    for ax, quantity, label in zip(panels, ("area", "volume", "reduced"),
                                   ("Area", "Volume", "Reduced volume")):
        for name, legend, color, style in names:
            errors = [rows[f"{name}_{n}"]["errors"][quantity]["relative"] for n in SIZES]
            ax.loglog(SIZES, errors, style, color=color, label=legend)
        ax.set_xticks(SIZES, SIZES)
        ax.tick_params(axis="x", which="minor", bottom=False, labelbottom=False)
        ax.grid(axis="y", which="both", alpha=.18)
        ax.set(title=label, xlabel="Samples per axis")
    panels[0].set_ylabel("Absolute relative error" if sphere else "Absolute relative discrepancy")
    fig.suptitle("Unit sphere: dependence on field profile" if sphere else
                 "Cartesian convergence against radial quadrature", fontsize=15)
    fig.legend(*panels[0].get_legend_handles_labels(), loc="lower center", ncols=2,
               frameon=False)
    save(fig, "04_profiles" if sphere else "03_convergence")


def main():
    plt.rcParams.update({"pdf.fonttype": 42, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.titlepad": 10})
    rows = json.loads((OUT / "comparison.json").read_text())["meshes"]
    with np.load(OUT / "checkpoint_101.npz") as data:
        f = outward_faces(data["faces"], rows["checkpoint_101"])
        tri = data["vertices"][f]
        residual = data["residual"][f].mean(axis=1)
    fig = plt.figure(figsize=(6, 6))
    ax = view(fig, 111)
    ax.set_title("Cartesian zero level   |   101$^3$ grid", fontsize=15)
    render(ax, tri)
    save(fig, "01_surface")

    with np.load(OUT / "checkpoint_201.npz") as data:
        patch = data["vertices"][outward_faces(data["faces"], rows["checkpoint_201"])]
    center = patch.mean(axis=1)
    patch = patch[(np.max(abs(center[:, :2]), axis=1)<.11) & (center[:, 2]>.5)]
    fig, ax = plt.subplots(figsize=(6, 5), layout="constrained")
    from matplotlib.collections import PolyCollection
    faces = PolyCollection(patch[:, :, :2], edgecolors="#101421", linewidths=.65)
    faces.set_array(patch[:, :, 2].mean(axis=1))
    faces.set_cmap("YlGnBu")
    ax.add_collection(faces)
    ax.set(aspect="equal", xlabel="x", ylabel="y", xlim=(-.085, .085), ylim=(-.085, .085),
           title="Upper mesh patch viewed along $-z$   |   201$^3$ grid")
    fig.colorbar(faces, ax=ax, label="Face mean z")
    save(fig, "02_patch")
    convergence(rows, False)
    convergence(rows, True)

    fig = plt.figure(figsize=(7, 6))
    ax = view(fig, 111)
    ax.set_title("Face-averaged phase-field residuals at mesh vertices", fontsize=13)
    ax.text2D(.5, .99, "101$^3$ grid", transform=ax.transAxes, ha="center", va="top")
    lim = abs(residual).max()
    scale = plt.cm.ScalarMappable(norm=plt.Normalize(-lim, lim), cmap="RdBu_r")
    render(ax, tri, scale.to_rgba(residual))
    fig.colorbar(scale, ax=ax, label="Face mean of vertex phase values", shrink=.7, pad=.12)
    save(fig, "05_residual")

    fig = plt.figure(figsize=(10, 5))
    left, right = view(fig, 121), view(fig, 122)
    left.set_title("Analytical ring torus")
    right.set_title("Lewiner extraction   |   81$^3$ grid")
    u, t = np.meshgrid(np.linspace(0, 2*np.pi, 161), np.linspace(0, 2*np.pi, 81))
    radius = .83+.283*np.cos(t)
    normal = np.stack((np.cos(t)*np.cos(u), np.cos(t)*np.sin(u), np.sin(t)), axis=-1)
    left.plot_surface(radius*np.cos(u), radius*np.sin(u), .283*np.sin(t),
                      rstride=1, cstride=1, facecolors=illumination(normal), shade=False, linewidth=0,
                      antialiased=False, rasterized=True)
    with np.load(OUT / "torus_81.npz") as data:
        render(right, data["vertices"][outward_faces(data["faces"], rows["torus_81"])])
    save(fig, "06_torus")


if __name__ == "__main__":
    main()
