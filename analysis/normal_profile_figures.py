"""Render the current normal profile experiment in PNG and PDF."""
import numpy as np

from .checkpoint_geometry import EPS
from .normal_preactivation import even_prediction

BLUE, RED, GREEN = "#006699", "#c44812", "#007863"
DISTANCE = r"Outward normal distance $s/\epsilon_0$"


def figures(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "legend.frameon": False,
                         "axes.titlepad": 10, "axes.labelpad": 6})

    def save(fig, name):
        for ext in ("png", "pdf"):
            fig.savefig(out/f"{name}.{ext}", bbox_inches="tight", pad_inches=.15, dpi=300)
        plt.close(fig)

    with np.load(out/"profiles.npz") as data:
        x = data["s"][::2]/EPS
        y = data["phi"][:, ::2]
        ref = data["reference"][::2]
        f = data["preactivation"][:, ::2]
        g = np.linalg.norm(data["gradient"], axis=1)
    counts = [121, 241, 481]
    tables = [np.genfromtxt(out/f"metrics_{n}.csv", delimiter=",", names=True)
              for n in counts]
    metrics = tables[1]
    slope, fit = metrics["slope"], metrics["fit"]
    indices = metrics["source_rms"].argsort()[[0, len(y)//2, -1]]
    colors = GREEN, BLUE, RED
    names = "Minimum", "Median rank", "Maximum"

    fig, (ax, zoom) = plt.subplots(1, 2, figsize=(10, 4.1), layout="constrained",
                                   width_ratios=[1.4, 1])
    for panel in (ax, zoom):
        for i, color, name in zip(indices, colors, names):
            panel.plot(x, y[i], color=color, label=f"{name}  ·  ray {i}",
                       marker="o" if panel is zoom else None, ms=3.5)
        panel.plot(x, ref, "--", color=".15", lw=1.4, label="Source tanh")
        panel.set(xlabel=DISTANCE, ylabel=r"Phase $\phi$")
    ax.set_title("Neural profiles ranked by source RMS")
    ax.legend(loc="lower left", fontsize=9)
    zoom.set(title="Exterior detail", xlim=(1.13, 1.37), ylim=(-.755, -.65))
    save(fig, "01_profiles")

    delta = y-ref
    low, mid, high = np.percentile(delta, [5, 50, 95], axis=0)
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    ax.axhline(0, color=".55", lw=.8)
    ax.fill_between(x, low, high, color=BLUE, alpha=.18, label="Pointwise 5–95%")
    ax.plot(x, mid, color=BLUE, label="Pointwise median")
    ax.plot(x, delta[indices[-1]], color=RED, label=f"Largest source RMS  ·  ray {indices[-1]}")
    ax.set(title="Signed departures from the source profile", xlabel=DISTANCE,
           ylabel=r"$\phi_{\rm NN}-\phi_{\rm ref}$")
    ax.legend(loc="upper left")
    save(fig, "02_residuals")

    fig, ax = plt.subplots(figsize=(8, 4.4), layout="constrained")
    edges = np.linspace(min(slope.min(), fit.min()), max(slope.max(), fit.max()), 41)
    ax.hist(slope, bins=edges, color=BLUE, alpha=.65, label="Slope-based width")
    ax.hist(fit, bins=edges, color=RED, histtype="step", lw=2, label="Fitted tanh")
    ax.axvline(EPS, ls="--", color=".15", label=r"Source $\epsilon_0=0.0375$")
    ax.set(title="Interface widths across 4,096 directions",
           xlabel="Width parameter (solver length units)", ylabel="Direction count")
    ax.legend(loc="upper right")
    save(fig, "03_widths")

    fig, ax = plt.subplots(figsize=(5.7, 5.4), layout="constrained")
    ax.plot(edges, edges, "--", color=".3", label="Equal widths")
    ax.scatter(slope, fit, color=BLUE, alpha=.34, s=6, linewidths=0)
    ax.set(aspect="equal", title="Fitted versus slope-based interface widths",
           xlabel=r"Slope width $\epsilon_{\rm slope}$", ylabel=r"Fitted width $\epsilon_{\rm fit}$")
    ax.legend(loc="lower right")
    save(fig, "04_width_comparison")

    fig, (ax, folded) = plt.subplots(1, 2, figsize=(10, 4.1), layout="constrained")
    ax.hist(metrics["odd_max"], bins=40, color=BLUE, edgecolor="white", lw=.5)
    ax.set(title="Odd symmetry across directions", ylabel="Direction count",
           xlabel=r"$\max_s\,|\phi(s)+\phi(-s)|$")
    # Reflect each side to positive phase to expose the small asymmetry.
    odd = y+y[:, ::-1]
    extremes = odd.min(axis=1).argmin(), odd.max(axis=1).argmax()
    for i, color in zip(extremes, (RED, BLUE)):
        folded.plot(x, y[i, ::-1], color=color, label=rf"Ray {i}   $\phi(-s)$")
        folded.plot(x, -y[i], "--", color=color, label=rf"Ray {i}   $-\phi(s)$")
    folded.set(title="Largest signed departures from odd symmetry",
               xlabel=r"Distance $s/\epsilon_0$", ylabel="Reflected phase",
               xlim=(1.6, 1.8), ylim=(.792, .865))
    folded.legend(loc="lower right", fontsize=8)
    save(fig, "05_symmetry")

    fig, axes = plt.subplots(2, 2, figsize=(9, 6), layout="constrained")
    fig.suptitle("Sensitivity of direction means to normal sampling")
    for ax, key, label, scale in zip(
            axes.flat, ("source_rms", "fit_rms", "odd_max", "fit"),
            ("Source RMS", "Fitted RMS", "Mean of per-profile maximum\ndepartures from odd symmetry",
             "Fitted width"),
            (1e3, 1e3, 1e3, 1e9)):
        values = np.array([t[key].mean() for t in tables])
        if key == "fit":
            values = values - values[-1]
            label = "Fitted width minus 481-point mean"
        ax.plot(counts, scale*values, "o-", color=BLUE)
        ax.set(xticks=counts, xlabel="Samples per normal", title=label,
               ylabel=rf"Mean ($\times 10^{{-{int(np.log10(scale))}}}$)")
        ax.ticklabel_format(axis="y", useOffset=False)
        ax.grid(axis="y", color=".9")
    save(fig, "06_sampling_convergence")

    rays = [2438, 2449, 2761]
    s = x*EPS
    even = (y+y[:, ::-1])/2
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained", sharey=True)
    for ax, i in zip(axes, (2761, 2438)):
        odd = (y[i]-y[i, ::-1])/2
        residual = odd+np.tanh(s/(np.sqrt(2)*fit[i]))
        ax.axhline(0, color=".7", lw=.8)
        ax.plot(x, 1e3*even[i], color=BLUE, label=r"Even $p_{\rm even}$")
        ax.plot(x, 1e3*residual, "--", color=RED, label=r"Odd $p_{\rm odd}-T_{\rm fit}$")
        ax.set(title=f"Ray {i}   ·   {metrics['even_fraction'][i]:.1%} even share",
               xlabel=DISTANCE)
    axes[0].set_ylabel(r"Phase residual ($\times 10^{-3}$)")
    axes[0].legend(loc="lower left")
    fig.suptitle("Components of the fitted profile residual")
    save(fig, "07_residual_decomposition")

    predicted = even_prediction(s, g[rays], metrics["F_nn"][rays])
    for show_even in (False, True):
        fig, panels = plt.subplots(2, 3, figsize=(12, 6), layout="constrained", sharex=True,
                                   height_ratios=[1.35, 1])
        if show_even:
            fig.suptitle("Even phase component and quadratic prediction")
            labels = ("Measured", "Quadratic prediction")
            panels[0, 0].set_ylabel(r"Even phase ($\times 10^{-3}$)")
            panels[1, 0].set_ylabel(r"Measured minus predicted ($\times 10^{-4}$)")
        else:
            fig.suptitle("Final-layer preactivation along fixed outward normals")
            labels = (r"Direct $f(s)$", r"Linear $-g s$")
            panels[0, 0].set_ylabel(r"Preactivation $f$")
            panels[1, 0].set_ylabel(r"Departure $f(s)+g s$")
        for j, i in enumerate(rays):
            top, lower = panels[:, j]
            if show_even:
                measured, model = even[i], predicted[j]
                peak = metrics["predicted_peak_s"][i]/EPS
                for sign in (-1, 1):
                    top.axvline(sign*peak, color=".4", ls=":", lw=1,
                                label=r"Predicted $\pm s_*$" if sign > 0 else None)
            else:
                measured, model = f[i], -g[i]*s
            scale = 1e3 if show_even else 1
            top.plot(x, scale*measured, color=BLUE, lw=2.2, label=labels[0])
            top.plot(x, scale*model, "--", color=RED, lw=1.6, label=labels[1])
            top.set_title(f"Ray {i}")
            lower.axhline(0, color=".65", lw=.8)
            lower.plot(x, (1e4 if show_even else 1)*(measured-model), color=GREEN)
            lower.set(xlabel=DISTANCE, xticks=range(-6, 7, 2))
        fig.legend(*panels[0, 0].get_legend_handles_labels(), loc="outside lower center",
                   ncols=3)
        save(fig, "09_even_approximation" if show_even else "08_preactivation")


if __name__ == "__main__":
    from .normal_profiles import OUT

    figures(OUT)
