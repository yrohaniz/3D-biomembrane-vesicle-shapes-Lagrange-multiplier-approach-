# Neural Vesicle Solver

**Physics-informed neural networks for three-dimensional membrane shape optimization**

[Research paper](https://doi.org/10.1039/D4SM00482E) · [Project website](https://yrohaniz.github.io/projects/neural-vesicle-solver/) · [Try the pretrained model](#try-the-pretrained-model) · [Baseline validation](BASELINE_VALIDATION.md) · [Scientific validation](SCIENTIFIC_VALIDATION.md) · [MIT license](LICENSE)

**How does a lipid bilayer vesicle change shape when its enclosed volume decreases at fixed membrane area?**

This project implements a physics-informed neural solver for three-dimensional vesicle shape optimization using a phase-field formulation of the Helfrich bending energy. A fully connected neural network with 301 trainable parameters represents the continuous phase field, whose zero-level surface defines the membrane geometry.

The network learns directly from the energy functional and geometric constraints without requiring labeled examples of equilibrium shapes.

The repository includes the original research implementation, pretrained checkpoints, independent analytical differentiation, three-dimensional surface reconstruction and a reproducible numerical validation framework.

<p align="center">
  <img src="docs/figures/neural-vesicle-reconstruction.png" width="460" alt="Orthographic view of the smooth, elongated vesicle reconstructed from radial crossings of the zero level">
</p>

*Radial reconstruction of the zero-level surface of the original pretrained CPU checkpoint. Shading illustrates geometry and carries no physical measurement.*

## Computational capabilities

- **Scientific machine learning** — PyTorch maps any spatial point to a scalar phase value, positive inside the vesicle and negative outside.
- **Automatic differentiation** — First and second spatial derivatives describe how the field varies. Parameter sensitivities drive energy minimization.
- **Computational geometry** — Radial integration and Cartesian marching cubes recover surface geometry, with mesh topology checks and volume moments.
- **Numerical analysis** — Analytical benchmarks, quadrature refinement, Richardson extrapolation and floating-point sensitivity studies quantify numerical discrepancies.
- **Scientific software verification** — 85 automated tests cover checkpoint integrity, differentiation and geometric reconstruction.

## One checkpoint, two reconstructions

How closely do two independent geometric methods agree on the same neural field?

- **Radial quadrature (GL96)** locates zero crossings along 96 × 192 directions and integrates over solid angle. Each sampled ray crossed the interface once.
- **Cartesian marching cubes** extracts triangles from a regular grid without assuming a single crossing per ray. Triangle areas and signed tetrahedral moments give the measurements independently of the radial data.

| Quantity | GL96 | 401³ grid | Relative difference |
|---|---:|---:|---:|
| Surface area | 12.83889469 | 12.83866861 | 0.001761% |
| Enclosed volume | 4.25719124 | 4.25704838 | 0.003356% |
| Geometric reduced volume | 0.98414228 | 0.98413525 | 0.000714% |
| Major semi-axis | 1.18002759 | 1.18001264 | 0.001267% |
| Intermediate semi-axis | 0.95226362 | 0.95225337 | 0.001076% |
| Minor semi-axis | 0.90507329 | 0.90506403 | 0.001023% |

Differences use the absolute gap divided by GL96 before rounding. Lengths, areas and volumes use solver units. **Geometric reduced volume** $v = 6\sqrt{\pi}V/A^{3/2}$ compares the enclosed volume with that of a sphere of equal area. It is measured from the zero level, independently of the prescribed optimization constraint.

The finest mesh has **340,510 vertices and 681,016 triangles** forming one connected, closed combinatorial two-manifold with Euler characteristic 2 and genus zero. Self-intersections have not been independently excluded.

<p align="center">
  <img src="docs/figures/geometric-convergence.png" width="820" alt="Relative discrepancies in area, volume and reduced volume decrease as the Cartesian grid increases from 51 to 401 samples per axis">
</p>

*At the finest Cartesian refinement, all three quantities show approximately second-order convergence against GL96.*

Agreement between these reconstructions does not establish physical equilibrium, accuracy of the diffuse-interface functionals or training convergence.

### Shape and orientation

The covariance tensor of the enclosed volume, centered at its centroid and normalized by volume, defines a **moment-equivalent ellipsoid**. Its semi-axes summarize how the volume is distributed along three principal directions. Both methods place the major axis about **12.24° from the y-axis**.

<p align="center">
  <img src="docs/figures/principal-axes.png" width="760" alt="The vesicle with its centroid and three principal axes, alongside an orange wireframe ellipsoid matching its normalized second moments">
</p>

*The ellipsoid matches second moments. Its surface can differ locally from the neural interface.*

<p align="center">
  <img src="docs/figures/ellipsoid-deviation.png" width="760" alt="Opposite views of the vesicle showing red outward and blue inward radial deviations from the equivalent ellipsoid on a symmetric colour scale">
</p>

*Signed radial deviation* $\Delta R = R_{\mathrm{NN}} - R_{\mathrm{ell}}$. Red indicates that the neural surface lies farther from the origin, blue indicates it lies closer and white marks coincident radii. The solid-angle-weighted RMS deviation is **0.00956 solver length units**. This compares intersections on the same ray and does not measure the shortest Euclidean distance between surfaces.

## Original scientific implementation

In [phase_field_nn_v3.py](phase_field_nn_v3.py), `PhaseFieldNet` represents one continuous field with **301 trainable parameters**, including biases.

| Layer | Inputs → outputs | Activation | Parameters |
| --- | ---: | --- | ---: |
| Hidden 1 | 3 → 20 | Sigmoid | 80 |
| Hidden 2 | 20 → 10 | Sigmoid | 210 |
| Phase field | 10 → 1 | Tanh | 11 |

Each optimization step couples the neural field to the membrane model.

1. Evaluate the field on an evenly spaced Cartesian grid. PyTorch automatic differentiation supplies the squared gradient magnitude and the Laplacian.
2. Integrate the bending energy, surface area and volume densities by multiplying each grid average by the domain volume.
3. Add Lagrange multiplier terms for deviations from the target area and volume. A third term uses the sum of squared first moments of the volume density to center the vesicle at the origin.
4. Update the network parameters with Adam using AMSGrad and update the multipliers by gradient ascent.

The original script fixes the target area and uses a command-line index to select the target volume.
Its default training path loads the [GPU checkpoint](saved_model_0/prime_PhaseField_150000Epoch_gpu.pt) and configures 80,001 epochs on a 184 × 184 × 184 grid.
Full training and GPU execution are outside the CPU baseline.

The later [analysis modules](analysis/) and [verification tests](tests/) evaluate the saved model without training it. The original solver and both checkpoints are unchanged from the annotated tag `original-public-baseline`.

## Numerical verification

| Test group | Tests | What they check |
|---|---:|---|
| Original baseline | 7 | Checkpoint hash, double precision, reference predictions and independent derivative examples |
| Original solver differentiation | 8 | Manufactured fields, finite differences, parameter sensitivities and an independent [NumPy chain rule](tests/numpy_phase_field.py) |
| Radial characterization | 6 | Known crossings, translated shapes and detection of missing or multiple roots |
| Radial integration and geometry | 30 | Sphere, spheroid and ellipsoid benchmarks, quadrature weights and geometric moments |
| Cartesian mesh and diagnostics | 34 | Exact polyhedra, implicit surfaces including a ring torus, winding, topology and numerical diagnostics |

**Why local precision matters.** On the 401³ mesh, 23 faces had a normal cosine below 0.99 against the continuous field. Together they covered only $1.38 \times 10^{-9}$ of the total area. For the worst triangle, emulating float32 coordinate rounding reproduced the **52.42°** angular discrepancy. Independent float64 interpolation on the same edges gave **0.023°**. The cause of the other 22 outliers remains unresolved.

See [scientific validation](SCIENTIFIC_VALIDATION.md) for derivations, convergence tables and limitations, and [baseline validation](BASELINE_VALIDATION.md) for checkpoint provenance and full-precision predictions.

## Try the pretrained model

### Set up the CPU environment

Run these commands in a Miniforge PowerShell session.

```powershell
git clone https://github.com/yrohaniz/3D-biomembrane-vesicle-shapes-Lagrange-multiplier-approach-.git neural-vesicle-solver
cd neural-vesicle-solver
```

```powershell
conda env create -f environment.yml
conda activate vesicle-baseline
python -m pytest -q tests
```

If the environment exists, skip creation. **vesicle-baseline** runs 51 non-mesh tests. Without scikit-image, pytest reports one optional module skip.

### Evaluate three points without training

Run this Python example from the repository root. It imports the network class and loads the [CPU checkpoint](saved_model_0/prime_PhaseField_150000Epoch_cpu.pt) in double precision.

```python
import torch
from phase_field_nn_v3 import PhaseFieldNet

model = PhaseFieldNet().double()

state = torch.load(
    "saved_model_0/prime_PhaseField_150000Epoch_cpu.pt",
    map_location="cpu",
    weights_only=True,
)

model.load_state_dict(state, strict=True)
model.eval()

points = torch.tensor(
    [
        [0.0, 0.0, 0.0],
        [0.5, 0.0, 0.0],
        [1.0, 0.0, 0.0],
    ],
    dtype=torch.float64,
)

with torch.inference_mode():
    phase_field = model(points)

print(phase_field)
```

The three rows correspond to points along the positive x-axis, starting at the origin.
With PyTorch's default display precision, the expected output is

```text
tensor([[ 1.0000],
        [ 1.0000],
        [-0.8297]], dtype=torch.float64)
```

The first two values round to 1.0000. The sign change between the last two samples indicates a zero crossing along this line.
Samples at the same radius in different directions can have opposite signs, so these values alone cannot establish a spherical interface.

### Reproduce the geometric analysis

Clone the baseline into **vesicle-geometry** for the extended analysis and all 85 tests. If the prepared environment already exists, start with activation and skip installation.

```powershell
conda create -n vesicle-geometry --clone vesicle-baseline
conda activate vesicle-geometry
python -m pip install -r requirements-geometry.txt
python -m pip check
python -m pytest -q tests
```

Run from the repository root. The first two modules reproduce the radial characterization and moments. The Cartesian extraction writes the archives used by the last two modules. Generated results go to the ignored `outputs/` directory.

```powershell
$env:MPLCONFIGDIR = Join-Path $PWD "outputs\mpl"
python -m analysis.checkpoint_geometry
python -m analysis.radial_geometry
python -m analysis.mesh_geometry
python -m analysis.mesh_diagnostics
python -m analysis.mesh_figures
```

<details>
<summary>Windows troubleshooting for pytest permissions</summary>

If pytest reports permission errors for its default temporary directory or `.pytest_cache`, run these commands in PowerShell to use a fresh temporary directory and disable the optional cache provider.

```powershell
$pytestTemp = Join-Path $env:TEMP ("vesicle-pytest-" + [guid]::NewGuid().ToString())
python -m pytest -q -s -x tests --basetemp "$pytestTemp" -p no:cacheprovider
```

This workaround leaves the numerical calculations and validation criteria unchanged.

</details>

Both validation environments were tested on Windows with Python 3.11.18 and PyTorch 2.15.0+cpu. Fresh environment creation has not been verified. The historical research environment is undocumented.

## Repository guide

| Location | Contents |
|---|---|
| [Original solver](phase_field_nn_v3.py) · [Pretrained checkpoints](saved_model_0/) | Research implementation and CPU/GPU model weights |
| [Analysis](analysis/) · [Tests](tests/) | Reconstruction, diagnostics and automated verification |
| [Baseline environment](environment.yml) · [Package inventory](environment-snapshot.csv) · [Geometry dependencies](requirements-geometry.txt) | Pinned validation environments and recorded baseline versions |
| [Baseline report](BASELINE_VALIDATION.md) · [Scientific report](SCIENTIFIC_VALIDATION.md) · [Selected figures](docs/figures/) | Methods, measurements and supporting evidence |

## Open research questions

- How does the full phase-field profile vary along membrane normals?
- How accurately can local mean and Gaussian curvature be recovered?
- How do diffuse-interface area and volume integrals compare with geometric measurements?
- How accurately does the solver reproduce Helfrich bending-energy benchmarks?
- How reliably does optimization converge and enforce the area and volume constraints?
- How well do the geometric findings generalize to additional checkpoints and morphologies?

## Publication

Y. Rohanizadegan, H. Li and J. Z. Y. Chen (2024).
[Neural-network-based solver for vesicle shapes predicted by the Helfrich model](https://doi.org/10.1039/D4SM00482E).
*Soft Matter* **20**(27), 5359–5366. DOI 10.1039/D4SM00482E.

## Author and license

[Yousef Rohanizadegan](https://yrohaniz.github.io/) · [GitHub](https://github.com/yrohaniz)

Distributed under the [MIT License](LICENSE).
