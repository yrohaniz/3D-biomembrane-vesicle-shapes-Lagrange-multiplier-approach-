# Neural Vesicle Solver

**Physics-informed neural networks for three-dimensional membrane shape optimization**

[Research paper](https://doi.org/10.1039/D4SM00482E) · [Project website](https://yrohaniz.github.io/projects/neural-vesicle-solver/) · [Baseline validation](BASELINE_VALIDATION.md) · [MIT license](LICENSE)

How does a lipid bilayer vesicle change shape when its enclosed volume decreases at fixed surface area?
This PyTorch solver searches for equilibrium shapes by minimizing a phase-field approximation of the Helfrich bending energy.
A neural network maps each spatial point to a scalar field. Its zero level set represents the membrane.

The network learns from the energy and geometric constraints directly, without labeled examples of vesicle shapes.
The original solver and both checkpoints are unchanged from the annotated Git tag `original-public-baseline`.

**What you can verify today** — Run the pretrained model on CPU and reproduce seven numerical tests.
These checks cover checkpoint predictions and independent differentiation examples.
The checkpoint's geometry, physical accuracy and training convergence remain unverified.

## Try the pretrained model

### Set up the CPU environment

```powershell
git clone https://github.com/yrohaniz/3D-biomembrane-vesicle-shapes-Lagrange-multiplier-approach-.git neural-vesicle-solver
cd neural-vesicle-solver
```

For a new Windows environment, the proposed setup is

```powershell
conda env create -f environment.yml
conda activate vesicle-baseline
```

If the environment already exists, run only the activation command.
The [environment specification](environment.yml) pins direct dependencies, including Python 3.11.18 and PyTorch 2.15.0+cpu.
The [package inventory](environment-snapshot.csv) records the installed versions from the Windows baseline.
Fresh environment creation has yet to be tested.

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

## Numerical validation

Run the tests from the repository root in the activated environment.

```powershell
python -m pytest -q -s -x tests
```

All seven tests passed on Windows using CPU float64 arithmetic.
The [checkpoint test](tests/test_checkpoint.py) verifies the CPU file hash, tensor precision, strict loading and eight reference predictions from the original network.
The [derivative tests](tests/test_derivatives.py) use analytical examples and separate 3–2–1 networks. They do not exercise the original solver's differentiation routines.

| Comparison | Maximum absolute discrepancy |
| --- | ---: |
| Polynomial gradient, Hessian and Laplacian vs. analytical values | 0 |
| Batched gradient and Laplacian vs. analytical values | 0 |
| Parameter derivative through spatial derivatives vs. analytical value | 0 |
| Test network gradient vs. centered differences | 1.398437e-11 |
| Test network Laplacian vs. centered differences | 4.197905e-8 |
| Parameter gradient of the mean squared Laplacian vs. centered differences (h = 1e-6) | 3.143822e-12 |
| CPU checkpoint predictions vs. stored reference values | 0 |

The [validation report](BASELINE_VALIDATION.md) gives the step sizes, tolerances, checkpoint provenance and full-precision predictions.
The discrepancies measure agreement with the listed references. They provide no error bounds for a computed vesicle shape or bending energy.

### Windows troubleshooting

If pytest reports permission errors for its default temporary directory or `.pytest_cache`, run these commands in PowerShell to use a fresh temporary directory and disable the optional cache provider.

```powershell
$pytestTemp = Join-Path $env:TEMP ("vesicle-pytest-" + [guid]::NewGuid().ToString())
python -m pytest -q -s -x tests --basetemp "$pytestTemp" -p no:cacheprovider
```

This workaround leaves the numerical calculations and validation criteria unchanged.

## Planned work

- Check the original solver's spatial derivatives and numerical integration against independent references.
- Reconstruct the zero level set and quantify its geometry.
- Benchmark bending energy, area, volume and centering against physical reference cases.
- Separate the model, integration and optimization code into modules and investigate computational performance.

## Publication

Y. Rohanizadegan, H. Li and J. Z. Y. Chen (2024).
[Neural-network-based solver for vesicle shapes predicted by the Helfrich model](https://doi.org/10.1039/D4SM00482E).
*Soft Matter* **20**(27), 5359–5366. DOI 10.1039/D4SM00482E.

## Author and license

[Yousef Rohanizadegan](https://yrohaniz.github.io/) · [GitHub](https://github.com/yrohaniz)

Distributed under the [MIT License](LICENSE).
