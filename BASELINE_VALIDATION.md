# Phase I baseline validation

Validated on 2026-12-17 on branch `feature/baseline-validation`. The tag
`original-public-baseline` and HEAD both resolved to
`ba3097a3cf23ee6a12d6b3d611e193436a6a9079`. The original solver and both
checkpoints matched this revision before and after validation.

## Environment and reproducibility

The current validation host runs Windows 11 on an Intel Core Ultra 7 255H
with 32 GB RAM. Miniforge with Conda 26.9.4 manages `vesicle-baseline`.
Python 3.11.18, PyTorch 2.15.0+cpu, NumPy 2.4.6, Matplotlib 3.11.2 and
pytest 9.2.0 were verified. PyTorch reported no CUDA build and
`pip check` found no broken requirements. The historical research environment,
including its dependency versions and training hardware, is undocumented.

- `environment.yml` pins the interpreter and direct tools for repeatable CPU
  comparisons. The official PyTorch CPU wheel index supplies the exact
  `+cpu` build. Keep the suffix even when pip also searches PyPI.
- `environment-snapshot.csv` records all 43 installed Conda and pip entries
  from `conda list -n vesicle-baseline --json`, retaining name, version,
  build and channel. All 28 Python distributions matched the inventory.
  The pypi label indicates pip management and does not identify a wheel URL.
  This inventory helps diagnose dependency drift. It is not a hash lock.
- `.gitignore` keeps editor settings, caches, local environments and generated
  runs out of source control while preserving the two baseline artifacts.
  Ignore rules cannot prevent the training script from overwriting files.
- This report links the measurements to the source revision and artifacts so
  a future change can be checked against the same evidence.

For a fresh Windows environment only, the proposed recreation commands are
below. Recreation was not tested. Transitive versions may differ and require
comparison with the snapshot. If the exact CPU wheel is unavailable, stop.

```powershell
conda env create -f environment.yml
conda activate vesicle-baseline
python -c "import torch; assert torch.__version__ == '2.15.0+cpu' and torch.version.cuda is None"
python -m pip check
```

In the existing activated environment, run from the repository root.

```powershell
python -m pytest -q -s -x tests --durations=10
```

All seven tests passed in 16.75 s by pytest's timer. The checkpoint call
took 12.51 s including imports. The new parameter test took 0.10 s.

## Independent spatial differentiation

`tests/test_derivatives.py` isolates PyTorch differentiation from the solver's
global state. For f = x^3 + 2y^2 - z^4 + xyz, the gradient is
(3x^2 + yz, 4y + xz, -4z^3 + xy). The Hessian diagonal is (6x, 4, -12z^2)
and its xy, xz and yz entries are z, y and x. The trace is 6x + 4 - 12z^2.
For a trainable scalar a multiplying f as a^2 f, differentiating the trace
with respect to a gives 2a times the trace for f. This checks that spatial
second derivatives remain connected to the parameter graph. Summing outputs
before differentiation relies on independent samples in the batch.

| Float64 check | Measured maximum absolute error | Absolute tolerance |
| --- | ---: | ---: |
| Polynomial gradient | 0 | 1e-12 |
| Full Hessian | 0 | 1e-12 |
| Laplacian | 0 | 1e-12 |
| Batch gradient | 0 | 1e-12 |
| Batch Laplacian | 0 | 1e-12 |
| Parameter derivative | 0 | 1e-12 |
| Smooth network gradient | 1.398437e-11 | 1e-9 |
| Smooth network Laplacian | 4.197905e-8 | 2e-7 |

Relative tolerance is zero throughout. The polynomial allowance covers
roundoff in a few operations on order-one inputs, including exact zeros.
Zero observed difference means agreement at the tested precision.
For the fixed 3-2-1 tanh network, centered differences use h = 1e-5 for
the gradient and h = 1e-4 for the sum of diagonal second differences.
Truncation scales as h^2. For float64 epsilon about 2.22e-16, cancellation
scales as epsilon/h and epsilon/h^2 respectively. The thresholds allow for
stencil coefficients and accumulation across three axes at these scales.

## Independent network parameter differentiation

For a fixed CPU float64 3-2-1 network with sigmoid hidden units and tanh
output, J is the mean squared spatial Laplacian over three asymmetric points.
J was 1.297003246e-2. The smallest absolute parameter derivative was
3.724028e-3, so relative errors are meaningful for all 11 weights and biases.
Each centered difference uses two fresh copies of the parameters with one
scalar shifted by ±h. Spatial autograd remains active in both evaluations.
Only the parameter derivative is independently approximated here. The
spatial checks above provide separate evidence. Neither experiment tests
the original solver's derivative implementation.

| h | Max absolute error | Max relative error vs autograd | Absolute tolerance |
| ---: | ---: | ---: | ---: |
| 1e-4 | 2.796281e-10 | 3.128503e-8 | 1.002220e-8 |
| 1e-5 | 3.182579e-12 | 2.871000e-10 | 3.220446e-10 |
| 1e-6 | 3.143822e-12 | 6.954181e-10 | 2.221446e-9 |

Each absolute error must be at most h² + 10 epsilon/h + 1e-7 times
the absolute autograd derivative (only the last term scales with the
derivative). The first two terms budget unit-scale centered truncation
and cancellation with a tenfold margin for accumulated arithmetic.
The relative allowance is ten times the largest h² for smooth order-one
parameters. These are scale estimates for this fixture. The first step
reduction cut maximum absolute error about 88-fold. At 1e-6 it leveled
off and relative error increased, consistent with cancellation.

## Checkpoint provenance and observations

Both files were introduced in `a63465bde3e9ea25af9a0a44e661d52f0851f80b`.
The original README describes spherical initial data. The 150000Epoch labels
come from the filenames. Training history has not been independently verified.

| File under saved_model_0 | SHA-256 of working file and tagged blob |
| --- | --- |
| prime_PhaseField_150000Epoch_cpu.pt | `c65921c6cb42cb32a8852351883878dbd7141fa42d74e7481f59fc796a308853` |
| prime_PhaseField_150000Epoch_gpu.pt | `10a6515b75a83bd31e3972f3a4f58f78a67eec2bbb941251596eb7334792cd66` |

The tagged Git blobs are the verified integrity references. No historical
audit comparison is claimed. The GPU checkpoint was never loaded.
The solver matched its tagged blob byte for byte (SHA-256
`3269660d8c1e4d1856bc1ac4e525dbd9fae39c8e8803cbea1f4104323d3ca0c0`).
Static inspection before import found imports and definitions at module scope.
The main guard encloses argument processing, dtype changes, directory creation,
model setup and training. Importing pyplot can attempt to cache fonts.
The checkpoint test directs that cache to pytest's temporary directory.

`tests/test_checkpoint.py` checks artifact integrity and compatibility with
the original PhaseFieldNet. It hashes the same bytes passed to torch.load
with `weights_only=True` and `map_location="cpu"`. Loading failures propagate.
The test checks native tensors before strict loading into the double-precision
model, avoiding silent precision conversion. All six were finite CPU float64.
After strict loading, the named parameters matched the checkpoint keys.
All six remained finite CPU float64 and exactly equaled their source tensors.

| Weight | Shape | Bias | Shape |
| --- | --- | --- | --- |
| hidden0.0.weight | (20, 3) | hidden0.0.bias | (20,) |
| hidden1.0.weight | (10, 20) | hidden1.0.bias | (10,) |
| out.0.weight | (1, 10) | out.0.bias | (1,) |

The model has 80 + 210 + 11 = 301 trainable parameters. In evaluation mode
all eight predictions were finite and in the closed tanh range [-1, 1].
The recorded values below are numerical regression references. Maximum
absolute error was zero. An absolute tolerance of 1e-12 with zero relative
tolerance allows small CPU differences in reductions and nonlinear functions
on the bounded output scale.

| (x, y, z) | Field |
| --- | ---: |
| (0, 0, 0) | 0.9999999641386558 |
| (0.5, 0, 0) | 0.9999980678212697 |
| (1, 0, 0) | -0.8296806442638678 |
| (-1, 0, 0) | -0.8537248020433256 |
| (0, 1, 0) | 0.9949746783381828 |
| (0, 0, 1) | -0.9120665831606458 |
| (0.6, -0.8, 0) | 0.4902924829608742 |
| (1.5, 0, 0) | -0.9999997468374678 |

Equal-radius samples at radius one differ substantially, including in sign.
These point values are observations, not physical acceptance criteria.
They cannot establish the shape or accuracy of the interface. The independent
tests do not exercise the original derivative helpers, quadrature, energy,
constraints, optimization or convergence. No grid, training or GPU run was used.

## Historical context

The original initialization aimed to approximate a spherical vesicle.
The researcher recalls progressively slower minimization near reduced
volume one as normalized bending energy approached the theoretical
spherical value from above. They recall values around 1.01213, with
further improvements sometimes mainly in the fourth or fifth decimal
place. This recollection establishes no measured energy, training history
or convergence result for this checkpoint. It may describe a slightly
elongated or otherwise imperfect near-spherical vesicle. Its geometry,
reduced volume, area, volume, bending energy and convergence remain
unverified. Regression requires neither symmetry nor a radius-one interface.
