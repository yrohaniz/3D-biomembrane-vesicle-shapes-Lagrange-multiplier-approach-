# Phase II-A — Original spatial differentiation

On feature/scientific-validation at 7cdf0a0714dbe4eada2690074da0a456c32b4feb,
the initial tree was clean. Raw Git blob IDs matched original-public-baseline
for phase_field_nn_v3.py (d2b0feda), CPU (c7b6c48c) and GPU (ad977c0a).
Use git hash-object --no-filters to preserve the source's CRLF bytes.

## Audit of phase_field_nn_v3.py

Shapes below assume N independent 3D points. Unless noted, operations inherit
device, precision and ambient gradient mode. No routine explicitly passes
retain_graph. The guarded main block (427–428, 473–484) selects the device,
sets float64, constructs global n_net, initializes or loads parameters and
creates Adam. Import skips this setup. Tests temporarily bind n_net via
monkeypatch and restore the CPU RNG. No training code ran.

| Location | Operation, shapes and dependencies |
|---|---|
| PhaseFieldNet.__init__ and forward 11–42 | Each row passes through affine layers 3 → 20 → 10 → 1 with sigmoid, sigmoid, tanh. Output φ is N×1. Inputs must match model dtype/device. Trainable parameters require gradients by default. No solver globals. |
| auto_diff 57–68 | Computes ∂sum(y)/∂x with an all-ones seed matching y (N×1 or N). Returns N×3 for tracked x of that shape. create_graph=True also defaults retain_graph to true, enabling repeated derivatives and parameter propagation. No solver globals. |
| phi_dphi_d2phi 71–100 | Enables gradients on r (N×3), calls global n_net, then optionally computes g = ∇φ and q = Σᵢ gᵢ². Differentiates each gᵢ and sums matching diagonal entries Hᵢᵢ of H = ∇²φ to give L = Δφ. Returns φ, q, L as N×1 each. Omitted derivatives are empty default tensors. Clears r.requires_grad on normal return. |
| bending_energy_density 103–113, surface_density 116–125, volume_density 128–135 | Rowwise N×1 outputs from (φ,L,ε,c₀), (φ,q,ε), and (1+φ)/2 respectively. Scalar constants use default tensor settings. No solver globals or graph breaks. |
| integrate_func 45–54 | Reduces N×1 values to a scalar via weighted sum scaled by integrated weight / N. Uses NumPy float64 for N. No solver globals. |
| train_phasefield_net 137–209 | Clears optimizer gradients, requests both derivatives, forms scalar bending cost plus area, volume and squared first-moment constraints with 1×3 multipliers. Uses n_net, eps, c_zero, r_min, r_max, dim, A_0, V_0 and eta. cost_val.backward() accumulates parameter-shaped gradients with default graph release and no higher parameter graph. Optimizer step precedes detached multiplier increments. Returns scalar cost, φ, q, three scalar integrals and three scalar multiplier views. |
| fixed_pt_training 212–267 | Moves and permutes N×3 points on device, calls the above with global func_optimizer and local multipliers, detaches scalar histories and saves n_net. No separate differentiation. |
| evenly_spaced_r 340–382 and evenly_spaced_integration 384–402 | Grid from global bounds, mesh_size, num_spatial_pts and dim. Diagnostic uses both derivatives and the same density and reduction path with eps and c_zero, prints scalars and returns 0. No backward. |
| Main inference 506–518 | CPU n_net on individual 1×dim points under no_grad, storing scalar values in a grid. No spatial graph. |

**Demonstrated API limitations.** Calling second=True alone indexes the
one-dimensional empty gradient placeholder and raises IndexError, leaving
r.requires_grad true. A successful first-only call clears even a previously
true flag. Both scientific callers request both flags together.

**Inspection only.** Clearing the flag assumes leaf coordinates. Batch coupling
would make the summed derivative include cross-row terms. Constant first
derivatives may lack a graph for second differentiation. The original network
is row-independent and smooth. Review whether the API should imply first when
second is requested and preserve caller flags on all exits.

## Experiments and acceptance

tests/test_original_differentiation.py calls the original functions directly.
For (0.2,−0.4,0.6), (−0.7,0.3,0.1), (0.9,0.5,−0.2) and the origin,
the manufactured field f = x³ + 2y² − z⁴ + xyz has gradient
(3x²+yz, 4y+xz, −4z³+xy), Hessian diagonal (6x,4,−12z²) and
xy,xz,yz entries z,y,x. Maximum absolute error was 8.88e−16 for the full
Hessian and zero for φ, g, q and L. Signed gradients and Hessians agreed
exactly with Phase I helpers. Direct AD comparisons allow 1e−12 absolute
for float64 operation ordering and near-zero components.

The same batch used CPU seed 73 and the original default initialization
converted to double before evaluation. Centered differences use opposite
axis offsets divided after subtraction by 2h, and sum second differences
(φ₊ − 2φ + φ₋)/h². The wrapper q matched the signed gradient norm squared
exactly. For J = mean(L²) = 3.572884e−7, we checked the first weight and
first bias entry of each layer (6 of 301 parameters). Only temporary writes
and restoration disable gradients. Each perturbed J rebuilds the spatial
graph. Minimum absolute sensitivity was 1.368665e−7.

| Quantity | h | Max absolute | Max relative to AD |
|---|---:|---:|---:|
| g | 2e−4 | 4.09547e−12 | 2.17220e−9 |
| g | 1e−4 | 1.42560e−12 | 8.14411e−10 |
| L | 2e−4 | 6.89987e−9 | 3.55496e−5 |
| L | 1e−4 | 3.21745e−8 | 2.07928e−4 |
| ∂J/∂θ | 1e−4 | 1.59005e−14 | 1.16175e−7 |
| ∂J/∂θ | 1e−5 | 1.70546e−16 | 1.24607e−9 |

Both steps must pass. Absolute limits of 1e−10 for g and 2e−7 for L
allow second-order truncation for this smooth low-amplitude network and
roundoff scaling as machine epsilon divided by h and h² respectively.
The smaller step increases trace cancellation. Parameter limits are
1e−15 + 1e−6 |AD| to allow subtraction of close objectives and second-order
truncation while resolving all six sensitivities.

The Phase I SHA-256 check precedes weights_only CPU loading of the same
bytes into a double model with strict keys and exact parameter equality.
At (0,0,0), (1.5,0,0), (0.935,0,0), (0.6,−0.8,0), (−0.75,0.35,−0.2),
φ was approximately +1, −1, 0.03091, 0.49029, 0.91375. These sample
interior, exterior and transition values by phase alone. Independent
single-point torch.func.jacrev and hessian references gave maximum absolute
errors 1.60e−14 (g), 5.97e−13 (q), 6.47e−13 (L). Saturation makes relative
errors unreliable. Both paths share PyTorch. These checks leave geometry,
quadrature, physical constraints and full Helfrich optimization unverified.

## Independent analytical reference

The NumPy implementation in tests/numpy_phase_field.py evaluates the full
3–20–10–1 network from separate float64 copies of the six parameter arrays.
It uses neither the solver forward pass nor any differentiation library or
finite differences. The tests use PyTorch separately to construct the original
model, load the verified checkpoint and evaluate the solver.

For seed 73, the fixture creates default Linear parameters in **float32**
and converts them to float64 before evaluation. This preserves the earlier
experiment and its initial rounding. The training entry point sets float64
before construction and calls init_weights. The CPU checkpoint already
contains float64 values. All comparisons use float64 on CPU.

### Derivation and array convention

For N points and K features, values and Laplacians have shape (N,K).
The Jacobian (N,K,3) stores x, y, z partials along its last axis. Each
input row starts with its coordinates, the 3×3 identity Jacobian and three
zero Laplacians. For weights of shape (M,K) and bias (M,), linearity gives
the following expressions per point.

$$
a_j=\sum_k W_{jk}z_k+b_j,\qquad
\nabla a_j=\sum_k W_{jk}\nabla z_k,\qquad
\Delta a_j=\sum_k W_{jk}\Delta z_k.
$$

Differentiating each first partial of the activation once more along
the same axis and summing yields

$$
\nabla z_j=f'(a_j)\nabla a_j,\qquad
\Delta z_j=f''(a_j)\|\nabla a_j\|^2+f'(a_j)\Delta a_j.
$$

The squared norm uses the **preactivation** gradient. After each layer the
feature dimension becomes M (20, 10, then 1). The final signed gradient is
(N,3). Its squared norm, the field and the Laplacian are each (N,1).

For the two sigmoid layers, let $s=\sigma(a)$ and $u=e^{-|a|}$.
Evaluate $s=1/(1+u)$ for nonnegative inputs and $s=u/(1+u)$ otherwise.

$$
s'=s(1-s)=\frac{u}{(1+u)^2},\qquad s''=s'(1-2s).
$$

For the output, let $t=\tanh(a)$ and $v=e^{-2|a|}$.

$$
t'=1-t^2=\frac{4v}{(1+v)^2},\qquad t''=-2tt'.
$$

The exponential forms of both first derivatives avoid positive exponential
arguments and subtraction of nearly equal values in saturation.

### Numerical comparisons

The seeded comparison uses the same four points as above. The checkpoint
comparison retains all five original points and adds eight fixed asymmetric
points listed in test_numpy_chain_rule. These include saturated positive and
negative phases and transition samples on both sides of zero. For example,
φ ≈ 0.04590 at (0.93,0.04,−0.06) and −0.04889 at (−0.94,−0.08,0.03).

Each entry below gives the maximum absolute error and maximum relative
error, computed separately over all rows and, for g, all signed components.
Relative error is absolute error divided by the absolute reference value.
The reporting cutoff of 1e−8 (roughly the square root of float64 epsilon
on a unit scale) excludes zeros and very small denominators from relative
summaries only. All entries must be finite and pass the elementwise check.

| Quantity | Seed 73 max abs | Seed 73 max rel | Checkpoint max abs | Checkpoint max rel |
|---|---:|---:|---:|---:|
| φ | 5.551115e−17 | 1.115946e−16 | 1.332268e−15 | 3.591799e−14 |
| g | 3.469447e−18 | 1.368650e−15 | 1.776357e−14 | 9.367827e−10 |
| q | 2.032879e−20 | 5.923107e−16 | 6.821210e−13 | 5.620072e−15 |
| L | 6.505213e−19 | 3.226475e−15 | 7.673862e−13 | 9.367862e−10 |

No seeded values were excluded. Two checkpoint gradient components and
four squared norms fell below the reporting cutoff. The largest relative
errors in g and L both occurred at the saturated origin. The x derivative
was about 1.33e−8 and L about −2.31e−6, with absolute differences of
1.25e−17 and 2.16e−15 respectively. These small denominators amplify the
relative effect of rounding in activation and derivative evaluation.

### Batch regression

On the original five checkpoint samples, test_checkpoint_batch_consistency
compares five individual solver calls and a reordered batch (zero-based
indices 3,2,4,0,1) with corresponding rows of the original batch. The
all-ones derivative seed works because each output depends only on its own
input row. The same relative reporting rule excludes two gradient components
and two squared norms in each comparison.

| Quantity | Individual max abs | Individual max rel | Permuted max abs | Permuted max rel |
|---|---:|---:|---:|---:|
| φ | 9.992007e−16 | 2.873439e−14 | 0 | 0 |
| g | 1.598721e−14 | 1.036596e−14 | 0 | 0 |
| q | 5.968559e−13 | 5.214163e−15 | 0 | 0 |
| L | 6.394885e−13 | 1.164818e−14 | 0 | 0 |

Both new comparisons use $|a-b|\le A+5\times10^{-13}|b|$ with reference
b from NumPy or the original batch. Absolute floors A are 5e−14 for φ,
5e−13 for g and 5e−12 for q and L. With float64 epsilon ≈ 2.22e−16,
these allow for different reduction orders across three affine layers
with up to 20 terms per dot product, activation rounding and cancellation.
The floors increase from a unit-bounded field to gradients of order tens
and squared or second-order terms of order hundreds. The relative term
allows accumulated error to scale with the reference. These are numerical
budgets for the sampled networks, not formal error bounds. Exact permutation
agreement is observed but not required. Earlier tolerances are unchanged.

The independent calculation checks spatial derivatives at fixed parameters.
It shares the supplied weights and architecture and does not independently
differentiate parameters. Agreement establishes neither physical accuracy
of the phase field nor convergence of the optimization or quadrature.

## Windows reproduction

Existing vesicle-baseline environment, Python 3.11.18, PyTorch 2.15.0+cpu
(CUDA unavailable), NumPy 2.4.6. All differentiation ran in CPU float64.
With that environment active, avoid default temporary and cache permissions
using a fresh directory each run.

~~~powershell
$pytestTemp = Join-Path $env:TEMP ("vesicle-pytest-" + [guid]::NewGuid().ToString())
python -m pytest -q -s -x tests --durations=10 --basetemp "$pytestTemp" -p no:cacheprovider
~~~

Initial Phase II-A run — 12 passed in 4.87 s (seven Phase I, five new).
After adding two analytical cases and the batch regression, 15 passed in
7.01 s. Each run reported one internal PyTorch FutureWarning about
torch.jit.script during the functional checkpoint reference check.

## Phase II-B.1 — Geometry of the original CPU checkpoint

### Method and reproduction

From the repository root in the existing vesicle-baseline environment, run
the following PowerShell commands. The local Matplotlib cache avoids a
Windows font-cache permission warning. All outputs are ignored by Git.

~~~powershell
$env:MPLCONFIGDIR = Join-Path $PWD "outputs\mpl"
python -m analysis.checkpoint_geometry
$pytestTemp = Join-Path $env:TEMP ("vesicle-pytest-" + [guid]::NewGuid().ToString())
python -m pytest -q -s -x tests --durations=10 --basetemp "$pytestTemp" -p no:cacheprovider
~~~

The script verifies the Phase I SHA-256 before restricted CPU loading of
the same bytes (weights_only=True). It loads the finite float64 tensors
strictly into the original PhaseFieldNet in evaluation mode. Inference
uses one CPU thread and batches of at most 16,384 points. Only gradient
evaluation at refined roots uses a differentiation graph.

Coordinates are in the solver's spatial units. From the positive-phase
origin, sample each unit direction d along r d up to the first face of
the cube [−2.7,2.7]³, at r = 2.7 / max |dᵢ|. Use 8,192 equal intervals
per Cartesian half-axis and 512 per sphere direction. Record exact sample
zeros once and bisect every strict sign change to a bracket width ≤ 1e−12.
The reported root is the bracket midpoint. This tolerance applies to r,
not to the phase residual. The scan does not stop at the first crossing.

### Cartesian intercepts

Each half-axis had one detected crossing. The table gives signed positions
and signed residuals. Distances on the negative rays are the absolute
values of the negative coordinates.

| Axis | Negative intercept | φ there | Positive intercept | φ there | Diameter | Midpoint |
|---|---:|---:|---:|---:|---:|---:|
| x | −0.932438353441 | +2.19e−12 | 0.936646462791 | −5.28e−12 | 1.86908482 | 0.00210405 |
| y | −1.150188218093 | +4.18e−12 | 1.167301442432 | +2.83e−12 | 2.31748966 | 0.00855661 |
| z | −0.922231902728 | +4.81e−12 | 0.917885934837 | −5.10e−12 | 1.84011784 | −0.00217298 |

Diameters are differences of signed intercepts. Midpoints are their
averages along separate chords and do not determine the 3D centroid.

### Directional sampling and convergence

For i = 0,…,N−1 the Fibonacci construction uses z = 1 − (2i+1)/N,
azimuth iπ(3−√5) and transverse radius √(1−z²). Every sampled ray
ended in negative phase and had exactly one detected crossing. Missing
and multiple counts were both zero at all resolutions. The largest
absolute residual across the sphere scans was 4.49e−12 or less.

| N | Minimum r | Maximum r | Mean r | Population SD | SD / mean |
|---:|---:|---:|---:|---:|---:|
| 256 | 0.88838842 | 1.18080134 | 0.99999956 | 0.07326933 | 7.32694% |
| 1,024 | 0.88822371 | 1.18195712 | 0.99999361 | 0.07327558 | 7.32760% |
| 4,096 | 0.88828080 | 1.18311604 | 0.99999165 | 0.07327770 | 7.32783% |

| N | Shortest sampled direction (x,y,z) | Longest sampled direction (x,y,z) |
|---:|---|---|
| 256 | (0.56623, −0.00683, −0.82422) | (0.20014, 0.97845, 0.05078) |
| 1,024 | (0.56985, −0.02751, −0.82129) | (0.19303, 0.98084, 0.02637) |
| 4,096 | (0.55558, −0.03294, −0.83081) | (0.19477, 0.98057, −0.02319) |

Doubling the radial intervals to 1,024 on the same 4,096 rays preserved
all crossing counts and changed any radius by at most 3.30e−13. Increasing
angular resolution from 1,024 to 4,096 changed the mean by 1.96e−6 and
the sampled maximum by 1.16e−3. Direction sets are non-nested and extrema
are sample estimates. The origin-relative radii support a star-shaped
description at these resolutions. Tangencies, narrowly spaced pairs of
roots and features between rays can escape detection. These measurements
do not establish global topology, spherical symmetry or an ellipsoidal model.

### Local effective thickness

At each crossing the original auto_diff gives the full spatial gradient.
The diagnostic ε_eff = (1−φ²)/(√2 ‖∇φ‖) reduces to 1/(√2 ‖∇φ‖) at zero.
At the zero-level surface, ε_eff estimates the phase-field interface-width
parameter from the local normal slope. The gradient magnitude gives the
absolute normal derivative, even when the sampling ray meets the surface
obliquely. The conversion assumes the slope of a tanh profile at its center.
The source selects
epsilon_list[17] = 0.0375. This is a comparison value only. The historical
training value has not been independently verified.

| N | Min | Max | Mean | Population SD | Median | SD / mean | Mean / 0.0375 − 1 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 256 | 0.03713383 | 0.03793715 | 0.03745917 | 0.00014293 | 0.03746574 | 0.38155% | −0.10889% |
| 1,024 | 0.03711648 | 0.03792436 | 0.03745916 | 0.00014295 | 0.03746384 | 0.38163% | −0.10890% |
| 4,096 | 0.03710310 | 0.03794794 | 0.03745918 | 0.00014294 | 0.03746561 | 0.38158% | −0.10886% |

At 4,096 directions individual departures span −1.0584% to +1.1945%.
The statistics and histogram are direction-weighted. Each direction
carries equal weight, approximating uniform solid angle.
A surface-area average would require weighting by the local area per
solid angle. A slope at a single level cannot validate the full phase-field
profile along the normal. The diagnostic also does not establish
physical accuracy or convergence of the original optimization.

### Outputs and verification

The ignored outputs/checkpoint_geometry directory contains measurements.json
and per-scan CSV files. Each row records one refined crossing. The zero-based
`ray` indexes the scan direction. Multiply the unit vector (`dx`, `dy`, `dz`)
by `r` to recover the spatial point. At that point, `phi` is the signed
residual, `dphi_dx`, `dphi_dy`, `dphi_dz` are signed Cartesian partial
derivatives and `epsilon_eff` is the local estimate defined above.
The axis order is +x, −x, +y, −y, +z, −z. Four figures are saved as 300 dpi
PNG and PDF. The phase images in the PDF are raster layers.

- 01_sections shows three 601×601 central slices over [−1.5,1.5]².
- 02_profiles shows the full axis bounds with enlarged crossing regions.
- 03_contours overlays interpolated slice contours and a unit circle.
- 04_thickness uses the 4,096-direction sample and 40 equal-width bins.

The shared contour axes in 03_contours follow the same coordinate order
as the individual panels in 01_sections. The unit circle is centered at
the origin in each plane.

| Plane | Horizontal (first coordinate) | Vertical (second coordinate) | Fixed |
|---|---|---|---|
| xy | x | y | z = 0 |
| xz | x | z | y = 0 |
| yz | y | z | x = 0 |

Plot contours have grid interpolation error. The numerical statistics use
refined network roots directly. A Windows run took 5.52 s for the analysis
including figure generation after imports, with approximately 440 MiB
peak process working set. The suite passed 21 tests including six geometry
cases covering centered and translated spheres and ellipsoids, missing
and multiple roots, and exact scan zeros.
