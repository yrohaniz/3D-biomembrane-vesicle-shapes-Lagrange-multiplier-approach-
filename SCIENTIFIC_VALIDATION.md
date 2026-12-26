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

## Phase II-B.2a — Solid-angle integration of the checkpoint zero level

### Geometry and scope

Use the origin as the ray source and unit density throughout the enclosed
region. For direction **n**, the sampled boundary point is R(**n**)**n**.
The following quantities describe the sharp zero level. The source's A_0
and V_0 are prescribed training targets. The diffuse-interface functionals
depend on the field away from zero and were not evaluated here. Historical
recollections are separate provenance information and supply no numerical
inputs. These geometric results cannot decide constraint satisfaction,
historical parameter values, bending energy, equilibrium or optimizer convergence.

The radial volume element is ρ² dρ dΩ for 0 ≤ ρ ≤ R. Integrating 1, ρ**n**
and ρ²**nn**ᵀ over ρ gives the volume and the first two raw moments.
Dividing the moments by volume and subtracting the centroid outer product
from the second gives the centered volume covariance.

$$
V=\tfrac13\int R^3\,d\Omega,\qquad
\mathbf c=\frac{\int R^4\mathbf n\,d\Omega}{4V},\qquad
C=\frac{\int R^5\mathbf n\mathbf n^T\,d\Omega}{5V}-\mathbf c\mathbf c^T.
$$

The positive interior fixes the outward normal **N** = −∇φ/‖∇φ‖.
A surface element projected perpendicular to the ray has area
(**n**·**N**) dA and subtends dΩ at distance R. Thus its projected area
equals R² dΩ and A = ∫ R²/(**n**·**N**) dΩ. No faceted area enters the sum.

For a unit ball, symmetry gives equal coordinate second moments, each
one third of the mean squared radius (3/5). Scaling and rotating the ball
gives C = Q diag(a²,b²,c²) Qᵀ / 5. Diagonalizing the symmetric C therefore
gives semi-axes √(5λᵢ) in descending order. This equivalent uniform ellipsoid
matches normalized second moments. It imposes no surface fit or volume match.

A sphere of area A has radius R_A = √(A/(4π)) and volume 4πR_A³/3.
Dividing V by this volume yields v = 6√π V/A^(3/2) = (R_V/R_A)³,
where R_V = (3V/(4π))^(1/3). In solver length units, radii, centroid,
width and semi-axes have dimension L, area and covariance L², volume and
third radial moments L³. Projection, v and axis ratios are dimensionless.

### Sampling and safeguards

F denotes Fibonacci directions with weights 4π/N. The product rule uses
NumPy leggauss nodes μ = cos θ and weights wᵢ on [−1,1]. Since dΩ = dμ dα
in increasing μ order, each of 2m azimuths α = 2πj/(2m), j = 0,…,2m−1,
has weight wᵢπ/m at polar node i. Both rules require positive weights summing
to 4π within 1e−12 and unit directions within 1e−13.

The II-B.1 loader, positive origin, negative cube endpoints, 512-interval
ray scan and 1e−12 bracket tolerance were reused. Every scan had exactly one
detected root per ray, positive finite radii, finite nonzero gradients and
positive outward projections. Maximum absolute phase residual was 4.81e−12
(guard 1e−9 allows for steep local slopes). Invalid samples fail the run.
No denominators or reduced volumes are clipped. The relative isoperimetric
gap (A³−36πV²)/A³ must be ≥ −1e−12, allowing accumulation roundoff near
a sphere. A larger deficit calls for investigation including refinement.
Finite samples cannot prove global star-shapedness or exclude unresolved
pairs of crossings, tangencies or features between rays.

### Analytical verification

Tests use the positive quadratic intersection of each ray with a quadric
and its analytic implicit gradient. Exact volume is 4πabc/3. For a sphere,
A = 4πr². For a prolate spheroid (a,b,b), e² = 1−b²/a² and
A = 2πb²[1 + a asin(e)/(be)]. For an oblate spheroid (a,a,c),
e² = 1−c²/a² and A = 2πa²[1 + (1−e²) atanh(e)/e].
The rotated case checks the full rotated covariance and distinct axes.
No elementary triaxial area or reduced-volume reference is assumed.

Maximum absolute discrepancies at 48×96 (componentwise for vectors and tensors).

| Surface | V | A | v | Centroid | C | Eigenvalues | Semi-axes |
|---|---:|---:|---:|---:|---:|---:|---:|
| Unit sphere | 5.33e−15 | 0 | 1.33e−15 | 6.91e−17 | 1.86e−15 | 1.83e−15 | 4.66e−15 |
| Sphere r=1.7 | 7.11e−15 | 0 | 4.44e−16 | 8.70e−17 | 4.88e−15 | 5.00e−15 | 7.33e−15 |
| Sphere r=1.2, center (0.24,−0.17,0.11) | 3.55e−15 | 3.55e−15 | 2.22e−16 | 1.12e−15 | 2.05e−15 | 2.22e−15 | 4.66e−15 |
| Prolate (1.5,1,1) | 1.07e−14 | 2.13e−14 | 1.11e−16 | 1.33e−16 | 1.39e−15 | 1.39e−15 | 2.66e−15 |
| Oblate (1.2,1.2,0.8) | 1.87e−14 | 3.02e−14 | 6.66e−16 | 7.06e−17 | 6.11e−16 | 6.11e−16 | 2.00e−15 |
| Rotated (1.4,1.1,0.85) | 7.11e−15 | — | — | 1.82e−16 | 9.71e−16 | 8.33e−16 | 1.55e−15 |

For identifiable axes the absolute dot product differed from unity by
at most 2.23e−16. Repeated eigenspaces have no unique basis. The 1e−11
absolute benchmark budget allows smooth quadrature truncation, thousands
of float64 contributions and eigendecomposition on order-one shapes.
The F4096 sphere check uses 2e−5 for nonconstant moments because the
Fibonacci rule has finite angular sampling error even for low harmonics.
Tests also exercise invalid weights, roots, gradients, orientations,
boundary signs, multiple crossings and isoperimetric failure.

### Angular quadrature comparison

Seconds cover direction generation, root finding, gradients and integration.
The first run includes PyTorch startup overhead. Products denote polar × azimuthal orders.

| Rule | A | V | v | Min projection | Seconds |
|---|---:|---:|---:|---:|---:|
| F256 | 12.839075279 | 4.257275252 | 0.984140941 | 0.951543 | 0.626 |
| F1024 | 12.838944028 | 4.257211567 | 0.984141310 | 0.951381 | 0.084 |
| F4096 | 12.838893927 | 4.257190724 | 0.984142252 | 0.951152 | 0.293 |
| F16384 | 12.838895510 | 4.257191570 | 0.984142266 | 0.951196 | 1.141 |
| 12×24 | 12.838896334 | 4.257191067 | 0.984142055 | 0.952708 | 0.039 |
| 24×48 | 12.838894689 | 4.257191235 | 0.984142283 | 0.951153 | 0.088 |
| 48×96 | 12.838894689 | 4.257191235 | 0.984142283 | 0.951310 | 0.323 |
| 96×192 | 12.838894689 | 4.257191235 | 0.984142283 | 0.951187 | 1.142 |

| Rule | Centroid (x,y,z) | Magnitude | Eigenvalues | Semi-axes |
|---|---|---:|---|---|
| F256 | 0.00028147, -0.00005518, 0.00000348 | 0.00028685 | 0.27849020, 0.18140820, 0.16379183 | 1.18002162, 0.95238701, 0.90496361 |
| F1024 | 0.00025330, -0.00015555, -0.00001518 | 0.00029764 | 0.27849265, 0.18136771, 0.16382647 | 1.18002679, 0.95228070, 0.90505930 |
| F4096 | 0.00025460, -0.00015419, -0.00001455 | 0.00029801 | 0.27849310, 0.18136092, 0.16383170 | 1.18002775, 0.95226289, 0.90507377 |
| F16384 | 0.00025298, -0.00015504, -0.00001521 | 0.00029710 | 0.27849302, 0.18136130, 0.16383145 | 1.18002758, 0.95226388, 0.90507308 |
| 12×24 | 0.00025299, -0.00015500, -0.00001520 | 0.00029708 | 0.27849295, 0.18136121, 0.16383155 | 1.18002744, 0.95226365, 0.90507333 |
| 24×48 | 0.00025297, -0.00015503, -0.00001520 | 0.00029709 | 0.27849302, 0.18136120, 0.16383153 | 1.18002759, 0.95226362, 0.90507329 |
| 48×96 | 0.00025297, -0.00015503, -0.00001520 | 0.00029709 | 0.27849302, 0.18136120, 0.16383153 | 1.18002759, 0.95226362, 0.90507329 |
| 96×192 | 0.00025297, -0.00015503, -0.00001520 | 0.00029709 | 0.27849302, 0.18136120, 0.16383153 | 1.18002759, 0.95226362, 0.90507329 |

Successive changes within a rule use absolute differences divided by the
preceding magnitude for A, V and v. The JSON retains absolute changes for
all components. A relative change is null if the preceding magnitude is
at most √(float64 machine epsilon), about 1.49e−8 in the reported solver
units. This reporting convention avoids division by zero and amplification
of small absolute variations near zero. It is separate from test tolerances.
The last three columns give maximum
absolute component changes to avoid division by small coordinates.

| Finer rule | Relative A | Relative V | Relative v | Centroid | Eigenvalues | Semi-axes |
|---|---:|---:|---:|---:|---:|---:|
| F1024 | 1.02e-5 | 1.50e-5 | 3.75e-7 | 1.00e-4 | 4.05e-5 | 1.06e-4 |
| F4096 | 3.90e-6 | 4.90e-6 | 9.57e-7 | 1.36e-6 | 6.79e-6 | 1.78e-5 |
| F16384 | 1.23e-7 | 1.99e-7 | 1.39e-8 | 1.62e-6 | 3.79e-7 | 9.94e-7 |
| 24×48 | 1.28e-7 | 3.94e-8 | 2.32e-7 | 3.21e-8 | 6.88e-8 | 1.46e-7 |
| 48×96 | 1.50e-13 | 2.71e-14 | 2.52e-13 | 2.73e-14 | 6.55e-15 | 1.80e-14 |
| 96×192 | 2.91e-15 | 3.76e-15 | 5.64e-16 | 6.71e-15 | 9.44e-16 | 2.55e-15 |

F16384 versus 96×192 differs by 8.2073e−7 in A, 3.3501e−7 in V and
1.6923e−8 in v (relative 6.39e−8, 7.87e−8 and 1.72e−8 respectively).
Maximum component differences are 9.78e−9 for the centroid, 1.01e−7 for
eigenvalues and 2.66e−7 for semi-axes.

### Radial sensitivity analysis

Doubling radial intervals to 1,024
on the same 96×192 rays changed R by at most 3.73e−13 and left A, V and v
unchanged at machine precision. This checks radial sampling separately.
The two angular rules share the same solver and root algorithm. The rapid
product-rule stabilization and nonmonotonic Fibonacci changes are empirical
observations, not integration error bounds.

### Finest product-rule measurements

The minimum, maximum and solid-angle mean of **n**·**N** were 0.95118650,
0.99999772 and 0.98467603. The isoperimetric gap was 0.03146397.
The centroid offset 0.00029709 describes the whole enclosed volume.
The earlier chord midpoints sample just three lines.

$$
C=\begin{pmatrix}
0.1781650664 & 0.0204063513 & 0.0096958183\\
0.0204063513 & 0.2739864641 & 0.0041713151\\
0.0096958183 & 0.0041713151 & 0.1715342236
\end{pmatrix}.
$$

| Axis | Eigenvalue | Semi-axis | Unit direction (x,y,z) |
|---|---:|---:|---|
| a | 0.2784930223 | 1.18002759 | (0.20424790, 0.97727991, 0.05662828) |
| b | 0.1813611990 | 0.95226362 | (0.73810624, −0.19174391, 0.64686432) |
| c | 0.1638315327 | 0.90507329 | (−0.64302564, 0.09032299, 0.76049970) |

Signs put the largest absolute component positive. Either sign defines
the same line. Acute major-axis angles to x, y, z are 78.2145°, 12.2368°,
86.7537°. Ratios a/b, a/c and b/c are 1.239182, 1.303792 and 1.052140.

### Algebraic consistency checks

These identities check arithmetic on shared samples. They provide no
independent estimate of the quadrature error.
Solid-angle means of R, R² and R³ are 0.9999916967, 1.0053530086 and
1.0163295431. The variance is 0.0053696151. Expanding around m = ⟨R⟩,
the first-order centered term vanishes. The three contributions to ⟨R³⟩ are
m³ = 0.999975090226, 3m Var(R) = 0.016108711654 and the third central
moment 0.000245741246. The residual is 8.88e−16. Thus a near-unit mean
radius does not imply a unit equivalent-volume radius. R_V = 1.0054138187
and R_A = 1.0107852278 give the same v within 4.44e−16.

### Local interface width

For each local slope estimate from II-B.1, use either solid angles or
surface elements as weights. Divide the weighted sum and weighted squared
deviations by total weight, taking the square root for population SD.

| Rule and weighting | Mean ε_eff | SD |
|---|---:|---:|
| F4096 directions | 0.03745917705 | 0.00014293815 |
| F4096 area | 0.03745971422 | 0.00014383570 |
| 96×192 solid angle | 0.03745917603 | 0.00014293958 |
| 96×192 area | 0.03745971330 | 0.00014383693 |

Pearson correlation of R and ε_eff on the regenerated F4096 sample was
+0.02319367. Weak linear association across these spatial samples does
not imply independence or causality. The slope estimate remains local.

### Radial deviation from the moment-equivalent ellipsoid

Each rule uses its own volume centroid and centered covariance. With
$M=(5C)^{-1}$, substitute $\mathbf x=R\mathbf n$ into
$(\mathbf x-\mathbf c)^T M(\mathbf x-\mathbf c)=1$. Define

$$
A_n=\mathbf n^T M\mathbf n,\qquad B_n=\mathbf n^T M\mathbf c,\qquad
H=1-\mathbf c^T M\mathbf c.
$$

Positive definite C gives $A_n>0$. The ray origin must be strictly inside
the ellipsoid ($H>0$), so $A_nR^2-2B_nR-H=0$ has one positive root.
For $D=B_n^2+A_nH$, evaluate $R_{\rm ell}=(B_n+\sqrt D)/A_n$,
using the equivalent $H/(\sqrt D-B_n)$ for negative $B_n$ to avoid
cancellation. Invalid metrics, origin placement or intersections stop the
analysis. Crossing IDs are checked for range, integer type and uniqueness
before scattering radii into input order, preserving quadrature pairings.

The difference $\Delta R=R_{\rm NN}-R_{\rm ell}$ compares points on the
same ray from the origin. It is neither a shortest Euclidean distance nor
a normal displacement. The reference matches moments without optimizing
a least-squares fit. An analytical regression uses the rotated triaxial
benchmark translated by (0.13, −0.08, 0.17). Independent line intersections
in unit-ball coordinates gave a maximum radial discrepancy of 4.00e−15
after recovering the ellipsoid from its integrated moments.

The first three rows use solid-angle weights normalized by their sum.
RMS is the square root of the weighted mean square. Extrema are sampled.

| Quantity | F4096 | GL96 (96×192) |
|---|---:|---:|
| Mean signed deviation | −0.00039614491 | −0.00039614187 |
| Mean absolute deviation | 0.00759638141 | 0.00759560108 |
| RMS deviation | 0.00955872449 | 0.00955872853 |
| Minimum signed deviation | −0.02670210052 | −0.02676903738 |
| Maximum signed deviation | +0.02292112365 | +0.02300365030 |
| Maximum absolute deviation | 0.02670210052 | 0.02676903738 |
| Ellipsoid volume, 4πabc/3 | 4.26011835769 | 4.26011880925 |
| (V − V_ell) / V_ell | −0.06872189% | −0.06872048% |

| Rule | Minimum and largest absolute deviation direction | Maximum signed deviation direction |
|---|---|---|
| F4096 | (−0.314264, −0.948117, −0.048096) | (−0.718065, −0.523820, 0.458252) |
| GL96 | (−0.351084, −0.932808, −0.081297) | (−0.706592, −0.542187, 0.454709) |

The similar volumes coexist with local deviations of both signs. The
sampled extrema depend on angular resolution. Per-ray signed differences
are stored as delta_R in the NumPy archives.

### Reproduction and figures

Use the II-B.1 environment, Matplotlib cache and pytest commands above.
From the repository root run `python -m analysis.radial_geometry`.
No prior output is needed. The original four-figure run took 10.82 s
with approximately 481 MiB peak Windows working set. The refined five-figure
run took 12.50 s with a 532 MiB peak using one PyTorch CPU thread.
The loader batches up to 16,384 points and gradients use 2,048-point chunks.

The ignored outputs/radial_geometry directory contains geometry.json
(including timings and successive changes), per-rule NumPy archives and
300 dpi PNG and PDF exports. The first two figures use the ordered 96×192
grid with a repeated display seam and separately sampled poles. These are
orthographic radial visualizations with equal scales. Lighting indicates
shape only. The axes and orange ellipsoid wireframe are overlays. No
marching-cubes reconstruction enters the analysis. Figure 2 uses the unit
camera vector (−e₁ + e₂ + e₃)/√3 for orthonormal principal directions eᵢ.
Every projected axis retains √(2/3) of its length, checked within 1e−13.
Figure 3 shows successive relative changes. Figure 4, **Effective interface
width versus radial distance**, plots the effective interface-width parameter
$\epsilon_{\mathrm{eff}}$ inferred from the zero-level phase-field gradient
against radial distance from the origin $R$ for 4,096 Fibonacci directions.
The dashed line marks the source-code reference at ε = 0.0375.
The historical checkpoint training value remains unverified.

Figure 5 shows opposing orthographic views of the GL96 neural surface.
Unshaded face colors use the mean of the four sampled corner deviations
with symmetric limits set by the largest absolute grid deviation. Blue
means radially inside, white coincident and red radially outside the
ellipsoid. Separately evaluated poles and the display seam contribute
no additional quadrature weight.

## Phase II-B.2b — Independent Cartesian reconstruction

### Reproduction

The prepared Miniforge environment vesicle-geometry adds five distributions
to the Phase I baseline. The separate requirements-geometry.txt pins
SciPy 1.17.1, scikit-image 0.26.0, ImageIO 2.39.0, lazy-loader 0.6 and
tifffile 2026.3.3. The baseline environment definition and inventory remain
historical records. For a **new** environment only, from a Miniforge prompt
with vesicle-baseline available, recreate the clone from the repository root.

~~~powershell
conda create -n vesicle-geometry --clone vesicle-baseline
conda run -n vesicle-geometry python -m pip install --no-deps -r requirements-geometry.txt
~~~

For the prepared environment, run the following in PowerShell. No earlier
ignored artifacts are required. Plotting reads the preceding command's output.

~~~powershell
$python = Join-Path $HOME "miniforge3\envs\vesicle-geometry\python.exe"
$env:MPLCONFIGDIR = Join-Path $PWD "outputs\mpl"
& $python -m pip check
$pytestTemp = Join-Path $env:TEMP ("vesicle-pytest-" + [guid]::NewGuid().ToString())
& $python -m pytest -q -s -x tests --durations=10 --basetemp "$pytestTemp" -p no:cacheprovider
& $python -m analysis.mesh_geometry
& $python -m analysis.mesh_diagnostics
& $python -m analysis.mesh_figures
~~~

Only tests/test_mesh_geometry.py requires the optional extraction environment.
In vesicle-baseline all 51 earlier tests pass with one module-level skip.
The 401³ experiments run separately from pytest.

### Independent sampling and extraction

The existing loader verifies the CPU checkpoint hash and loads weights
strictly. Evaluation uses the original network in CPU float64 inference
mode. The primary grid includes both ends of [−1.5,1.5]³. Array indices
(i,j,k) map to (x,y,z) = origin + (i hₓ,j hᵧ,k h_z), equivalent to ij
indexing. Each spacing is the axis extent divided by its sample count
minus one. Linear indices expand in batches of 65,536 points with z
fastest. Network batches contain at most 16,384 points. Each grid must
be finite with positive interior samples and strictly negative values
on all six boundary planes.

| Samples per axis | 51 | 101 | 201 | 401 |
|---|---:|---:|---:|---:|
| Spacing | 0.06 | 0.03 | 0.015 | 0.0075 |

scikit-image marching_cubes uses level 0, method lewiner, step_size 1,
allow_degenerate False, gradient_direction descent and physical spacing
in array-axis order. The extractor internally converts field samples to
float32. In 0.26.0 its degenerate-face removal also uses float32 vertex
coordinates after spacing multiplication. We promote returned coordinates
to float64 and add the grid origin. Double precision thereafter cannot
recover lost extraction precision. No smoothing, vertex projection,
decimation, remeshing, radial data or surface fit enters this reconstruction.

A separate 101³ survey over [−2.7,2.7]³ (h=0.054) found one component.
The largest absolute vertex coordinates were (0.94470, 1.17111, 0.92884).
The survey boundary maximum was −0.99999998. Primary checkpoint boundary
maxima were below −0.99997. No additional component was detected outside
the primary box. Thin structures or components between grid samples or
outside the survey can escape detection.

### Topology, winding and raw geometry

Validation checks finite vertices, integer indices in range, referenced
vertices, distinct corners, nonzero cross products and unique sorted
triangles. Sorted integer edge keys count actual undirected edges. Each
must occur twice with opposite traversal. Sparse face adjacency across
shared edges gives the component count. Around each vertex the opposite
half-edge followed by the next corner defines a permutation of incident
corners. With paired edges, one cycle per vertex verifies a single link
rather than a pinched collection of fans. Disconnected meshes are reported
and rejected before volume interpretation because phase nesting would
need separate analysis. Self-intersections were **not independently tested**.
Combinatorial checks cannot establish an intersection-free embedding.

Every listed extraction had one face-connected component, consistent
winding, zero boundary edges, zero nonmanifold edges or vertex links,
zero degenerate triangles and zero duplicate faces. For these connected
closed orientable triangulations χ = Nᵥ − Nₑ + N_f and g = (2−χ)/2.
All yielded genus zero except the ring torus, which yielded genus one.

The positive interior makes −∇φ point outward. With the right-handed
Cartesian cross product, scikit-image's descent winding produced **negative**
signed volumes. At every face centroid we compared the unit cross product
with normalized −∇φ using the continuous analytical gradient or the
original auto_diff, in chunks of 8,192. Every raw cosine was negative.
After the winding checks, a single global reversal in a separate view
negated all these normals and gave positive signed volumes on recomputation.
The archives retain raw faces. No individual tetrahedron was made positive.

Minimum corrected cosine and timings in seconds (sampling / extraction /
measurement including topology, orientation and neural localization).
The survey includes initial automatic differentiation startup.

| Run | Vertices | Edges | Faces | χ | Raw signed V | Min cosine | Seconds |
|---|---:|---:|---:|---:|---:|---:|---|
| survey_101 | 6584 | 19746 | 13164 | 2 | -4.2499216 | 0.99274 | 0.153 / 0.032 / 0.678 |
| scaled_81 | 8838 | 26508 | 17672 | 2 | -2.2225101 | 0.99950 | 0.067 / 0.015 / 0.031 |
| translated_81 | 9934 | 29796 | 19864 | 2 | -2.3062656 | 0.95637 | 0.068 / 0.019 / 0.033 |
| prolate_81 | 11982 | 35940 | 23960 | 2 | -3.4599038 | 0.99943 | 0.060 / 0.015 / 0.037 |
| oblate_81 | 13726 | 41172 | 27448 | 2 | -4.2053596 | 0.99923 | 0.058 / 0.016 / 0.054 |
| rotated_81 | 12642 | 37920 | 25280 | 2 | -3.5192063 | 0.99889 | 0.060 / 0.016 / 0.038 |
| torus_81 | 9464 | 28392 | 18928 | 0 | -1.3048410 | 0.99634 | 0.058 / 0.023 / 0.035 |
| quadratic_51 | 5262 | 15780 | 10520 | 2 | -4.1774380 | 0.99914 | 0.016 / 0.005 / 0.015 |
| tanh_51 | 5262 | 15780 | 10520 | 2 | -4.1805094 | 0.99207 | 0.016 / 0.005 / 0.015 |
| checkpoint_51 | 5332 | 15990 | 10660 | 2 | -4.2484141 | 0.98997 | 0.021 / 0.005 / 0.020 |
| quadratic_101 | 21030 | 63084 | 42056 | 2 | -4.1859696 | 0.99978 | 0.119 / 0.029 / 0.071 |
| tanh_101 | 21030 | 63084 | 42056 | 2 | -4.1865612 | 0.99904 | 0.100 / 0.031 / 0.066 |
| checkpoint_101 | 21292 | 63870 | 42580 | 2 | -4.2549122 | 0.96312 | 0.131 / 0.027 / 0.075 |
| quadratic_201 | 83790 | 251364 | 167576 | 2 | -4.1880826 | 0.99994 | 0.734 / 0.192 / 0.269 |
| tanh_201 | 83790 | 251364 | 167576 | 2 | -4.1882326 | 0.99988 | 0.816 / 0.185 / 0.271 |
| checkpoint_201 | 85116 | 255342 | 170228 | 2 | -4.2566192 | 0.93732 | 1.017 / 0.187 / 0.309 |
| quadratic_401 | 335214 | 1005636 | 670424 | 2 | -4.1886136 | 0.99980 | 6.085 / 1.389 / 1.141 |
| tanh_401 | 335214 | 1005636 | 670424 | 2 | -4.1886505 | 0.99980 | 6.353 / 1.325 / 1.097 |
| checkpoint_401 | 340510 | 1021524 | 681016 | 2 | -4.2570484 | 0.60991 | 7.993 / 1.347 / 1.322 |

At 401³ the smallest checkpoint cosine was 0.60991. Its triangle area
was 1.42e−14 versus a median of 1.95e−5. Only 23 of 681,016 faces had
cosine below 0.99 and the median cosine was 0.99999823. Very short edges
are sensitive to coordinate rounding. The local outlier was retained.

### Signed polyhedral integration

For a face with vertices a,b,c relative to a common reference q, half the
parallelogram area gives the triangle area ‖(b−a)×(c−a)‖/2. The oriented
tetrahedron with fourth vertex at the relative origin has signed volume
$t=a\cdot(b\times c)/6$. Let $s=a+b+c$. Uniform tetrahedral barycentric
coordinates have means 1/4, diagonal second moments 1/10 and cross moments
1/20, obtained by integrating linear and quadratic monomials on the unit
simplex. Expanding the barycentric position and its outer product yields

$$
V=\sum t,\quad m=\frac{1}{4V}\sum t s,\quad
\mathbf c=q+m,\quad
C=\frac{1}{20V}\sum t(ss^T+aa^T+bb^T+cc^T)-mm^T.
$$

Signed contributions cancel outside the solid even when q lies outside.
Changing q from zero to (2,−2,1.8) across all extracted meshes changed
volume by at most 2.25e−13, centroid components by 2.72e−14 and covariance
entries by 7.52e−14. The maximum difference from mesh_surface_area was
3.56e−15. This checks accumulation and indexing with the same triangles.

The centered symmetric covariance gives descending eigenvalues λ and
equivalent lengths √(5λ). Eigenvectors use the II-B.2a sign convention.
Area and C have units L², V has L³, centroid and equivalent lengths have L.
R_V = (3V/(4π))^(1/3) and R_A = √(A/(4π)) have L. The dimensionless
v = 6√π V/A^(3/2) is never clipped. All meshes passed
1 − 36πV²/A³ ≥ −1e−12 (roundoff allowance).

### Exact integration versus extraction benchmarks

The first tests bypass the grid. A coordinate simplex has area (3+√3)/2,
volume 1/6, centroid (1,1,1)/4 and covariance (4I−11ᵀ)/80. A box of
side lengths d has volume Πdᵢ, twice the sum of pairwise products for area
and rotated covariance Q diag(dᵢ²/12) Qᵀ. Tests include a centered unit
cube and a rotated (3,1.5,0.75) cuboid centered at (2,−0.8,0.6).
Maximum absolute errors over q = 0 and (4,−2,3) are below the 2e−13
budget for float64 signed cancellation at these scales.

| Exact mesh | A | V | Centroid component | C entry |
|---|---:|---:|---:|---:|
| Tetrahedron | 0 | 2.78e−17 | 1.33e−15 | 5.51e−15 |
| Cube | 0 | 0 | 4.44e−16 | 6.51e−15 |
| Cuboid | 0 | 8.88e−16 | 4.44e−16 | 1.62e−15 |

Separate tests exercise global reversal, inconsistent winding, open,
missing, duplicated, degenerate and nonmanifold faces, pinched links,
invalid indices, disconnected solids and nonfinite coordinates or fields.

Continuous references use the sphere and spheroid formulas above. The
scaled sphere has radius 0.81. The translated sphere has radius 0.82
and center (0.18,−0.13,0.073) on an 81×85×89 grid with unequal spacings
(3/80,3/84,3/88). Other single-resolution runs use 81³ (h=0.0375).
The prolate, oblate and rotated triaxial semi-axes are (1.23,0.82,0.82),
(1.15,1.15,0.76) and (1.27,0.96,0.69). For triaxial a>b>c use
θ = acos(c/a), m = (1−c²/b²)/sin²θ and incomplete elliptic integrals
A = 2π[c² + ab(E(θ,m)sin²θ + F(θ,m)cos²θ)/sin θ].
All ellipsoid volumes are 4πabc/3 with covariance as in II-B.2a.

For the ring torus R=0.83 and r=0.283, A=4π²Rr and V=2π²Rr².
Integrating the generating disk with cylindrical weight R+u yields
Cₓₓ=Cᵧᵧ=R²/2+3r²/8 and C_zz=r²/4. Its hole excludes the origin.
This benchmark directly tests support for non-star-shaped geometry.

### Cartesian measurements

The following are measurements of the extracted triangles. Offset is
the norm of the volume centroid. Semi-axes summarize normalized second
moments, including for the torus. They do not define the extracted surface.

| Run | A | V | v | Offset | Semi-axes |
|---|---:|---:|---:|---:|---|
| survey_101 | 12.831442357 | 4.249921607 | 0.983317775 | 3.10e-4 | 1.1793021, 0.9517399, 0.9045776 |
| scaled_81 | 8.237420412 | 2.222510110 | 0.999730829 | 4.40e-9 | 0.8095650, 0.8095650, 0.8095650 |
| translated_81 | 8.442920936 | 2.306265648 | 0.999761557 | 2.34e-1 | 0.8196099, 0.8196096, 0.8196086 |
| prolate_81 | 11.367835082 | 3.459903847 | 0.960005165 | 5.16e-9 | 1.2294767, 0.8196484, 0.8196484 |
| oblate_81 | 13.011907328 | 4.205359565 | 0.952835389 | 2.30e-9 | 1.1495602, 1.1495602, 0.7597158 |
| rotated_81 | 11.756400591 | 3.519206255 | 0.928451760 | 8.72e-7 | 1.2694100, 0.9595300, 0.6897564 |
| torus_81 | 9.253918595 | 1.304840992 | 0.492941368 | 3.43e-9 | 1.3679285, 1.3677279, 0.3154564 |
| quadratic_51 | 12.547429735 | 4.177437957 | 0.999548880 | 2.03e-8 | 0.9990959, 0.9990959, 0.9990959 |
| tanh_51 | 12.559216268 | 4.180509355 | 0.998875999 | 9.02e-10 | 0.9993433, 0.9993412, 0.9993412 |
| checkpoint_51 | 12.830960718 | 4.248414150 | 0.983024338 | 2.77e-4 | 1.1790708, 0.9516498, 0.9045223 |
| quadratic_101 | 12.561676524 | 4.185969578 | 0.999886825 | 4.06e-11 | 0.9997755, 0.9997755, 0.9997755 |
| tanh_101 | 12.563287607 | 4.186561249 | 0.999835800 | 3.30e-9 | 0.9998230, 0.9998224, 0.9998224 |
| checkpoint_101 | 12.835694628 | 4.254912212 | 0.983983297 | 3.00e-4 | 1.1797903, 0.9521013, 0.9049233 |
| quadratic_201 | 12.565191648 | 4.188082576 | 0.999971787 | 1.98e-9 | 0.9999437, 0.9999437, 0.9999437 |
| tanh_201 | 12.565514456 | 4.188232562 | 0.999969064 | 3.16e-10 | 0.9999557, 0.9999556, 0.9999556 |
| checkpoint_201 | 12.838010860 | 4.256619227 | 0.984111668 | 2.97e-4 | 1.1799677, 0.9522226, 0.9050362 |
| quadratic_401 | 12.566076293 | 4.188613601 | 0.999992970 | 2.02e-9 | 0.9999859, 0.9999859, 0.9999859 |
| tanh_401 | 12.566151198 | 4.188650524 | 0.999992844 | 6.65e-10 | 0.9999889, 0.9999889, 0.9999889 |
| checkpoint_401 | 12.838668613 | 4.257048381 | 0.984135253 | 2.97e-4 | 1.1800126, 0.9522534, 0.9050640 |

### Analytical errors and independent checkpoint comparison

All Cartesian records are written before freshly computing the GL96
reference. Both methods evaluate the same checkpoint. GL96 uses continuous
radial roots and angular quadrature, so its differences are numerical
discrepancies. Other rows compare with known continuous analytical values.
A, V and v columns show absolute / absolute relative difference. The
last columns show maximum absolute component differences. JSON stores
componentwise values, with relative entries null for reference magnitudes
≤ √(float64 epsilon).

| Run | A | V | v | Centroid | C | Semi-axes |
|---|---|---|---|---:|---:|---:|
| scaled_81 | 7.38e-3 / 8.95e-4 | 3.58e-3 / 1.61e-3 | 2.69e-4 / 2.69e-4 | 2.58e-9 | 1.41e-4 | 4.35e-4 |
| translated_81 | 6.71e-3 / 7.94e-4 | 3.30e-3 / 1.43e-3 | 2.38e-4 / 2.38e-4 | 1.23e-6 | 1.28e-4 | 3.91e-4 |
| prolate_81 | 7.97e-3 / 7.01e-4 | 4.44e-3 / 1.28e-3 | 2.22e-4 / 2.32e-4 | 5.07e-9 | 2.57e-4 | 5.23e-4 |
| oblate_81 | 8.03e-3 / 6.16e-4 | 4.79e-3 / 1.14e-3 | 2.04e-4 / 2.14e-4 | 1.71e-9 | 2.02e-4 | 4.40e-4 |
| rotated_81 | 8.27e-3 / 7.03e-4 | 4.61e-3 / 1.31e-3 | 2.34e-4 / 2.52e-4 | 6.67e-7 | 2.40e-4 | 5.90e-4 |
| torus_81 | 1.92e-2 / 2.07e-3 | 7.30e-3 / 5.56e-3 | 1.22e-3 / 2.47e-3 | 2.49e-9 | 2.93e-4 | 9.47e-4 |
| quadratic_51 | 1.89e-2 / 1.51e-3 | 1.14e-2 / 2.71e-3 | 4.51e-4 / 4.51e-4 | 1.21e-8 | 3.61e-4 | 9.04e-4 |
| tanh_51 | 7.15e-3 / 5.69e-4 | 8.28e-3 / 1.98e-3 | 1.12e-3 / 1.12e-3 | 6.12e-10 | 2.63e-4 | 6.59e-4 |
| checkpoint_51 | 7.93e-3 / 6.18e-4 | 8.78e-3 / 2.06e-3 | 1.12e-3 / 1.14e-3 | 2.15e-5 | 4.50e-4 | 9.57e-4 |
| quadratic_101 | 4.69e-3 / 3.74e-4 | 2.82e-3 / 6.73e-4 | 1.13e-4 / 1.13e-4 | 2.90e-11 | 8.98e-5 | 2.25e-4 |
| tanh_101 | 3.08e-3 / 2.45e-4 | 2.23e-3 / 5.32e-4 | 1.64e-4 / 1.64e-4 | 1.93e-9 | 7.10e-5 | 1.78e-4 |
| checkpoint_101 | 3.20e-3 / 2.49e-4 | 2.28e-3 / 5.35e-4 | 1.59e-4 / 1.62e-4 | 4.69e-6 | 1.11e-4 | 2.37e-4 |
| quadratic_201 | 1.18e-3 / 9.38e-5 | 7.08e-4 / 1.69e-4 | 2.82e-5 / 2.82e-5 | 1.20e-9 | 2.25e-5 | 5.63e-5 |
| tanh_201 | 8.56e-4 / 6.81e-5 | 5.58e-4 / 1.33e-4 | 3.09e-5 / 3.09e-5 | 2.29e-10 | 1.78e-5 | 4.44e-5 |
| checkpoint_201 | 8.84e-4 / 6.88e-5 | 5.72e-4 / 1.34e-4 | 3.06e-5 / 3.11e-5 | 3.18e-7 | 2.78e-5 | 5.99e-5 |
| quadratic_401 | 2.94e-4 / 2.34e-5 | 1.77e-4 / 4.22e-5 | 7.03e-6 / 7.03e-6 | 1.18e-9 | 5.62e-6 | 1.41e-5 |
| tanh_401 | 2.19e-4 / 1.75e-5 | 1.40e-4 / 3.33e-5 | 7.16e-6 / 7.16e-6 | 4.03e-10 | 4.45e-6 | 1.11e-5 |
| checkpoint_401 | 2.26e-4 / 1.76e-5 | 1.43e-4 / 3.36e-5 | 7.03e-6 / 7.14e-6 | 6.15e-8 | 6.94e-6 | 1.50e-5 |

At 81³ the tests budget relative discretization errors of 0.003 on
quadrics and the profile sphere and 0.009 on the tighter-curvature torus,
with a 0.0004 absolute floor on centroid and covariance entries. These
budgets allow grid-edge and facet errors on the scale of squared spacing
relative to local curvature radii. They are empirical checks for the
specified grids, not precision guarantees.

Principal-axis line angles use atan2 of cross-product magnitude and
absolute dot product. For unit vectors a and b the relative vector distance
is min(‖a−b‖, ‖a+b‖), including √2 for perpendicular axes. No preferred
direction is inferred in a repeated eigenspace.

| Run | Centroid | Line differences (degrees) | Relative vector differences |
|---|---|---|---|
| checkpoint_51 | 2.31e-4, -1.51e-4, -1.58e-5 | 1.45e-2, 6.88e-2, 6.75e-2 | 2.52e-4, 1.20e-3, 1.18e-3 |
| checkpoint_101 | 2.55e-4, -1.58e-4, -1.05e-5 | 1.85e-3, 1.06e-2, 1.04e-2 | 3.24e-5, 1.85e-4, 1.82e-4 |
| checkpoint_201 | 2.53e-4, -1.55e-4, -1.49e-5 | 2.68e-4, 6.19e-4, 5.85e-4 | 4.68e-6, 1.08e-5, 1.02e-5 |
| checkpoint_401 | 2.53e-4, -1.55e-4, -1.52e-5 | 7.01e-5, 2.32e-4, 2.25e-4 | 1.22e-6, 4.04e-6, 3.92e-6 |

Finest Cartesian checkpoint results include R_V=1.005402573,
R_A=1.010776328 and isoperimetric gap 0.031477805.

$$
C=\begin{pmatrix}
0.178161340&0.020405714&0.009695528\\
0.020405714&0.273979526&0.004171296\\
0.009695528&0.004171296&0.171530574
\end{pmatrix}.
$$

| Eigenvalue | Direction | Acute angles to x,y,z (degrees) |
|---:|---|---|
| 0.278485966 | (0.204248, 0.977280, 0.056629) | 78.2145, 12.2369, 86.7536 |
| 0.181357294 | (0.738109, −0.191745, 0.646861) | 42.4295, 78.9453, 49.6946 |
| 0.163828180 | (−0.643023, 0.090322, 0.760502) | 49.9824, 84.8179, 40.4915 |

### Grid sensitivity and field representation

For the unit sphere let ρ be distance from the origin. Compare 1−ρ² with
tanh((1−ρ)/(√2 ε)), ε=0.0375 as a controlled parameter. Both vanish
at ρ=1. The edge interpolation fraction φ₀/(φ₀−φ₁) changes under nonlinear
profile transformations even with identical signs. Both produced the same
vertex and face counts at each resolution. The tanh field gave smaller
area and volume errors here but larger reduced-volume errors. The latter
depends on cancellation of area and volume biases.

Observed p = log₂(E_h/E_{h/2}) uses absolute errors or discrepancies and
maximum component norms. Symmetric sphere centroids are dominated by
small numerical noise, so no centroid order is inferred there.

| Finer run | A | V | v | Centroid | C | Semi-axes |
|---|---:|---:|---:|---:|---:|---:|
| quadratic_101 | 2.013 | 2.009 | 1.995 | — | 2.009 | 2.010 |
| tanh_101 | 1.214 | 1.893 | 2.775 | — | 1.891 | 1.891 |
| checkpoint_101 | 1.310 | 1.945 | 2.814 | 2.198 | 2.021 | 2.012 |
| quadratic_201 | 1.993 | 1.995 | 2.004 | — | 1.995 | 1.995 |
| tanh_201 | 1.848 | 1.999 | 2.408 | — | 1.999 | 2.000 |
| checkpoint_201 | 1.856 | 1.994 | 2.377 | 3.883 | 1.995 | 1.987 |
| quadratic_401 | 2.002 | 2.002 | 2.005 | — | 2.002 | 2.003 |
| tanh_401 | 1.964 | 1.997 | 2.112 | — | 1.997 | 1.997 |
| checkpoint_401 | 1.967 | 2.001 | 2.123 | 2.370 | 2.001 | 2.002 |

Near-second-order finest-step behavior is empirical. Neither the
coarser steps nor the centroid orders support a universal error law.

### Localization at unchanged neural mesh vertices

Evaluate the original float64 field and gradient at each extracted vertex.
The signed first-order correction **along increasing phase** is
−φ/‖∇φ‖. Along the outward normal the sign reverses. The residual is
dimensionless and the displacement is a length. No correction is applied.
The minimum gradient norm at 401³ was 18.62945, comfortably above the
1e−8 reliability guard. These are unweighted vertex statistics, not area
averages or exact closest-point distances.

Each list reports mean absolute, RMS, maximum absolute, then absolute
percentiles 50, 90, 95 and 99.

| Run | Phase residual | Normal displacement |
|---|---|---|
| survey_101 | 9.25e-3, 1.18e-2, 3.05e-2, 7.15e-3, 2.10e-2, 2.45e-2, 2.87e-2 | 4.90e-4, 6.26e-4, 1.61e-3, 3.79e-4, 1.11e-3, 1.30e-3, 1.52e-3 |
| checkpoint_51 | 1.23e-2, 1.59e-2, 4.09e-2, 9.36e-3, 2.82e-2, 3.30e-2, 3.83e-2 | 6.54e-4, 8.41e-4, 2.18e-3, 4.96e-4, 1.49e-3, 1.75e-3, 2.02e-3 |
| checkpoint_101 | 1.87e-3, 2.28e-3, 5.87e-3, 1.68e-3, 3.85e-3, 4.49e-3, 5.29e-3 | 9.89e-5, 1.21e-4, 3.11e-4, 8.92e-5, 2.04e-4, 2.38e-4, 2.80e-4 |
| checkpoint_201 | 3.03e-4, 3.53e-4, 8.12e-4, 3.06e-4, 5.40e-4, 5.98e-4, 6.87e-4 | 1.61e-5, 1.87e-5, 4.29e-5, 1.62e-5, 2.86e-5, 3.17e-5, 3.64e-5 |
| checkpoint_401 | 5.69e-5, 6.67e-5, 1.95e-4, 5.78e-5, 1.01e-4, 1.16e-4, 1.44e-4 | 3.01e-6, 3.54e-6, 1.04e-5, 3.06e-6, 5.33e-6, 6.16e-6, 7.61e-6 |

### Mesh quality and local angular sensitivity

The supplementary diagnostics read the archived 401³ extraction without
changing its vertices, faces or integration results. The distributions use
one observation per triangle or unique undirected edge. For triangle area
$A_i$ and longest edge $l_i$, aspect ratio $AR_i=l_i^2/(2A_i)$ equals
the longest edge divided by its corresponding altitude.

| Quantity | Minimum | Median | P95 | P99 | Maximum |
|---|---:|---:|---:|---:|---:|
| Area (L²) | 1.421085e−14 | 1.947236e−5 | 3.543096e−5 | 3.945020e−5 | 4.776808e−5 |
| Edge length (L) | 1.192093e−7 | 0.00771372 | 0.01097059 | 0.01176346 | 0.01298493 |
| Aspect ratio | 1.15716 | 2.11945 | 16.49423 | 77.59990 | 90753.47 |

For the outward unit face normal u and continuous outward unit normal
v at that triangle's centroid, use atan2(‖u×v‖, u·v). This retains small
angles and avoids inverse-cosine domain errors. The maximum discrepancy
was 52.41716°, the median 0.107783° and the area-weighted RMS
√(Σ Aᵢ θᵢ² / Σ Aᵢ) was 0.110178°.

| Selection | Faces out of 681,016 | Fraction of total area |
|---|---:|---:|
| AR > 100 | 5,341 | 8.113690e−5 |
| Normal cosine < 0.99 | 23 | 1.383848e−9 |

Small contributions to area and signed volume can coexist with sensitive
local normals. On a very thin triangle, edge perturbations can rotate
the normalized cross product substantially. Curvature estimators that
differentiate normals across short distances or divide by small local
areas can amplify these effects. Global integral agreement alone cannot
validate direct discrete curvature estimates on the unsmoothed mesh.

### Worst-face precision experiment

Scanning all faces selected zero-based face 532835. Its vertex IDs in
outward order are 266875, 266874, 266876. All three vertices lie near
the zero-based grid node (273,294,132) at (0.5475,0.705,−0.51).
Re-evaluating the original field there gave φ₀ = −1.17228758223e−6.
Of its six axial neighbours, these three bracket zero. The edge fraction
from the shared node is t = φ₀/(φ₀−φ₁).

| Edge | Other node | Physical endpoint | Float64 φ₁ | t |
|---|---|---|---:|---:|
| −y | (273,293,132) | (0.5475,0.6975,−0.51) | 0.061298716073 | 1.91238127e−5 |
| −x | (272,294,132) | (0.54,0.705,−0.51) | 0.085894647651 | 1.36477838e−5 |
| +z | (273,294,133) | (0.5475,0.705,−0.5025) | 0.093294916642 | 1.25652382e−5 |

First interpolate the grid indices in float64, multiply by h = 0.0075
and translate by the origin (−1.5,−1.5,−1.5). In a separate calculation
round the interpolated indices to float32, multiply by h in float64,
round those scaled coordinates to float32, then promote and translate
in float64. Match the three points to outward archive order by permutation.
Recompute the continuous field normal at each triangle's own centroid.

| Edge | Float64 physical intersection | Rounded emulation and archive |
|---|---|---|
| −y | (0.547500000000, 0.704999856571, −0.510000000000) | (0.547499895096, 0.704999685287, −0.509999990463) |
| −x | (0.547499897642, 0.705000000000, −0.510000000000) | (0.547499895096, 0.704999923706, −0.509999990463) |
| +z | (0.547500000000, 0.705000000000, −0.509999905761) | (0.547499895096, 0.704999923706, −0.509999871254) |

| Triangle | Area | Normal cosine | Angle | Max coordinate difference from archive |
|---|---:|---:|---:|---:|
| Archived | 1.42108547e−14 | 0.609907824 | 52.417162° | 0 |
| Float64 linear interpolation | 1.10824495e−14 | 0.999999920 | 0.022855° | 1.71284e−7 |
| Rounding emulation | 1.42108547e−14 | 0.609907824 | 52.417162° | 0 |

In particular, the −x intersection index 272.9999863522 rounds to 273,
leaving all three x coordinates identical. Inspection of scikit-image
0.26.0's _marching_cubes_lewiner.py confirms the float32 field conversion,
axis reversal, spacing multiplication and float32 cast before degenerate
face removal. The installed interpolation kernel is compiled. The experiment
emulates grid-index rounding from independently evaluated float64 endpoint
values without asserting the kernel's exact instruction sequence. Coordinate
rounding suffices to reproduce this face. The other 22 outliers have not
been individually attributed. All calculations use temporary coordinates.

### Supplementary Cartesian convergence diagnostic

Assuming a leading error proportional to h², use (4Q₄₀₁−Q₂₀₁)/3 for
each scalar separately, including reduced volume. The orders below use
only Cartesian data, p = log₂(|Q_h−Q_{h/2}| / |Q_{h/2}−Q_{h/4}|),
for the triples 51/101/201 and 101/201/401. This differs from the earlier
two-grid orders computed against GL96. Differences below are absolute
and relative to the same numerical GL96 reference.

| Q | Cartesian orders | Raw 401³ | Richardson | Raw abs / rel | Richardson abs / rel |
|---|---|---:|---:|---|---|
| A | 1.0313, 1.8162 | 12.838668612759 | 12.838887863681 | 2.261e−4 / 1.761e−5 | 6.825e−6 / 5.316e−7 |
| V | 1.9285, 1.9919 | 4.257048380735 | 4.257191431969 | 1.429e−4 / 3.356e−5 | 1.969e−7 / 4.625e−8 |
| v | 2.9011, 2.4444 | 0.984135252628 | 0.984143114141 | 7.030e−6 / 7.143e−6 | 8.315e−7 / 8.449e−7 |

The second-order assumption is best supported for volume. All three
extrapolations are closer to GL96 here, but they remain empirical estimates.
The measured results and acceptance thresholds are unchanged.

### Outputs, resources and interpretation

Before the 401³ experiment, 14.6 GiB of 31.4 GiB RAM were available.
64,481,201 samples require about 492 MiB for the scalar float64 field
plus 246 MiB for its float32 extraction copy. Sequential grids and sparse
graphs limited measured peak process working set to about 1,115 MiB.
The numerical run including GL96 took 38.49 s on Windows with one PyTorch
CPU thread. Figure export is separate.

Under outputs/mesh_geometry, cartesian.json precedes the comparison,
comparison.json contains GL96, discrepancies and orders, and each NPZ
records physical vertices and original face indices. The separate
diagnostics.json contains quality, precision stages and extrapolations.
Neural archives
also contain signed residuals and estimated displacements. Figures
01 and 05 use the complete 101³ extraction. Figure 02 is an orthographic
upper patch of the 201³ mesh with face mean z. Figures 03 and 04 compare
refinement. Figure 06 compares the parametric torus and 81³ extraction.
The 3D views use orthographic projection with equal physical scales.
Display winding follows the verified reversed flag for each archive.
Shading in 01 and 06 illustrates shape. Both torus panels use the same
light and color mapping. Figure 05, **Face-averaged phase-field residuals
at mesh vertices**, uses unshaded signed face averages of the vertex
residuals. PNG and PDF exports use 300 dpi
for raster layers. No visualization mesh substitutes for any measurement.

Agreement checks the sampled zero-level geometry. Representation of the
trained field, discretization of that field, radial quadrature sensitivity
and physical model accuracy are distinct questions. No diffuse-interface
functionals were evaluated, and no conclusions about physical equilibrium,
training convergence or historical constraints follow from these comparisons.
