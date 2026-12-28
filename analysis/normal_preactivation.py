"""Final affine output and fixed-line Taylor diagnostics for Phase II-B.3a."""
import hashlib
import io

import numpy as np
from scipy.optimize import brentq

from .checkpoint_geometry import CHECKPOINT, SHA256

RMS_FLOOR = np.sqrt(np.finfo(float).eps)
U_STAR = brentq(lambda u: u*np.tanh(u)-1, 0., 2., xtol=1e-15)


def ratio(numerator, denominator):
    """Ratios of mean squares. NaN marks unresolved rows until export."""
    return np.divide(numerator, denominator, where=denominator > RMS_FLOOR**2,
                     out=np.full_like(denominator, np.nan, dtype=float))


def model_functions():
    """Load a second, independent copy for comparison with the II-B.1 path."""
    import torch
    from phase_field_nn_v3 import PhaseFieldNet

    data = CHECKPOINT.read_bytes()
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError("Unexpected CPU checkpoint")
    state = torch.load(io.BytesIO(data), weights_only=True, map_location="cpu")
    if any(v.dtype != torch.float64 or not torch.isfinite(v).all() for v in state.values()):
        raise ValueError("Expected finite float64 parameters")
    with torch.device("cpu"):
        model = PhaseFieldNet().double().eval()
    model.load_state_dict(state, strict=True)
    model.requires_grad_(False)

    def affine(x):
        return model.out[0](model.hidden1(model.hidden0(x)))

    return affine, model


def directional_derivatives(function, points, normal):
    """Differentiate independent scalar displacements with constant base and normal."""
    import torch

    x, n = map(torch.from_numpy, (points, normal))
    s = torch.zeros(len(x), dtype=torch.float64, requires_grad=True, device="cpu")
    value = function(x+s[:, None]*n)
    first, = torch.autograd.grad(value.sum(), s, create_graph=True)
    if first.requires_grad:
        second, = torch.autograd.grad(first.sum(), s)
    else:
        second = torch.zeros_like(s)
    return first.detach().numpy(), second.detach().numpy()


def finite_differences(s, f):
    """Centered second differences on nested grids, then cancel the h² term."""
    j = len(s)//2
    estimates = {}
    for stride in (4, 2, 1):
        h = s[j+stride]
        key = f"fd_{len(s[::stride])}"
        estimates[key] = ((f[:, j+stride]-f[:, j])+(f[:, j-stride]-f[:, j]))/h**2
    coarse, middle, fine = estimates.values()
    estimates["richardson_241"] = (4*middle-coarse)/3
    estimates["richardson_481"] = (4*fine-middle)/3
    return estimates


def error_stats(error):
    absolute = abs(error)
    p50, p95, p99 = np.percentile(absolute, [50, 95, 99])
    return dict(max=absolute.max(), rms=np.sqrt(np.mean(error**2)),
                median=p50, p95=p95, p99=p99, ray=int(absolute.argmax()))


def evaluate(points, normal, s, phi, g):
    """Evaluate F directly at the same samples and check the exact tanh chain rule."""
    import torch

    affine, model = model_functions()
    f = np.empty_like(phi)
    with torch.inference_mode():
        for start in range(0, len(points), 32):
            batch = slice(start, start+32)
            xyz = points[batch, None, :] + s[None, :, None]*normal[batch, None, :]
            f[batch] = affine(torch.from_numpy(xyz.reshape(-1, 3))).numpy().reshape(-1, len(s))
    if not np.isfinite(f).all():
        raise ValueError("Nonfinite preactivation")
    forward_error = abs(np.tanh(f)-phi).max()
    mask = abs(phi) <= .95
    inverse_error = abs(np.arctanh(phi[mask])-f[mask]).max()
    if forward_error > 5e-14 or inverse_error > 6e-13:
        raise ArithmeticError("Preactivation reconstruction failed")

    fn, fnn = directional_derivatives(affine, points, normal)
    pn, pnn = directional_derivatives(model, points, normal)
    center = phi[:, len(s)//2]
    factor = 1-center**2
    chain_first = factor*fn + g
    chain_second = factor*(fnn-2*center*fn**2)-pnn
    if not (np.all(abs(pn+g) <= 2e-12) and np.all(abs(chain_first) <= 2e-12)
            and np.all(abs(chain_second) <= 2e-11)):
        raise ArithmeticError("Directional chain rule failed")

    estimates = finite_differences(s, f)
    fine = estimates["richardson_481"]
    # Estimate remaining fourth-order truncation and allow amplified value roundoff.
    truncation = abs(fine-estimates["richardson_241"])/15
    h = s[len(s)//2+1]
    if not np.all(abs(fine-fnn) <= 2*truncation+6e-13/h**2):
        raise ArithmeticError("Richardson verification failed")

    checks = dict(max_forward_error=forward_error, max_inverse_error=inverse_error,
                  inverse_nodes=int(mask.sum()), max_F_center=abs(f[:, len(s)//2]).max(),
                  first_at_zero=error_stats(fn+g), second_at_zero=error_stats(fnn-pnn),
                  first_chain=error_stats(chain_first), second_chain=error_stats(chain_second),
                  difference_errors={k: error_stats(v-fnn) for k, v in estimates.items()},
                  u_star=U_STAR, rms_floor=RMS_FLOOR)
    return f, dict(F_n=fn, F_nn=fnn, phi_n=pn, phi_nn=pnn, **estimates), checks


def even_prediction(s, g, fnn):
    """Leading even term, with no estimated coefficients beyond central derivatives."""
    return .5*fnn[:, None]*s**2/np.cosh(g[:, None]*s)**2


def prediction_metrics(s, even, g, fnn):
    predicted = even_prediction(s, g, fnn)
    error = even-predicted
    measured_ms = np.mean(even**2, axis=1)
    predicted_ms = np.mean(predicted**2, axis=1)
    error_ms = np.mean(error**2, axis=1)
    q = 1-ratio(error_ms, measured_ms)
    peak = abs(s[abs(even).argmax(axis=1)])
    expected = U_STAR/g
    peak[measured_ms <= RMS_FLOOR**2] = np.nan
    expected[predicted_ms <= RMS_FLOOR**2] = np.nan
    peak_gap = abs(peak-expected)
    i, j = np.unravel_index(abs(error).argmax(), error.shape)
    pooled_q = 1-ratio(error_ms.mean(), measured_ms.mean())
    metrics = dict(even_prediction_rms=np.sqrt(predicted_ms),
                   even_error_rms=np.sqrt(error_ms), even_error_max=abs(error).max(axis=1),
                   even_Q=q, even_peak_s=peak, predicted_peak_s=expected,
                   peak_abs_gap=peak_gap)
    report = dict(pooled_Q=float(pooled_q) if np.isfinite(pooled_q) else None,
                  pooled_even_rms=np.sqrt(measured_ms.mean()),
                  pooled_prediction_rms=np.sqrt(predicted_ms.mean()),
                  pooled_error_rms=np.sqrt(error_ms.mean()),
                  max_error=dict(ray=int(i), s=s[j], signed=error[i, j]),
                  negative_Q=int(np.sum(q < 0)), resolved_peaks=int(np.isfinite(peak_gap).sum()),
                  within_half_step=int(np.sum(peak_gap <= (s[1]-s[0])/2)))
    return metrics, report
