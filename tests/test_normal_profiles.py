"""Analytic normal lines and deliberate departures from planar tanh."""
import numpy as np
import pytest

pytest.importorskip("scipy", reason="Bounded fits require vesicle-geometry")
from analysis.checkpoint_geometry import EPS, fibonacci
from analysis.normal_profiles import fit_widths, measure, peak_locations, sample_lines, summarize
from analysis.normal_profiles import decomposition, refinement
from analysis.normal_preactivation import (directional_derivatives, even_prediction,
                                           finite_differences, prediction_metrics)
from analysis.radial_geometry import sample


def planar(width, point, direction, count):
    center = np.array([point], dtype=float)
    normal = np.array([direction], dtype=float)
    normal /= np.linalg.norm(normal)
    rate = 1/(np.sqrt(2)*width)

    def field(x):
        return -np.tanh(rate*((x-center) @ normal[0]))

    s, phi, n, g = sample_lines(field, center, -rate*normal, count)
    np.testing.assert_allclose(n, normal, atol=1e-14, rtol=0)
    np.testing.assert_allclose(s, np.linspace(-.225, .225, count), atol=1e-16, rtol=0)
    assert s[count//2] == 0
    np.testing.assert_allclose(phi[0], -np.tanh(rate*s), atol=2e-14, rtol=0)
    fit, status = fit_widths(s, phi)
    assert not status["boundary"] and not status["failures"]
    result = measure(s, phi, g, fit)
    np.testing.assert_allclose(result["slope"], width, rtol=0, atol=1e-15)
    np.testing.assert_allclose(fit, width, rtol=2e-8, atol=0)
    assert result["fit_max"][0] < 1e-8
    assert result["odd_max"][0] < 3e-14
    assert result["rises"][0] == 0
    return result


def test_exact_plane():
    values = planar(EPS, [0, 0, 0], [1, 0, 0], 241)
    for key in ("source_max", "source_rms", "inside_reference", "outside_reference"):
        assert values[key][0] < 1e-15
    for side in ("inside", "outside"):
        assert abs(values[side+"_saturation"][0] - (1-np.tanh(3*np.sqrt(2)))) < 1e-15


@pytest.mark.parametrize("width", [.018, EPS, .085])
@pytest.mark.parametrize("count", [121, 241, 481])
def test_oblique_translated_plane(width, count):
    values = planar(width, [.3, -.6, .15], [-2, 1, 2], count)
    if width != EPS:
        assert values["source_rms"][0] > .05


def test_translated_sphere_with_radial_reconstruction():
    center = np.array([.21, -.08, .07])
    d = fibonacci(67)

    def field(x):
        return np.tanh((1-np.linalg.norm(x-center, axis=1))/(np.sqrt(2)*EPS))

    def gradient(x):
        offset = x-center
        unit = offset/np.linalg.norm(offset, axis=1)[:, None]
        return -unit*((1-field(x)**2)/(np.sqrt(2)*EPS))[:, None]

    r, grad, _ = sample(field, gradient, d)
    points = r[:, None]*d
    s, phi, n, g = sample_lines(field, points, grad)
    assert np.max(abs(n-d)) > .1
    np.testing.assert_allclose(n, points-center, atol=6e-13, rtol=0)
    fit, _ = fit_widths(s, phi)
    values = measure(s, phi, g, fit)
    assert values["source_max"].max() < 1e-11
    assert values["odd_max"].max() < 2e-11
    np.testing.assert_allclose(fit, EPS, atol=0, rtol=2e-8)
    np.testing.assert_allclose(values["slope"], EPS, atol=1e-15, rtol=0)


def test_distortion_preserves_slope_but_changes_fit():
    s = np.arange(-120, 121)*EPS/20
    u = s/(np.sqrt(2)*EPS)
    phi = -np.tanh(u+.05*u**3)
    fit, _ = fit_widths(s, phi[None])
    values = measure(s, phi[None], np.array([1/(np.sqrt(2)*EPS)]), fit)
    assert abs(values["slope"][0]-EPS) < 1e-15
    assert fit[0] < EPS
    assert values["odd_max"][0] < 1e-15
    assert 0 < values["fit_rms"][0] < values["source_rms"][0]
    assert values["relative_gap"][0] == pytest.approx(1-fit[0]/EPS, abs=1e-15)
    # An interior least-squares optimum has residual orthogonal to the tangent.
    z = s/(np.sqrt(2)*fit[0])
    assert abs(np.mean((phi+np.tanh(z))*z/np.cosh(z)**2)) < 2e-9


def test_even_perturbation():
    s = np.arange(-120, 121)*EPS/20
    base = -np.tanh(s/(np.sqrt(2)*EPS))
    even = .04*base**2*(1-base**2)
    phi = (base+even)[None]
    fit, _ = fit_widths(s, phi)
    # The even part is orthogonal to every odd candidate on a symmetric grid.
    np.testing.assert_allclose(fit, EPS, atol=0, rtol=2e-8)
    values = measure(s, phi, np.array([1/(np.sqrt(2)*EPS)]), fit)
    for key, expected in (("source_max", even.max()), ("odd_max", 2*even.max()),
                          ("source_rms", np.linalg.norm(even)/np.sqrt(len(s))),
                          ("inside_reference", even[0]), ("outside_reference", even[-1])):
        assert abs(values[key][0]-expected) < 1e-15


def test_positive_steps_and_extremum_location():
    s = np.arange(-3, 4)*EPS
    phi = np.array([[1., .75, .5, 0., -.5, -.75, -1.],
                    [.5, .625, .25, 0., -.75, -.5, -1.]])
    values = measure(s, phi, np.ones(2), np.full(2, EPS))
    np.testing.assert_array_equal(values["rises"], [0, 2])
    np.testing.assert_array_equal(values["largest_rise"], [0, .25])
    np.testing.assert_array_equal(values["total_rise"], [0, .375])
    points = np.eye(3)[:2]
    stats = summarize(values, points)["largest_rise"]
    assert stats["maximum_at"] == dict(ray=1, xyz=[0, 1, 0])
    assert stats["mean"] == stats["sd"] == stats["median"] == .125


def test_boundary_solution():
    s = np.arange(-60, 61)*EPS/10
    phi = -np.tanh(s/(np.sqrt(2)*EPS))
    fit, status = fit_widths(s, phi[None], (EPS*2, EPS*4))
    assert status["boundary"] == [0]
    assert fit[0] == 2*EPS


def test_failed_fit_reports_index():
    s = np.arange(-3, 4)*EPS
    rows = np.stack((-np.tanh(s/EPS), np.full_like(s, np.nan)))
    with pytest.raises(RuntimeError, match=r"failures at rows \[1\]"):
        fit_widths(s, rows)


def test_signed_peak_on_normal():
    s = np.arange(-3, 4)*EPS
    phi = -np.tanh(s/(np.sqrt(2)*EPS))
    phi[1] -= .125
    points = np.array([[1., 0., 0.]])
    normal = np.array([[.6, .8, 0.]])
    peaks = peak_locations(s, phi[None], np.array([EPS]), points, normal)
    for peak in peaks.values():
        assert peak["s"] == -2*EPS
        assert abs(peak["signed"]+.125) < 1e-15
        np.testing.assert_allclose(peak["xyz"], [.955, -.06, 0], atol=1e-15, rtol=0)


def test_line_guards():
    p = np.zeros((1, 3))
    grad = np.array([[-1., 0., 0.]])

    def field(x):
        return -x[:, 0]

    for bad in (np.zeros_like(p), np.full_like(p, np.nan)):
        with pytest.raises(ValueError, match="gradient"):
            sample_lines(field, p, bad)
    with pytest.raises(ValueError, match="orientation"):
        sample_lines(field, p, -grad)
    with pytest.raises(ValueError, match="domain"):
        sample_lines(field, p+2.6, grad)
    with pytest.raises(ValueError, match="center"):
        sample_lines(field, p+.01, grad)
    with pytest.raises(ValueError, match="odd"):
        sample_lines(field, p, grad, 120)


@pytest.mark.parametrize("a,b", [(.01, 0), (0, -.02), (.01, -.02)])
def test_parity_decomposition(a, b):
    s = np.arange(-40, 41)*EPS/20
    base = -np.tanh(s/(np.sqrt(2)*EPS))
    even = a*base**2
    odd = b*base**3
    phi = (base+even+odd)[None]
    rms = np.array([np.linalg.norm(even+odd)/np.sqrt(len(s))])
    component, metrics, pooled = decomposition(s, phi, np.array([EPS]), rms)
    np.testing.assert_allclose(component[0], even, atol=2e-16, rtol=0)
    for key, expected in (("even_rms", even), ("odd_residual_rms", odd)):
        assert abs(metrics[key][0]-np.linalg.norm(expected)/np.sqrt(len(s))) < 2e-16
    assert abs(pooled["even_fraction"]-np.dot(even, even)/(rms[0]**2*len(s))) < 1e-14
    assert abs(pooled["even_fraction"]+pooled["odd_fraction"]-1) < 1e-14
    # Re-optimizing the odd part alone must give the same width.
    fit, _ = fit_widths(s, np.stack((phi[0], base+odd)))
    assert abs(fit[0]-fit[1]) < 4e-8*EPS


def test_pooling_and_orthogonality_guard():
    s = np.arange(-1, 2)*EPS
    base = -np.tanh(s/(np.sqrt(2)*EPS))
    phi = base+np.array([[.01, 0, .01], [.02, 0, -.02]])
    fit = np.full(2, EPS)
    rms = np.sqrt(np.mean((phi-base)**2, axis=1))
    _, rows, pooled = decomposition(s, phi, fit, rms)
    assert abs(pooled["even_fraction"]-.2) < 1e-14
    assert abs(rows["even_fraction"].mean()-.5) < 1e-14
    with pytest.raises(ArithmeticError):
        decomposition(s, phi, fit, 2*rms)
    with pytest.raises(ValueError, match="symmetric"):
        decomposition(s+EPS, phi, fit, rms)


@pytest.mark.parametrize("amplitude", [0., 1e-12])
def test_unresolved_denominators(amplitude):
    import json

    s = np.arange(-2, 3)*EPS
    phi = -np.tanh(s[None]/(np.sqrt(2)*EPS))+amplitude
    even, metrics, pooled = decomposition(s, phi, np.array([EPS]), np.array([amplitude]))
    assert pooled == {"even_fraction": None, "odd_fraction": None}
    rows, report = prediction_metrics(s, even, np.ones(1), np.zeros(1))
    assert report["pooled_Q"] is None and report["resolved_peaks"] == 0
    summary = summarize({**metrics, **rows}, np.zeros((1, 3)))
    for key in ("even_fraction", "odd_fraction", "even_Q", "peak_abs_gap"):
        assert summary[key] == dict(defined=0, mean=None)
    json.dumps([summary, pooled, report], allow_nan=False)


def test_plateau_and_signed_width_counts():
    s = np.arange(-2, 3)*EPS
    phi = np.array([[1., .5, 0., -.5, -1.], [1., .5, 0., -.5, -.5],
                    [1., .5, 0., -.5, -.4]])
    g = np.ones(3)
    fit = np.array([.9, 1., 1.1])/np.sqrt(2)
    values = measure(s, phi, g, fit)
    extra, report = refinement(s, phi, g, {"F_nn": np.zeros(3)}, values)
    np.testing.assert_array_equal(values["rises"], [0, 0, 1])
    np.testing.assert_array_equal(extra["zero_increments"], [0, 1, 0])
    np.testing.assert_allclose(extra["max_increment"], [-.5, 0, .1], atol=1e-15, rtol=0)
    np.testing.assert_array_equal(abs(extra["signed_relative_gap"]), values["relative_gap"])
    assert report["strictly_decreasing"] == report["zero_increments"] == 1
    assert report["widths"] == dict(negative=1, equal=1, positive=1)


@pytest.mark.parametrize("b,c", [(0, 0), (0, 3), (2, 0), (-2, 0), (-2, 3), (2, -3)])
def test_preactivation_polynomial(b, c):
    import torch

    n = np.array([[.6, .8, 0.]])
    center = np.array([[.2, -.1, .4]])

    def affine(x):
        t = (x-torch.from_numpy(center)) @ torch.from_numpy(n[0])
        return -4*t + .5*b*t*t + c*t**3

    fn, fnn = directional_derivatives(affine, center, n)
    pn, pnn = directional_derivatives(lambda x: torch.tanh(affine(x)), center, n)
    np.testing.assert_allclose([fn, fnn, pn, pnn], [[-4], [b], [-4], [b]], atol=2e-14, rtol=0)
    s = np.arange(-240, 241)/1024
    f = -4*s+.5*b*s**2+c*s**3
    for estimate in finite_differences(s, f[None]).values():
        np.testing.assert_allclose(estimate, b, atol=1e-13, rtol=0)
    even = ((np.tanh(f)+np.tanh(f[::-1]))/2)[None]
    prediction = even_prediction(s, -fn, fnn)
    if b == 0:
        np.testing.assert_array_equal(even, np.zeros_like(even))
        np.testing.assert_array_equal(prediction, even)
    else:
        assert np.all(np.sign(even[0, 241:]) == np.sign(b))
        np.testing.assert_allclose(prediction[0], .5*b*s**2*(1-np.tanh(4*s)**2),
                                   atol=1e-16, rtol=0)


def test_quadratic_prediction_cubic_error_and_negative_quality():
    s = np.arange(-100, 101)/100
    b = np.array([.08, .04, .02])
    f = -2*s+.5*b[:, None]*s**2
    even = (np.tanh(f)+np.tanh(f[:, ::-1]))/2
    rows, _ = prediction_metrics(s, even, np.full(3, 2.), b)
    errors = rows["even_error_rms"]
    np.testing.assert_allclose(errors[:-1]/errors[1:], 8, rtol=.002, atol=0)
    rows, report = prediction_metrics(s, even, np.full(3, 2.), -b)
    assert np.all(rows["even_Q"] < 0) and report["pooled_Q"] < 0


def test_predicted_peak():
    from scipy.optimize import minimize_scalar

    g = np.array([2., 3.])
    s = np.arange(-100, 101)/100
    even = even_prediction(s, g, np.array([1., -1.]))
    rows, report = prediction_metrics(s, even, g, np.array([1., -1.]))
    for rate, peak in zip(g, rows["predicted_peak_s"]):
        optimum = minimize_scalar(lambda t: -(t/np.cosh(rate*t))**2,
                                  bounds=(0., 1.), method="bounded", options={"xatol": 1e-12})
        assert abs(peak-optimum.x) < 2e-8
        assert abs(rate*peak*np.tanh(rate*peak)-1) < 1e-14
    assert report["within_half_step"] == 2
