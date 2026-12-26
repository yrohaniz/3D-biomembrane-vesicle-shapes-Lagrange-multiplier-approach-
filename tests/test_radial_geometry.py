"""Exact intersections and normals for solid-moment benchmarks."""
import json

import numpy as np
import pytest

from analysis import radial_geometry as radial
from analysis.radial_figures import principal_view
from analysis.radial_geometry import OMEGA, integrate, quadrature, sample


@pytest.mark.parametrize("method,n", [("F", 4096), ("GL", 48)])
def test_quadrature(method, n):
    d, w = quadrature(method, n)
    assert len(np.unique(d, axis=0)) == len(d)
    assert abs(w.sum()-OMEGA) < 1e-13
    assert (w > 0).all()
    np.testing.assert_allclose(np.linalg.norm(d, axis=1), 1, atol=1e-15, rtol=0)
    np.testing.assert_allclose((d.T*w)@d/OMEGA, np.eye(3)/3,
                               atol=2e-5 if method == "F" else 1e-13, rtol=0)


def surface_area(a, b, c):
    if a == c:
        return OMEGA*a*a
    e = np.sqrt(1-(c/a)**2)
    if b == c:
        return 2*np.pi*c**2*(1+a*np.arcsin(e)/(c*e))
    if a == b:
        return 2*np.pi*a**2*(1+(1-e**2)*np.arctanh(e)/e)


@pytest.mark.parametrize("name,sizes", [
    ("unit", [1., 1., 1.]), ("scaled", [1.7]*3), ("translated", [1.2]*3),
    ("prolate", [1.5, 1., 1.]), ("oblate", [1.2, 1.2, .8]),
    ("rotated", [1.4, 1.1, .85]),
])
def test_exact_geometry(name, sizes):
    d, w = quadrature("GL", 48)
    center = np.array([.24, -.17, .11]) if name == "translated" else np.zeros(3)
    rotation = np.eye(3)
    if name == "rotated":
        rotation = np.array([[1, 8, 4], [8, 1, -4], [-4, 4, -7]]) / 9
    s = np.array(sizes)
    u, h = (d@rotation)/s, (center@rotation)/s
    a, b = np.sum(u*u, axis=1), u@h
    r = (b+np.sqrt(b*b+a*(1-h@h)))/a
    inward = ((h-r[:, None]*u)/s)@rotation.T
    out, normal, da, width = integrate(d, w, r, inward, np.zeros_like(r))
    volume = OMEGA*np.prod(s)/3
    cov = (rotation*(s**2/5))@rotation.T
    errors = [abs(out["volume"]-volume), np.max(abs(out["centroid"]-center)),
              np.max(abs(out["covariance"]-cov)), np.max(abs(out["lengths"]-s)),
              np.max(abs(out["eigenvalues"]-s**2/5))]
    area = surface_area(*s)
    if area is not None:
        errors.extend([abs(out["area"]-area),
                       abs(out["reduced"]-6*np.sqrt(np.pi)*volume/area**1.5)])
    for i, length in enumerate(s):
        if sum(s == length) == 1:
            errors.append(abs(1-abs(out["axes"][i]@rotation[:, i])))
    print(name, "absolute errors", [f"{e:.3g}" for e in errors])
    assert max(map(abs, errors)) < 1e-11
    axes = np.array(out["axes"])
    np.testing.assert_allclose(axes@axes.T, np.eye(3), atol=1e-13, rtol=0)
    np.testing.assert_allclose(out["covariance"], np.transpose(out["covariance"]), atol=1e-14)
    assert abs(out["cube_error"]) < 1e-13 and abs(out["reduced_error"]) < 1e-13
    assert out["gap"] >= -1e-12
    assert np.all((d*normal).sum(1) > 0)
    assert np.isclose(da@width/da.sum(), out["area_width"][0], rtol=1e-14, atol=0)


@pytest.mark.parametrize("index,value", [(0, 0), (1, -1), (1, .01), (2, 0),
                                        (2, np.inf), (3, np.nan), (3, 0), (4, .5)])
def test_invalid_inputs(index, value):
    d, w = quadrature("GL", 8)
    args = [d, w, np.ones(len(d)), -d, np.zeros(len(d))]
    args[index][0] = value
    with pytest.raises(ValueError):
        integrate(*args)


def test_normals_and_isoperimetry():
    d = np.vstack((np.eye(3), -np.eye(3)))
    w = np.full(6, OMEGA/6)
    for gradient in (d, np.roll(d, 1, axis=1)):
        with pytest.raises(ValueError, match="normal"):
            integrate(d, w, np.ones(6), gradient, np.zeros(6))
    with pytest.raises(ValueError, match="Isoperimetric"):
        integrate(d, w, np.arange(1., 7.), -d, np.zeros(6))


def test_bad_rays():
    with pytest.raises(ValueError, match="multiple: 3"):
        sample(lambda x: np.prod(np.array([.5, 1., 1.5])-np.linalg.norm(x, axis=1)[:, None],
                                 axis=1), None, np.eye(3))
    with pytest.raises(ValueError, match="boundary"):
        sample(lambda x: np.ones(len(x)), None, np.eye(3))


def test_fibonacci_sphere():
    d, w = quadrature("F", 4096)
    r = np.full(len(d), 1.3)
    out, _, _, _ = integrate(d, w, r, -d, np.zeros_like(r))
    assert abs(out["area"] - OMEGA*1.3**2) < 1e-12
    assert abs(out["volume"] - OMEGA*1.3**3/3) < 1e-12
    assert abs(out["reduced"] - 1) < 1e-13
    # Equal weights integrate constants exactly but only approximate moments.
    assert out["offset"] < 2e-5
    np.testing.assert_allclose(out["covariance"], np.eye(3)*1.3**2/5,
                               rtol=0, atol=2e-5)


def test_permuted_crossings(monkeypatch):
    ids = np.array([2, 0, 1])
    lengths = np.array([.8, 1., 1.2])
    monkeypatch.setattr(radial, "crossings", lambda *args: (ids, lengths[ids]))
    r, grad, phi = sample(lambda p: 1-np.sum((p/lengths)**2, axis=1),
                          lambda p: -2*p/lengths**2, np.eye(3))
    np.testing.assert_array_equal(r, lengths)
    np.testing.assert_allclose(grad, np.diag(-2/lengths))
    np.testing.assert_array_equal(phi, np.zeros(3))


@pytest.mark.parametrize("ids", [[0, 1], [0, 1, 1], [-1, 0, 1], [1, 2, 3],
                                 [0., 1., 2.], [0., .5, 2.]])
def test_invalid_crossing_ids(monkeypatch, ids):
    monkeypatch.setattr(radial, "crossings", lambda *args: (np.array(ids), np.ones(len(ids))))
    with pytest.raises(ValueError, match="IDs|Missing"):
        sample(lambda p: 1-np.sum(p*p, axis=1), None, np.eye(3))


def test_change_reporting():
    with np.errstate(all="raise"):
        result = radial.changes([.1, 0., -3.], [0., -1e-16, -2.])
        assert result == dict(absolute=[.1, 1e-16, 1.], relative=[None, None, .5])
        assert radial.changes(0., 0.) == dict(absolute=0., relative=None)
        assert radial.changes(6., 4.) == dict(absolute=2., relative=.5)
    assert json.loads(json.dumps(result, allow_nan=False)) == result


def test_translated_rotated_ellipsoid():
    d, w = quadrature("GL", 48)
    rotation = np.array([[1, 8, 4], [8, 1, -4], [-4, 4, -7]]) / 9
    lengths = np.array([1.4, 1.1, .85])
    center = np.array([.13, -.08, .17])
    # In unit-ball coordinates, intersect using the closest point on the line.
    u = (d @ rotation)/lengths
    h = (center @ rotation)/lengths
    speed = np.linalg.norm(u, axis=1)
    unit = u/speed[:, None]
    along = unit @ h
    perpendicular = h - along[:, None]*unit
    r = (along + np.sqrt(1 - np.sum(perpendicular**2, axis=1)))/speed
    grad = ((h-r[:, None]*u)/lengths) @ rotation.T
    row = integrate(d, w, r, grad, np.zeros_like(r))[0]
    summary, delta = radial.deviations(d, w, r, row)
    print("ellipsoid maximum radial error", summary["max_absolute"])
    np.testing.assert_allclose(delta, 0., atol=1e-11, rtol=0)
    assert abs(summary["relative_volume"]) < 1e-11
    axes = np.array(row["axes"])
    camera = principal_view(axes)
    np.testing.assert_allclose(np.linalg.norm(np.cross(axes, camera), axis=1),
                               np.sqrt(2/3), atol=1e-13, rtol=0)


@pytest.mark.parametrize("distance", [1., 2.])
def test_origin_must_be_inside(distance):
    with pytest.raises(ValueError, match="inside"):
        radial.ellipsoid_radius(np.eye(3), [distance, 0., 0.], np.eye(3)/5)
