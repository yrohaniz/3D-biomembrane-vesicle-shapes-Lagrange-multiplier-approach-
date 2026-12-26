"""Exact integration, invalid topology and optional Cartesian extraction tests."""
import numpy as np
import pytest

pytest.importorskip("skimage", reason="Cartesian mesh tests require vesicle-geometry")
from analysis.mesh_geometry import benchmark, differences, grid, measure, moments, reconstruct, topology
from analysis.mesh_diagnostics import quality, richardson

TET = np.vstack((np.zeros(3), np.eye(3)))
FACES = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
ROT = np.array([[1, 8, 4], [8, 1, -4], [-4, 4, -7]])/9


def exact_mesh(kind):
    if kind == "tetrahedron":
        return (TET, FACES, (3+np.sqrt(3))/2, 1/6, np.full(3, .25),
                (4*np.eye(3)-np.ones((3, 3)))/80)
    size, center, q = np.ones(3), np.zeros(3), np.eye(3)
    if kind == "cuboid":
        size, center, q = np.array([3., 1.5, .75]), np.array([2., -.8, .6]), ROT
    v = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
                  [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]])
    quads = np.array([[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4],
                      [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]])
    faces = np.vstack((quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]))
    return (((v-.5)*size)@q.T+center, faces, 2*size@np.roll(size, 1),
            size.prod(), center, (q*(size**2/12))@q.T)


@pytest.mark.parametrize("kind", ["tetrahedron", "cube", "cuboid"])
def test_exact(kind):
    v, f, area, volume, center, cov = exact_mesh(kind)
    expected = area, volume, center, cov
    for ref in ((0, 0, 0), (4., -2., 3.)):
        actual = moments(v, f, ref)
        errors = [np.max(np.abs(x-y)) for x, y in zip(actual, expected)]
        print(kind, ref, [float(x) for x in errors])
        assert max(errors) < 2e-13
    for sign in (1, -1):
        row = measure(v, f[:, ::sign], lambda p: center-p)
        assert row["genus"] == 0 and row["reversed"] == (sign < 0)
        assert row["raw_volume"] == pytest.approx(sign*volume, abs=1e-14, rel=0)
        np.testing.assert_allclose(row["covariance"], cov, rtol=0, atol=1e-14)


@pytest.mark.parametrize("case,match", [
    ("open", "Boundary"), ("missing", "Boundary"), ("extra", "nonmanifold"),
    ("invalid", "index"), ("negative", "index"), ("duplicate", "Duplicate"),
    ("repeated", "Repeated"), ("collinear", "Zero area"), ("flip", "winding"),
    ("nan", "vertices"), ("pinch", "vertex links"),
])
def test_invalid_mesh(case, match):
    v, f = TET.copy(), FACES.copy()
    if case == "open":
        v, f = v[:3], f[:1]
    elif case == "missing":
        f = f[:-1]
    elif case == "extra":
        v, f = np.vstack((v, [1, 1, 1])), np.vstack((f, [0, 1, 4]))
    elif case in ("negative", "invalid"):
        f[0, 0] = -1 if case == "negative" else len(v)
    elif case == "duplicate":
        f = np.vstack((f, f[0, ::-1]))
    elif case == "repeated":
        f[0, 0] = f[0, 1]
    elif case == "collinear":
        v[2] = 2*v[1]
    elif case == "flip":
        f[0] = f[0, ::-1]
    elif case == "nan":
        v[1, 0] = np.nan
    elif case == "pinch":
        v = np.vstack((v, -v[1:]))
        f = np.vstack((f, np.where(f == 0, 0, f+3)))
    with pytest.raises(ValueError, match=match):
        topology(v, f)


def test_disjoint():
    v, f = np.vstack((TET, TET+2)), np.vstack((FACES, FACES+4))
    info = topology(v, f)
    assert info["components"] == 2 and info["genus"] is None
    with pytest.raises(ValueError, match="nesting"):
        measure(v, f, None)


@pytest.mark.parametrize("name", ["quadratic", "scaled", "translated", "prolate",
                                  "oblate", "rotated", "torus", "tanh"])
def test_implicit(name):
    field, grad, exact = benchmark(name)
    shape = (81, 85, 89) if name == "translated" else (81,)*3
    row, _ = reconstruct(field, grad, shape)
    assert row["genus"] == int(name == "torus")
    assert row["raw_volume"] < 0 and row["corrected_cos_min"] > 0
    assert row["chi"] == (0 if name == "torus" else 2)
    # At h=0.0375, the smallest curvature radius is 0.283 (torus).
    # Allow errors of order (h/radius)^2 with tighter limits for quadrics.
    if "area" in exact:
        exact["reduced"] = 6*np.sqrt(np.pi)*exact["volume"]/exact["area"]**1.5
    for key, target in exact.items():
        np.testing.assert_allclose(row[key], target, rtol=.009 if name == "torus" else .003,
                                   atol=.0004 if key in ("centroid", "covariance") else 0)
    if name == "rotated":
        assert np.min(abs(np.diag(row["axes"] @ ROT))) > .9999
    if name == "translated":
        assert len(set(row["spacing"])) == 3


@pytest.mark.parametrize("name", ["quadratic", "tanh"])
def test_profile_refinement(name):
    field, grad, exact = benchmark(name)
    errors = []
    for n in (51, 101):
        row, _ = reconstruct(field, grad, (n,)*3)
        errors.append(abs(row["volume"]-exact["volume"]))
    assert errors[1] < errors[0]


def test_bad_fields():
    for value in (np.nan, 1.):
        with pytest.raises(ValueError):
            grid(lambda p: np.full(len(p), value), (5,)*3)


@pytest.mark.parametrize("angle,expected", [
    (0., 0.), (np.pi, 0.), (np.pi/2, np.sqrt(2)), (1e-10, 1e-10),
])
def test_axis_distance(angle, expected):
    ref = np.eye(3)
    s, c = np.sin(angle), np.cos(angle)
    if angle == np.pi/2:
        c = 0.  # Exactly orthogonal, not a small positive dot product.
    axes = np.array([[c, s, 0.], [-s, c, 0.], [0., 0., 1.]])
    diff = differences({"axes": axes}, {"axes": ref})["axes"]
    np.testing.assert_allclose(diff["relative"], [expected, expected, 0], atol=1e-15, rtol=0)
    np.testing.assert_allclose(diff["degrees"][:2], np.degrees(min(angle, np.pi-angle)),
                               atol=1e-13, rtol=0)


@pytest.mark.parametrize("reverse", [True, False])
def test_display_winding(reverse):
    from analysis.mesh_figures import outward_faces

    raw = (FACES[:, ::-1] if reverse else FACES).copy()
    original = raw.copy()
    oriented = outward_faces(raw, {"reversed": reverse})
    np.testing.assert_array_equal(raw, original)
    np.testing.assert_array_equal(oriented, FACES)
    a, b, c = TET[oriented].transpose(1, 0, 2)
    assert np.all((np.cross(b-a, c-a)*((a+b+c)/3-.25)).sum(1) > 0)


def test_cube_quality():
    v, f, *_ = exact_mesh("cube")
    def gradient(p):
        return -np.sign(p)*(abs(p) == .5)

    stats = quality(v, f, gradient)
    assert stats["aspect"]["median"] == 2
    assert stats["edge"]["median"] == 1
    assert stats["edge"]["max"] == pytest.approx(np.sqrt(2))
    assert stats["area"]["min"] == .5
    assert stats["rms_deg"] == stats["outliers"]["count"] == 0


def test_second_order_sequence():
    exact = {"area": 4., "volume": 2., "reduced": .75}
    data = {f"checkpoint_{n}": {k: x + 1/4**i for k, x in exact.items()}
            for i, n in enumerate((51, 101, 201, 401))}
    for k, result in richardson(data, exact).items():
        assert result["orders"] == [2., 2.]
        assert result["estimate"] == exact[k]
