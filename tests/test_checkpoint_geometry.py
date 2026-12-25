"""Manufactured geometries with exact ray intersections."""
import numpy as np
import pytest

from analysis.checkpoint_geometry import crossings, fibonacci, TOL


@pytest.mark.parametrize("axes,center", [
    ([1., 1., 1.], [0., 0., 0.]),
    ([.8, 1.4, 1.1], [0., 0., 0.]),
    ([1., 1., 1.], [.2, -.13, .05]),
    ([.8, 1.4, 1.1], [-.14, .23, .12]),
])
def test_quadric(axes, center):
    d = fibonacci(137)  # Exercise more than two scan batches.
    np.testing.assert_allclose(np.linalg.norm(d, axis=1), 1, atol=1e-15, rtol=0)

    def field(x):
        return 1 - np.sum(((x-center)/axes)**2, axis=1)

    ids, radii = crossings(field, d, 128)
    np.testing.assert_array_equal(ids, np.arange(len(d)))
    # Positive quadratic root for a ray starting inside the quadric.
    u = d / axes
    c = np.array(center) / axes
    a = np.sum(u*u, axis=1)
    b = u @ c
    expected = (b + np.sqrt(b*b + a*(1 - c@c))) / a
    np.testing.assert_allclose(radii, expected, atol=TOL, rtol=0)


def test_outside_sphere_multiple_and_missing():
    def field(x):
        return .37**2 - np.sum((x-[1., 0., 0.])**2, axis=1)

    ids, radii = crossings(field, np.eye(3), 128)
    np.testing.assert_array_equal(ids, [0, 0])
    np.testing.assert_allclose(radii, [.63, 1.37], atol=TOL, rtol=0)


def test_exact_grid_zeros_counted_once():
    def field(x):
        return 1 - np.sum(x*x, axis=1)

    ids, radii = crossings(field, np.eye(3), 16, bound=2.)
    np.testing.assert_array_equal(ids, [0, 1, 2])
    np.testing.assert_array_equal(radii, np.ones(3))
