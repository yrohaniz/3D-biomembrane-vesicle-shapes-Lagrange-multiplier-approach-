"""Independent float64 chain rule for the 3-20-10-1 phase field."""

import numpy as np


def sigmoid(a):
    """Return value and two derivatives without exponentiating positive inputs."""
    t = np.exp(-np.abs(a))
    value = np.where(a >= 0, 1.0, t) / (1 + t)
    first = t / (1 + t)**2
    return value, first, first * (1 - 2 * value)


def tanh(a):
    value = np.tanh(a)
    t = np.exp(-2 * np.abs(a))
    first = 4 * t / (1 + t)**2
    return value, first, -2 * value * first


def evaluate(coordinates, parameters):
    """Propagate values and traces (N,K) and spatial Jacobians (N,K,3)."""
    z = np.asarray(coordinates, dtype=np.float64)
    jac = np.broadcast_to(np.eye(3), (len(z), 3, 3))
    lap = np.zeros_like(z)
    for layer, activation in (("hidden0", sigmoid), ("hidden1", sigmoid),
                              ("out", tanh)):
        weight = parameters[layer + ".0.weight"]
        bias = parameters[layer + ".0.bias"]
        a = z @ weight.T + bias
        grad_a = weight @ jac
        lap_a = lap @ weight.T
        z, first, second = activation(a)
        lap = second * np.sum(grad_a**2, axis=-1) + first * lap_a
        jac = first[..., None] * grad_a

    gradient = jac[:, 0, :]
    return z, gradient, np.sum(gradient**2, axis=1, keepdims=True), lap
