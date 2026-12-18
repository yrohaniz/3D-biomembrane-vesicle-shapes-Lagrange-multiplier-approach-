"""Independent float64 CPU checks. No solver code or checkpoint is required."""

import torch

DTYPE = torch.float64


def check(label, actual, expected, atol=1e-12):
    """Report maximum absolute error. Allow roundoff even at analytic zeros."""
    print(f"{label}: max abs error {(actual - expected).detach().abs().max().item():.6e}")
    torch.testing.assert_close(actual, expected, atol=atol, rtol=0)


def gradient(field, points):
    """Summing gives pointwise gradients only because rows are independent."""
    return torch.autograd.grad(field.sum(), points, create_graph=True)[0]


def hessian(points, grad):
    """Retain the graph for parameter derivatives through the spatial trace."""
    return torch.stack([gradient(g, points) for g in grad.unbind(-1)], dim=-2)


def polynomial(points):
    """Use unequal curvatures and mixed terms to expose axis swaps."""
    x, y, z = points.unbind(-1)
    return x**3 + 2*y**2 - z**4 + x*y*z


def exact_gradient(points):
    """Analytic gradient of x^3 + 2y^2 - z^4 + xyz."""
    x, y, z = points.unbind(-1)
    return torch.stack((3*x**2 + y*z, 4*y + x*z, -4*z**3 + x*y), dim=-1)


def test_first_derivatives():
    """Check each signed spatial component at an asymmetric point."""
    p = torch.tensor([0.7, -0.3, 0.8], dtype=DTYPE, requires_grad=True)
    check("gradient", gradient(polynomial(p), p), exact_gradient(p))


def test_second_derivatives():
    """Check the entire Hessian, including mixed partials, and its trace."""
    p = torch.tensor([-0.4, 0.7, -0.6], dtype=DTYPE, requires_grad=True)
    x, y, z = p.tolist()
    expected = torch.tensor([[6*x, z, y], [z, 4, x], [y, x, -12*z**2]], dtype=DTYPE)
    H = hessian(p, gradient(polynomial(p), p))
    check("Hessian", H, expected)
    check("Laplacian", H.trace(), torch.tensor(6*x + 4 - 12*z**2, dtype=DTYPE))


def test_batch():
    """Verify one gradient and Laplacian per row, including the origin."""
    p = torch.tensor([[0, 0, 0], [0.3, -0.7, 1.2], [-0.9, 0.2, -0.5]],
                     dtype=DTYPE, requires_grad=True)
    g = gradient(polynomial(p), p)
    check("batch gradient", g, exact_gradient(p))
    lap = hessian(p, g).diagonal(dim1=-2, dim2=-1).sum(-1)
    check("batch Laplacian", lap, 6*p[:, 0] + 4 - 12*p[:, 2]**2)


def test_parameter_derivative():
    """For a^2 f, d/da of the spatial Laplacian is 2a times Laplacian(f)."""
    a = torch.nn.Parameter(torch.tensor(1.3, dtype=DTYPE))
    p = torch.tensor([0.3, -0.2, 0.7], dtype=DTYPE, requires_grad=True)
    lap = hessian(p, gradient(a.square() * polynomial(p), p)).trace()
    derivative, = torch.autograd.grad(lap, a)
    check("parameter", derivative, 2*a*(6*p[0] + 4 - 12*p[2]**2))


def test_network_finite_differences():
    """Compare a fixed 3-2-1 tanh network against centered value stencils."""
    weights = torch.tensor([[0.7, -0.4, 0.9], [-0.2, 0.8, 0.5]], dtype=DTYPE)
    bias = torch.tensor([0.1, -0.3], dtype=DTYPE)
    output = torch.tensor([0.6, -1.1], dtype=DTYPE)

    def network(p):
        return torch.tanh(weights @ p + bias) @ output

    p = torch.tensor([0.2, -0.4, 0.6], dtype=DTYPE, requires_grad=True)
    g = gradient(network(p), p)
    lap = hessian(p, g).trace()
    # Balance O(h^2) truncation against roundoff O(eps/h) or O(eps/h^2).
    h, k = 1e-5, 1e-4
    with torch.no_grad():
        axes = torch.eye(3, dtype=DTYPE)
        fd = torch.stack([(network(p+h*d) - network(p-h*d))/(2*h) for d in axes])
        fd_lap = sum((network(p+k*d) - 2*network(p) + network(p-k*d))/k**2
                     for d in axes)
    check("network gradient", g, fd, atol=1e-9)
    check("network Laplacian", lap, fd_lap, atol=2e-7)


def test_network_laplacian_parameter_derivatives():
    """Differentiate mean squared spatial trace through a sigmoid/tanh MLP."""
    points = torch.tensor([
        [0.2, -0.4, 0.6], [-0.7, 0.3, 0.1], [0.9, 0.5, -0.2],
    ], dtype=DTYPE, device="cpu", requires_grad=True)
    params = [torch.nn.Parameter(points.new_tensor(data)) for data in (
        [[0.7, -0.4, 0.9], [-0.2, 0.8, 0.5]], [0.1, -0.3],
        [[0.6, -1.1]], [0.4],
    )]

    def objective(w, b, v, c):
        hidden = torch.sigmoid(points @ w.T + b)
        field = torch.tanh(hidden @ v.T + c)
        curvature = hessian(points, gradient(field, points))
        return curvature.diagonal(dim1=-2, dim2=-1).sum(-1).square().mean()

    loss = objective(*params)
    analytic = torch.cat([g.flatten() for g in torch.autograd.grad(loss, params)])
    print(f"J={loss.item():.9e}, min |dJ|={analytic.abs().min().item():.6e}")
    assert loss.item() > 1e-8
    assert analytic.abs().min() > 1e-8  # All relative errors are meaningful.

    def perturbed(index, offset, delta):
        # Only the parameter copies are detached. Spatial AD remains active.
        copies = [p.detach().clone() for p in params]
        copies[index].flatten()[offset] += delta
        return objective(*copies).detach()

    for h in (1e-4, 1e-5, 1e-6):
        fd = torch.stack([
            (perturbed(i, j, h) - perturbed(i, j, -h)) / (2*h)
            for i, p in enumerate(params) for j in range(p.numel())
        ])
        # For smooth order-one inputs, budget h^2 for truncation and
        # eps/h for cancellation, with margin for composed spatial operations.
        atol = h**2 + 10*torch.finfo(DTYPE).eps/h
        rtol = 1e-7
        error = (fd - analytic).abs()
        print(f"h={h:g} max abs={error.max():.6e} "
              f"max rel={(error / analytic.abs()).max():.6e} "
              f"atol={atol:.6e} rtol={rtol:g}")
        torch.testing.assert_close(fd, analytic, atol=atol, rtol=rtol)
