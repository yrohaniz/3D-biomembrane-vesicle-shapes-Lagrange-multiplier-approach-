"""Phase II-A: exercise the imported solver on small CPU batches."""
import hashlib
import io

import numpy as np
import pytest
import torch

import numpy_phase_field
import test_derivatives as ref
from test_checkpoint import CHECKPOINT, SHA256


@pytest.fixture
def solver(tmp_path, monkeypatch):
    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path))
    import phase_field_nn_v3 as original

    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(73)
        model = original.PhaseFieldNet().double().eval()
    assert all(p.dtype == torch.float64 and p.device.type == "cpu"
               for p in model.parameters())
    monkeypatch.setattr(original, "n_net", model, raising=False)
    return original


def points():
    return torch.tensor([[.2, -.4, .6], [-.7, .3, .1], [.9, .5, -.2],
                         [0, 0, 0]], dtype=torch.float64)


def signed_gradient(solver, r):
    p = r.clone().requires_grad_()
    return solver.auto_diff(solver.n_net(p), p)


def test_polynomial(solver, monkeypatch):
    monkeypatch.setattr(solver, "n_net", lambda p: ref.polynomial(p)[:, None])
    r = points()
    p = r.clone().requires_grad_()
    g = solver.auto_diff(solver.n_net(p), p)
    H = torch.stack([solver.auto_diff(component, p)
                     for component in g.unbind(1)], dim=1)
    exact = r.new_tensor([[[6*x, z, y], [z, 4, x], [y, x, -12*z*z]]
                          for x, y, z in r.tolist()])
    ref.check("signed", g, ref.exact_gradient(r))
    ref.check("full Hessian", H, exact)
    independent = ref.gradient(ref.polynomial(p), p)
    ref.check("Phase I gradient", g, independent)
    ref.check("Phase I Hessian", H, ref.hessian(p, independent))
    phi, norm, lap = solver.phi_dphi_d2phi(r, True, True)
    ref.check("field", phi, ref.polynomial(r)[:, None])
    ref.check("norm squared", norm, ref.exact_gradient(r).square().sum(1, True))
    ref.check("trace", lap, 6*r[:, :1] + 4 - 12*r[:, 2:]**2)


def test_flag_behavior(solver):
    """Characterize the baseline API, including its unsupported flag pair."""
    r = points().requires_grad_()
    _, norm, lap = solver.phi_dphi_d2phi(r, True, False)
    assert not r.requires_grad and norm.shape == (4, 1) and not lap.numel()
    with pytest.raises(IndexError, match="too many indices"):
        solver.phi_dphi_d2phi(r, second=True)
    assert r.requires_grad


def compare(label, fd, ad, atol, rtol=0):
    error = (fd - ad).detach().abs()
    print(f"{label} abs={error.max():.5e} rel={(error/ad.detach().abs()).max():.5e}")
    torch.testing.assert_close(fd, ad, atol=atol, rtol=rtol)


def test_network_space(solver):
    r = points()
    g = signed_gradient(solver, r)
    phi, norm, lap = solver.phi_dphi_d2phi(r, True, True)
    ref.check("network norm", norm, g.square().sum(1, True))
    with torch.no_grad():
        for h in (2e-4, 1e-4):
            pairs = [(solver.n_net(r+d), solver.n_net(r-d))
                     for d in h*torch.eye(3, dtype=r.dtype)]
            fd = torch.cat([(a-b)/(2*h) for a, b in pairs], 1)
            trace = sum((a-2*phi+b)/h**2 for a, b in pairs)
            compare(f"gradient {h}", fd, g, 1e-10)
            compare(f"trace {h}", trace, lap, 2e-7)


def test_network_parameters(solver):
    def objective():
        return solver.phi_dphi_d2phi(points(), True, True)[2].square().mean()

    params = list(solver.n_net.parameters())
    loss = objective()
    ad = torch.stack([v.flatten()[0] for v in torch.autograd.grad(loss, params)])
    print(f"J={loss.item():.6e} min sensitivity={ad.abs().min():.6e}")
    assert ad.numel() == 6 and ad.abs().min() > 1e-12

    def sample(entry, value):
        with torch.no_grad():
            entry.copy_(value)
        return objective().detach()

    for h in (1e-4, 1e-5):
        fd = []
        for param in params:
            entry = param.flatten()[0]
            base = entry.detach().clone()
            try:
                fd.append((sample(entry, base+h)-sample(entry, base-h))/(2*h))
            finally:
                with torch.no_grad():
                    entry.copy_(base)
        compare(f"parameters {h}", torch.stack(fd), ad, 1e-15, 1e-6)


def load_checkpoint_points(solver):
    data = CHECKPOINT.read_bytes()
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError("Unexpected checkpoint")
    state = torch.load(io.BytesIO(data), weights_only=True, map_location="cpu")
    solver.n_net.load_state_dict(state, strict=True)
    for name, p in solver.n_net.named_parameters():
        assert state[name].dtype == torch.float64 and torch.equal(p, state[name])
    return torch.tensor([[0, 0, 0], [1.5, 0, 0], [.935, 0, 0],
                         [.6, -.8, 0], [-.75, .35, -.2]], dtype=torch.float64)


def test_trained_derivatives(solver):
    r = load_checkpoint_points(solver)
    phi, norm, lap = solver.phi_dphi_d2phi(r, True, True)
    print("checkpoint phi", phi.detach().flatten().tolist())
    assert phi[0] > .99 and phi[1] < -.99 and phi.abs().min() < .2
    # Differentiate one row at a time, independent of the solver's batch sum.
    field = lambda x: solver.n_net(x.unsqueeze(0)).squeeze()
    g = torch.stack([torch.func.jacrev(field)(x) for x in r])
    trace = torch.stack([torch.func.hessian(field)(x).trace() for x in r])
    ref.check("trained gradient", signed_gradient(solver, r), g)
    ref.check("trained norm", norm, g.square().sum(1, True))
    ref.check("trained trace", lap, trace[:, None])


def original_outputs(solver, r):
    phi, norm, lap = solver.phi_dphi_d2phi(r, True, True)
    return tuple(v.detach().numpy() for v in
                 (phi, signed_gradient(solver, r), norm, lap))


def check_outputs(label, actual, expected):
    for name, a, b, atol in zip(("phi", "gradient", "norm2", "laplacian"),
                                actual, expected, (5e-14, 5e-13, 5e-12, 5e-12),
                                strict=True):
        assert a.shape == b.shape and a.dtype == b.dtype == np.float64
        assert np.isfinite(a).all() and np.isfinite(b).all()
        error = np.abs(a - b)
        mask = np.abs(b) >= 1e-8
        relative = error[mask] / np.abs(b[mask])
        maximum = f"{relative.max():.6e}" if relative.size else "n/a"
        print(f"{label} {name} abs={error.max():.6e} rel={maximum} "
              f"excluded={b.size - relative.size}")
        np.testing.assert_allclose(a, b, atol=atol, rtol=5e-13)


@pytest.mark.parametrize("case", ["seed73", "checkpoint"])
def test_numpy_chain_rule(solver, case):
    if case == "checkpoint":
        base = load_checkpoint_points(solver)
        extra = base.new_tensor([
            [.13, -.21, .32], [-1.41, .27, -.18], [.93, .04, -.06],
            [-.94, -.08, .03], [.58, -.82, .09], [.24, .71, -.55],
            [-.36, -.49, .78], [.81, .22, -.37],
        ])
        r = torch.cat((base, extra))
    else:
        r = points()
    parameters = {name: p.detach().numpy().astype(np.float64, copy=True)
                  for name, p in solver.n_net.named_parameters()}
    expected = numpy_phase_field.evaluate(r.numpy().copy(), parameters)
    check_outputs(case, original_outputs(solver, r), expected)


def test_checkpoint_batch_consistency(solver):
    r = load_checkpoint_points(solver)
    batch = original_outputs(solver, r)
    rows = [original_outputs(solver, row[None]) for row in r]
    individual = tuple(np.concatenate(values) for values in zip(*rows, strict=True))
    check_outputs("individual", individual, batch)
    order = [3, 2, 4, 0, 1]
    check_outputs("permuted", original_outputs(solver, r[order]),
                  tuple(v[order] for v in batch))
