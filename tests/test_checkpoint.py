"""Check the tagged CPU artifact without executing the training entry point."""

import hashlib
import io
from pathlib import Path

import torch

CHECKPOINT = (Path(__file__).resolve().parents[1] / "saved_model_0"
              / "prime_PhaseField_150000Epoch_cpu.pt")
SHA256 = "c65921c6cb42cb32a8852351883878dbd7141fa42d74e7481f59fc796a308853"
SHAPES = {
    "hidden0.0.weight": (20, 3),
    "hidden0.0.bias": (20,),
    "hidden1.0.weight": (10, 20),
    "hidden1.0.bias": (10,),
    "out.0.weight": (1, 10),
    "out.0.bias": (1,),
}


def test_cpu_checkpoint(tmp_path, monkeypatch):
    """Hash the exact bytes to be loaded, then verify native precision and inference."""
    data = CHECKPOINT.read_bytes()
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError("CPU checkpoint differs from the tagged baseline")
    state = torch.load(io.BytesIO(data), weights_only=True, map_location="cpu")
    assert set(state) == set(SHAPES)
    for name, shape in SHAPES.items():
        tensor = state[name]
        assert tensor.shape == shape, name
        assert tensor.dtype == torch.float64, (name, tensor.dtype)
        assert tensor.device.type == "cpu", name
        assert torch.isfinite(tensor).all(), name

    # pyplot can write a font cache even though the solver's main block is guarded.
    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path))
    from phase_field_nn_v3 import PhaseFieldNet

    with torch.random.fork_rng(devices=[]):
        model = PhaseFieldNet().double()
    model.load_state_dict(state, strict=True)
    parameters = dict(model.named_parameters())
    assert parameters.keys() == state.keys()
    for name, parameter in parameters.items():
        assert parameter.device.type == "cpu", name
        assert parameter.dtype == torch.float64, name
        assert torch.isfinite(parameter).all(), name
        assert torch.equal(parameter, state[name]), name
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == 301

    points = torch.tensor([
        [0, 0, 0], [0.5, 0, 0], [1, 0, 0], [-1, 0, 0],
        [0, 1, 0], [0, 0, 1], [0.6, -0.8, 0], [1.5, 0, 0],
    ], dtype=torch.float64)
    model.eval()
    with torch.inference_mode():
        values = model(points)
    assert values.shape == (len(points), 1)
    assert values.dtype == torch.float64
    assert torch.isfinite(values).all()
    assert (values.abs() <= 1).all()
    # Recorded outputs in point order. Allow CPU reduction and activation
    # roundoff on the unit tanh scale. No geometric condition is imposed.
    reference = torch.tensor([
        0.9999999641386558, 0.9999980678212697,
        -0.8296806442638678, -0.8537248020433256,
        0.9949746783381828, -0.9120665831606458,
        0.4902924829608742, -0.9999997468374678,
    ], dtype=torch.float64)
    check_error = (values.flatten() - reference).abs().max().item()
    print(f"prediction max abs error {check_error:.6e} (atol=1e-12, rtol=0)")
    torch.testing.assert_close(values.flatten(), reference, atol=1e-12, rtol=0)
    for point, value in zip(points.tolist(), values.flatten().tolist()):
        print(f"phi{tuple(point)} = {value:.16g}")
