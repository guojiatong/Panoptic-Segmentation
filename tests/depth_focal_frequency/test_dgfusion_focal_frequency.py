"""Check the frequency loss and both sensor heads in a prepared DGFusion run."""

import sys
from pathlib import Path
from types import SimpleNamespace

import torch


def check(activity):
    torch.manual_seed(12)
    logits = torch.randn(2, 2, 5, 7, requires_grad=True)
    target = torch.rand_like(logits) > 0.75
    valid = torch.ones_like(target[:, :1])
    difference = torch.fft.fft2(logits.sigmoid(), norm="ortho") - torch.fft.fft2(target.float(), norm="ortho")
    magnitude = difference.abs()
    weights = (magnitude / magnitude.amax(dim=(-2, -1), keepdim=True)).detach()
    expected = (weights * magnitude.square()).mean()
    torch.testing.assert_close(activity.focal_frequency_loss(logits, target, valid), expected)

    valid[0, :, :, -2:] = False
    valid[1] = False
    loss = activity.focal_frequency_loss(logits, target, valid)
    gradient, = torch.autograd.grad(loss, logits)
    assert torch.isfinite(gradient).all() and gradient.count_nonzero()
    assert not gradient.masked_select(~valid).count_nonzero()
    torch.testing.assert_close(loss, activity.focal_frequency_loss(logits[:1], target[:1], valid[:1]))
    empty = activity.focal_frequency_loss(logits, target, torch.zeros_like(valid))
    assert empty.item() == 0 and not torch.autograd.grad(empty, logits)[0].count_nonzero()

    shapes = {"res3": SimpleNamespace(channels=4, stride=8), "res5": SimpleNamespace(channels=8, stride=32)}
    cfg = SimpleNamespace(RADAR_WEIGHT=1.0, EVENT_WEIGHT=1.0, FREQUENCY_WEIGHT=1.0)
    heads = activity.SensorActivityHeads(shapes, cfg)
    cfg.FREQUENCY_WEIGHT = 0.0
    baseline = activity.SensorActivityHeads(shapes, cfg)
    baseline.load_state_dict(heads.state_dict())
    features = {
        "res3": {"CAMERA": torch.randn(2, 4, 5, 7, requires_grad=True)},
        "res5": {"CAMERA": torch.randn(2, 8, 2, 2, requires_grad=True)},
    }
    labels = torch.cat((target[:1, :1], target[:1], valid[:1]), dim=1)[0, :, :, :-2]
    samples = [{"gt_sensor_activity": labels}, {"gt_sensor_activity": torch.zeros_like(labels)}]
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        losses = heads(features, samples)
        baseline_losses = baseline(features, samples)
    assert tuple(losses) == heads.loss_names
    assert tuple(baseline_losses) == baseline.loss_names == activity.LOSS_NAMES
    for name, value in baseline_losses.items():
        torch.testing.assert_close(losses[name], value)
    for name, head in zip(activity.FREQUENCY_LOSS_NAMES, (heads.radar, heads.event)):
        value = losses[name]
        assert value.dtype == torch.float32 and torch.isfinite(value) and value > 0
        gradients = torch.autograd.grad(value, (head.local.weight, features["res3"]["CAMERA"]), retain_graph=True)
        assert all(torch.isfinite(g).all() and g.count_nonzero() for g in gradients)
    print("PASS upstream equation, masked gradients, mixed precision, and radar/event loss registration")


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent / "DGFusion/dgfusion/modeling"))
    import sensor_activity

    check(sensor_activity)
