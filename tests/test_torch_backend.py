"""Backend invariants that do not depend on TensorFlow or a star catalog."""
import copy
import sys
import pytest
import torch

from satsim import image_generator, load_json
from satsim.image.epsf import build_epsf_lut
from satsim.image.fpa import add_counts, downsample
from satsim.math import fftconv2p
from satsim.util.system import resolve_device


@pytest.mark.parametrize("shape", [(21, 27), (24, 30), (21, 30)])
@pytest.mark.parametrize("oversample", [1, 2])
def test_phase_lut_matches_independent_impulse_convolution(shape, oversample):
    osf = 3
    psf = torch.rand(shape, generator=torch.Generator().manual_seed(4))
    psf /= psf.sum()
    lut = build_epsf_lut(psf, osf, 5, phase_oversample=oversample)
    y, x = (dim // osf // 2 for dim in shape)
    for i in range(len(lut)):
        for j in range(len(lut)):
            offsets = [(v + (0.5 if oversample > 1 else 0)) / oversample for v in (i, j)]
            impulse = add_counts(torch.zeros_like(psf), [y*osf + offsets[0]], [x*osf + offsets[1]],
                                 [1.], interpolation="bilinear")
            expected = downsample(fftconv2p(impulse, psf, pad=1), osf)
            torch.testing.assert_close(lut[i, j], expected[y-2:y+3, x-2:x+3], atol=2e-7, rtol=1e-5)


def test_unavailable_gpu_fails_explicitly(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert resolve_device("auto").type == "cpu"
    with pytest.raises(RuntimeError, match="unavailable"):
        resolve_device("cuda:0")


def test_hidden_devices_fall_back_to_cpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 0)
    assert resolve_device("auto").type == "cpu"
    with pytest.raises(RuntimeError, match="unavailable"):
        resolve_device("cuda:0")


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_frame_placement_does_not_leak(device):
    if device.startswith("cuda") and (not torch.cuda.is_available() or not torch.cuda.device_count()):
        pytest.skip("CUDA required")
    before = torch.empty(0).device
    config = load_json("tests/config_static.json")
    config["fpa"].update(height=64, width=96, num_frames=2)
    config["sim"].update(padding=10, temporal_osf=3)
    config["geometry"]["stars"]["mode"] = "none"
    frames = image_generator(copy.deepcopy(config), device=device, num_sets=1)
    for _ in range(2):
        frame = next(frames)
        assert frame.device == torch.device(device)
        assert torch.isfinite(frame).all()
        assert torch.empty(0).device == before and torch.is_grad_enabled()
    assert "tensorflow" not in sys.modules


def test_simultaneous_samples_keep_separate_directories(tmp_path):
    from datetime import datetime
    from concurrent.futures import ThreadPoolExecutor
    from satsim.satsim import _create_sample_directory

    tick = datetime(2026, 1, 1)
    with ThreadPoolExecutor(max_workers=3) as pool:
        paths = list(pool.map(lambda _: _create_sample_directory(tmp_path, tick), range(3)))
    assert len(set(paths)) == len(list(tmp_path.iterdir())) == 3


@pytest.mark.parametrize("enabled", [None, False, True])
def test_star_annotation_switch_preserves_segmentation(enabled):
    config = load_json("tests/config_static.json")
    config["fpa"].update(height=64, width=96, num_frames=1)
    config["sim"].update(padding=10, temporal_osf=2, save_segmentation=True,
                         star_annotation_threshold=14)
    if enabled is not None:
        config["sim"]["save_star_annotations"] = enabled
    frame = next(image_generator(config, with_meta=True, device="cpu", num_sets=1))
    assert (frame[12] is not None) == (enabled is not False)
    assert frame[13]["star_segmentation"].shape == (64, 96)
