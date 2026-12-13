"""GPU deposition remains accurate as successive calls change inputs."""
import numpy as np
import pytest
import torch
from satsim.util.system import tensor

import satsim.image.epsf as epsf
from satsim.image.epsf import transform_and_add_epsf
from tests.epsf_helpers import assert_equivalent, deterministic_ops, float64_midpoint_bilinear_reference, quadratic_warp


@pytest.mark.skipif(not torch.cuda.device_count(), reason='GPU required')
@pytest.mark.parametrize('dtype', [torch.float32, torch.float64], ids=['float32', 'float64'])
@pytest.mark.parametrize('warp', [False, True], ids=['affine', 'nonlinear'])
def test_gpu_deposition_varying_shapes_values_and_optics(dtype, warp):
    rng = np.random.default_rng(65)
    pad, osf = 2, 3
    # Reuse shapes after intervening calls, changing LUT values as well as stars.
    for count, shape in [(1, (12, 15)), (7, (14, 17)), (0, (12, 15)), (3, (12, 15)), (7, (14, 17))]:
        lut = rng.uniform(.01, 1, (osf, osf, 5, 5)).astype(torch.empty((), dtype=dtype).numpy(force=True).dtype)
        lut /= lut.sum(axis=(2, 3), keepdims=True)
        rows = rng.uniform(-1, (shape[0] + 2 * pad) * osf + 1, count).astype(np.float32)
        cols = rng.uniform(-1, (shape[1] + 2 * pad) * osf + 1, count).astype(np.float32)
        if count == 1:
            rows[0], cols[0] = (shape[0] / 2 + pad) * osf, (shape[1] / 2 + pad) * osf
        flux = np.geomspace(1, 10000, count).astype(np.float32)
        crop = dict(threshold_pe=100, kernel_size=3)
        expected = float64_midpoint_bilinear_reference(
            lut, rows, cols, flux, shape=shape, pad=pad, samples=7,
            start=.2, end=1.7, velocity=(.4, -.7), rotation=.013, warp=warp, crop=crop)
        with torch.device('cuda:0'):
            image = transform_and_add_epsf(
                torch.zeros((shape[0] + 2 * pad, shape[1] + 2 * pad), dtype=dtype),
                rows, cols, flux, .2, 1.7, 7, .013, [.4, -.7], tensor(lut), osf,
                epsf_tiers=[dict(flux_max=100, kernel_size=3), dict(flux_max=float('inf'), kernel_size=5)],
                batch_size_cap=2, position_transform=quadratic_warp if warp else None,
                accumulator='torch')
        assert image.dtype == dtype and image.is_cuda
        actual = image.numpy(force=True)[pad:-pad, pad:-pad]
        if count:
            assert_equivalent(actual, expected, float(flux.sum()))
        else:
            np.testing.assert_array_equal(actual, expected)


@pytest.mark.skipif(not torch.cuda.device_count(), reason='GPU required')
@pytest.mark.parametrize('point_rendering', ['floor', 'bilinear', 'phase_nearest'])
@pytest.mark.parametrize('dtype', [torch.float32, torch.float64], ids=['float32', 'float64'])
@pytest.mark.parametrize('motion', ['rotation', 'nonlinear', 'static-callback', 'cpu-callback'])
@pytest.mark.parametrize('deterministic', [False, True], ids=['normal', 'deterministic'])
def test_gpu_deposition_batch_invariance(monkeypatch, point_rendering, dtype, motion, deterministic):
    """Changing batch sizes must preserve photometry."""
    rng = np.random.default_rng(650)
    phases = 6 if point_rendering == 'phase_nearest' else 3
    lut = rng.uniform(.01, 1, (phases, phases, 7, 7)).astype(torch.empty((), dtype=dtype).numpy(force=True).dtype)
    lut /= lut.sum(axis=(2, 3), keepdims=True)
    rows = [-4.25, -.001, .1, 2.9999, 15.125, 15.1251, 35.999, 38.25]
    cols = [9.25, 2.9999, .001, 33.1, 15.3, 15.299, 35.9, 9.7]
    flux = [.001, 10., 100., 1., 100000., .01, 500., 50.]
    def render(cap):
        callbacks = []

        def warp(rr, cc):
            callbacks.append((rr.numpy(force=True), cc.numpy(force=True)))
            if motion == 'cpu-callback':
                with torch.device('cpu'):
                    return quadratic_warp(rr, cc)
            return quadratic_warp(rr, cc)

        with torch.device('cuda:0'):
            image = transform_and_add_epsf(
                torch.ones((12, 12), dtype=dtype), rows, cols, flux, .2, 1.7, 7,
                .03 if motion == 'rotation' else 0.,
                [0., 0.] if motion == 'static-callback' else [.4, -.7], tensor(lut), 3,
                epsf_tiers=[dict(flux_max=100, kernel_size=3), dict(flux_max=float('inf'), kernel_size=7)],
                batch_size_cap=cap, position_transform=warp if motion != 'rotation' else None,
                point_rendering=point_rendering, accumulator='torch')
        assert image.is_cuda and image.dtype == dtype
        return image.numpy(force=True), callbacks

    def check():
        actual, actual_calls = render(2)
        expected, expected_calls = render(8)
        if actual_calls:
            assert sum(len(r) for r, _ in actual_calls) == sum(len(r) for r, _ in expected_calls)
        assert_equivalent(actual, expected.astype(np.float64), sum(flux))
        if deterministic:
            repeated, _ = render(2)
            np.testing.assert_array_equal(actual, repeated)

    if deterministic:
        with deterministic_ops():
            check()
    else:
        check()


def test_gpu_deposition_respects_each_explicit_gpu_scope():
    if torch.cuda.device_count() < 2:
        pytest.skip('Two visible GPUs required')
    lut = np.ones((3, 3, 5, 5), np.float32) / 25
    rows, cols, flux = [12.2, 24.7], [15.3, 27.8], [100., 200.]
    expected = float64_midpoint_bilinear_reference(
        lut, rows, cols, flux, shape=(12, 15), pad=0, samples=7,
        start=.2, end=1.7, velocity=(.4, -.7), rotation=.03)
    for device in ['cuda:0', 'cuda:1', 'cuda:0']:
        with torch.device(device):
            image = transform_and_add_epsf(
                torch.zeros((12, 15)), rows, cols, flux, .2, 1.7, 7, .03, [.4, -.7],
                tensor(lut), 3, accumulator='torch')
        assert torch.device(device) == image.device
        assert_equivalent(image.numpy(force=True), expected, sum(flux))
