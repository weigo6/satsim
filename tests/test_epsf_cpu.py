"""Tests for the compiled CPU ePSF star accumulator and its routing."""

import numpy as np
import pytest
import torch
from satsim.util.system import tensor

import satsim.image.epsf as epsf
from satsim.image.epsf import _choose_star_accumulator, build_epsf_lut, transform_and_add_epsf
from satsim.image.render import render_epsf
from tests.epsf_helpers import assert_equivalent, routed



CPU = 'cpu'
GPU = 'cuda:0'
requires_gpu = pytest.mark.skipif(not torch.cuda.device_count(), reason='GPU required')

ROWS = [-4.25, -0.001, 0.1, 2.9999, 15.125, 15.1251, 35.999, 38.25]
COLS = [9.25, 2.9999, 0.001, 33.1, 15.3, 15.299, 35.9, 9.7]
COUNTS = [0.001, 10., 100., 1., 100000., 0.01, 500., 50.]


def _lut(asymmetric, phases=3):
    y, x = np.indices((7, 7))
    stamps = np.empty((phases, phases, 7, 7), np.float32)
    for r in range(phases):
        for c in range(phases):
            stamp = np.exp(-((y - 3 - r / phases) ** 2 + (x - 3 - c / phases) ** 2) / 2)
            if asymmetric:
                stamp += 0.2 * np.exp(-((y - 1) ** 2 + (x - 4) ** 2) / 3)
            stamps[r, c] = stamp / stamp.sum()
    return tensor(stamps)


def _warp(rows, cols):
    return rows + 0.003 * cols * cols, cols - 0.01 * rows


@pytest.mark.parametrize('point_rendering', ['floor', 'bilinear', 'phase_nearest'], ids=['floor', 'bilinear', 'phase'])
@pytest.mark.parametrize('motion', ['static', 'translation', 'rotation', 'callback', 'static-callback'])
@pytest.mark.parametrize('asymmetric', [False, True], ids=['gaussian', 'asymmetric'])
def test_cpu_accumulator_matches_torch(point_rendering, motion, asymmetric):
    with torch.device('cpu'):
        start = torch.ones([12, 12], dtype=torch.float32)
        kwargs = dict(
            t_start=0.2, t_end=1.7, t_osf=7,
            rotation=0.03 if motion == 'rotation' else 0.,
            translation=[0., 0.] if motion in ('static', 'static-callback') else [1.3, -0.7],
            epsf_lut=_lut(asymmetric, 6 if point_rendering == 'phase_nearest' else 3), s_osf=3,
            point_rendering=point_rendering, position_offset_os=(-0.5, 0.25), batch_size_cap=2,
            epsf_tiers=[{'flux_max': 10., 'kernel_size': 3}, {'flux_max': float('inf'), 'kernel_size': 7}],
            position_transform=_warp if 'callback' in motion else None)

    with routed('torch'):
        expected = transform_and_add_epsf(start, ROWS, COLS, COUNTS, accumulator='torch', **kwargs)
    with routed('cpu'):
        actual = transform_and_add_epsf(start, ROWS, COLS, COUNTS, accumulator='cpu', **kwargs)

    assert actual.dtype == torch.float32
    np.testing.assert_allclose(actual.numpy(force=True), expected.numpy(force=True), rtol=1e-6, atol=1e-6)
    assert_equivalent((actual - start).numpy(force=True), (expected - start).numpy(force=True).astype(np.float64), sum(COUNTS))


@pytest.mark.parametrize('dtype', [torch.float32, torch.float64], ids=['float32', 'float64'])
def test_cpu_accumulator_keeps_image_dtype_and_static_flux(dtype):
    with torch.device('cpu'):
        kwargs = dict(t_start=10., t_end=13., t_osf=37, rotation=0., translation=[-0., -0.],
                      epsf_lut=_lut(True), s_osf=3)
        fpa = torch.zeros((12, 12), dtype=dtype)
        expected = transform_and_add_epsf(fpa, [15.2], [15.7], [12345.], accumulator='torch', **kwargs)
    with routed('cpu'):
        actual = transform_and_add_epsf(fpa, [15.2], [15.7], [12345.], accumulator='cpu', **kwargs)

    assert actual.dtype == dtype
    assert_equivalent(actual.numpy(force=True), expected.numpy(force=True).astype(np.float64), 12345.)
    assert float(torch.sum(tensor(actual, torch.float64))) == pytest.approx(12345., rel=1e-6)


def test_cpu_accumulator_returns_input_image_for_empty_stars():
    with routed('cpu'):
        start = torch.reshape(torch.arange(144, dtype=torch.float32), [12, 12])
        actual = transform_and_add_epsf(
            start, [], [], [], 0., 1., 5, 0., [1., 0.], _lut(False), 3,
            epsf_tiers=[{'flux_max': 10., 'kernel_size': 3}, {'flux_max': float('inf'), 'kernel_size': 7}],
            accumulator='cpu')

    np.testing.assert_array_equal(actual.numpy(force=True), start.numpy(force=True))


@pytest.mark.parametrize('dtype', [np.float32, np.float64], ids=['float32', 'float64'])
def test_numpy_image_renders_like_tensor_image(dtype):
    with routed('cpu'):
        args = ([15.2, 4.1], [15.7, 30.3], [100., 7.], 0., 1., 4, 0., [1., -0.5], _lut(True), 3)
        expected = transform_and_add_epsf(torch.from_numpy(np.zeros((12, 12), dtype=dtype)), *args)
        actual = transform_and_add_epsf(np.zeros([12, 12], dtype), *args)

    assert actual.dtype == expected.dtype
    np.testing.assert_array_equal(actual.numpy(force=True), expected.numpy(force=True))


@pytest.mark.parametrize(
    'requested, eager, devices, dtype, expected',
    [
        ('auto', True, (CPU, CPU), torch.float32, 'cpu'),
        ('auto', True, (CPU,), torch.float64, 'cpu'),
        ('cpu', True, (CPU, CPU), torch.float32, 'cpu'),
        ('auto', False, ('', ''), torch.float32, 'torch'),
        ('auto', True, (GPU, GPU), torch.float32, 'torch'),
        ('auto', True, (CPU, GPU), torch.float32, 'torch'),
        ('auto', True, (CPU, ''), torch.float32, 'torch'),
        ('auto', True, (CPU,), torch.float16, 'torch'),
        ('torch', True, (CPU,), torch.float32, 'torch'),
    ],
    ids=['eager-cpu', 'eager-cpu-float64', 'forced-cpu', 'graph', 'gpu', 'mixed', 'unknown-input', 'float16',
         'forced-torch'],
)
def test_choose_star_accumulator_routes_by_placement(requested, eager, devices, dtype, expected):
    assert _choose_star_accumulator(requested, eager, devices, dtype) == expected


@pytest.mark.parametrize(
    'requested, eager, devices, dtype',
    [
        ('cpu', False, ('',), torch.float32),
        ('cpu', True, (GPU,), torch.float32),
        ('cpu', True, (CPU, GPU), torch.float32),
        ('cpu', True, (CPU,), torch.float16),
        ('numba', True, (CPU,), torch.float32),
    ],
    ids=['graph', 'gpu', 'mixed', 'float16', 'unknown-request'],
)
def test_choose_star_accumulator_rejects_ineligible_cpu_request(requested, eager, devices, dtype):
    with pytest.raises(ValueError):
        _choose_star_accumulator(requested, eager, devices, dtype)


def _render_stars(lut, translation, star_accumulator, rows=(30.2, 61.7), cols=(38.9, 70.25)):
    return render_epsf(
        72, 96, 96, 120, 12, 12, 3, lut, [], [], [],
        tensor(rows), tensor(cols), tensor([400., 9000.]),
        0., 3., 9, 0.004, translation, star_accumulator=star_accumulator)[0]


@requires_gpu
def test_gpu_render_never_enters_cpu_accumulator():
    with torch.device('cuda:0'), routed('torch'):
        image = _render_stars(build_epsf_lut(None, 3, 7), [0.4, -0.7], 'auto')

    assert image.is_cuda


@requires_gpu
def test_mixed_device_inputs_keep_torch():
    with torch.device('cuda:0'):
        translation = [tensor(0.4), tensor(-0.7)]
    with torch.device('cpu'), routed('torch'):
        lut = build_epsf_lut(None, 3, 7)
        _render_stars(lut, translation, 'auto')
        with pytest.raises(ValueError, match='every render tensor on the CPU'):
            _render_stars(lut, translation, 'cpu')


@requires_gpu
def test_cpu_scope_on_gpu_host_matches_gpu_render():
    with torch.device('cuda:0'):
        expected = _render_stars(build_epsf_lut(None, 3, 7), [0.4, -0.7], 'torch')
    with routed('cpu'):
        actual = _render_stars(build_epsf_lut(None, 3, 7), [0.4, -0.7], 'cpu')

    assert expected.is_cuda
    assert_equivalent(actual.numpy(force=True), expected.numpy(force=True).astype(np.float64), 9400.)


@requires_gpu
@pytest.mark.parametrize('cpu_batches', [0, 1, 3], ids=['first-batch', 'later-batch', 'last-batch'])
@pytest.mark.parametrize('tiered', [False, True], ids=['full-lut', 'flux-tiers'])
@pytest.mark.parametrize('gpu_columns', [False, True], ids=['mixed-output', 'gpu-output'])
def test_gpu_position_transform_outputs_never_reach_cpu_kernel(monkeypatch, cpu_batches, tiered, gpu_columns):
    kernel_batches = []
    add_stamps = epsf.add_epsf_stamps

    def counted_add_stamps(*args):
        kernel_batches.append(len(args[1]))
        add_stamps(*args)

    monkeypatch.setattr(epsf, 'add_epsf_stamps', counted_add_stamps)

    def render(accumulator):
        calls = []

        def position_transform(rows, cols):
            calls.append(int(rows.numel()))
            rows, cols = _warp(rows, cols)
            if len(calls) <= cpu_batches:
                return rows, cols
            with torch.device('cuda:0'):
                return rows.cuda(), cols.cuda() if gpu_columns else cols

        with torch.device('cpu'):
            image = transform_and_add_epsf(
                torch.zeros([12, 12]), ROWS, COLS, COUNTS, 0., 1., 4, 0.002, [0.3, -0.2], _lut(True), 3,
                batch_size_cap=2, position_transform=position_transform, accumulator=accumulator,
                epsf_tiers=[{'flux_max': 10., 'kernel_size': 3}, {'flux_max': float('inf'), 'kernel_size': 7}]
                if tiered else None)
        return image, calls

    expected, expected_calls = render('torch')
    actual, auto_calls = render('auto')

    assert len(kernel_batches) == cpu_batches
    assert auto_calls == expected_calls
    assert_equivalent(actual.numpy(force=True), expected.numpy(force=True).astype(np.float64), sum(COUNTS))
    with pytest.raises(ValueError, match='position_transform outputs on the CPU'):
        render('cpu')
    assert len(kernel_batches) == 2 * cpu_batches
