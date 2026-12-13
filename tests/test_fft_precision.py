"""FFT accuracy, ADC background stability and cache isolation across runtimes."""
import numpy as np
import pytest
from scipy import signal
import torch
from satsim.util.system import tensor

from satsim.math.fft import fftconv2, fftconv2p
from satsim.util import get_semantic_version


@pytest.fixture(params=['CPU:0', 'GPU:0'], ids=['cpu', 'gpu'])
def device(request):
    if request.param.startswith('GPU') and not torch.cuda.device_count():
        pytest.skip('GPU required')
    return 'cuda:0' if request.param.startswith('GPU') else 'cpu'


def _scene(shape):
    image = np.zeros(shape, np.float32)
    image[shape[0] // 2, shape[1] // 2] = 1000
    yy, xx = np.indices(shape, dtype=np.float64)
    psf = np.exp(-((yy - (shape[0] - 1) / 2)**2 + (xx - (shape[1] - 1) / 2)**2) / (2 * 4.5**2))
    return image, (psf / psf.sum()).astype(np.float32)


@pytest.mark.parametrize('shape', [(191, 192), (192, 192), (520, 520)])
@pytest.mark.parametrize('dtype', [torch.float32, torch.complex64, torch.float64, torch.complex128])
@pytest.mark.parametrize('cached', [False, True], ids=['uncached', 'cached'])
def test_non_power_of_two_fft_preserves_photometry(device, shape, dtype, cached):
    image, psf = _scene(shape)
    with torch.device(device):
        kernel = tensor(psf)
        if cached:
            fftconv2p(tensor(image), kernel, pad=1, dtype=dtype)
        actual = fftconv2p(tensor(image), kernel, pad=1, dtype=dtype, cache_last_y=cached)
    expected = signal.fftconvolve(image.astype(np.float64), psf.astype(np.float64), mode='same')
    assert actual.dtype == torch.empty((), dtype=dtype).real.dtype
    assert torch.device(device) == actual.device
    np.testing.assert_allclose(actual.numpy(force=True), expected, rtol=1e-5, atol=2e-5)
    np.testing.assert_allclose(actual.numpy(force=True).sum(dtype=np.float64), expected.sum(), rtol=1e-6)


@pytest.mark.parametrize('dtype', [torch.complex64, torch.complex128])
def test_linear_fft_preserves_photometry(device, dtype):
    image, psf = _scene((192, 192))
    with torch.device(device):
        actual = fftconv2(tensor(image), tensor(psf), dtype=dtype)
    expected = signal.fftconvolve(image.astype(np.float64), psf.astype(np.float64), mode='same')
    assert actual.dtype == torch.empty((), dtype=dtype).real.dtype
    np.testing.assert_allclose(actual.numpy(force=True), expected, rtol=1e-5, atol=2e-5)
    # Match the renderer's 1e-5 flux contract. Native GPU complex64 FFTs at
    # prime transform lengths can exceed a 1e-6 relative bound.
    np.testing.assert_allclose(actual.numpy(force=True).sum(dtype=np.float64), expected.sum(), rtol=1e-5)


def test_fft_preserves_legitimate_negative_values(device):
    image, psf = _scene((192, 192))
    image[96, 96] = -1000
    with torch.device(device):
        actual = fftconv2p(tensor(image), tensor(psf), pad=1)
    expected = signal.fftconvolve(image.astype(np.float64), psf.astype(np.float64), mode='same')
    assert float(torch.min(actual)) < -1
    np.testing.assert_allclose(actual.numpy(force=True), expected, rtol=1e-5, atol=2e-5)


def test_fft_cached_kernel_keeps_requested_input_precision(device):
    image, psf = _scene((57, 58))
    rng = np.random.default_rng(73)
    psf = psf.astype(np.float64) + rng.normal(0, 1e-10, psf.shape)
    with torch.device(device):
        kernel = tensor(psf)
        for dtype in [torch.float64, torch.float32, torch.float64, torch.complex64]:
            actual = fftconv2p(tensor(image), kernel, pad=4, dtype=dtype, cache_last_y=True)
            expected = fftconv2p(tensor(image), kernel, pad=4, dtype=dtype, cache_last_y=False)
            np.testing.assert_array_equal(actual.numpy(force=True), expected.numpy(force=True))


def test_fft_cached_eager_kernel_can_be_captured_by_distinct_functions(device):
    image, psf = _scene((57, 58))
    with torch.device(device):
        kernel = tensor(psf)

    def build():
        def convolve(values):
            with torch.device(device):
                return fftconv2p(values, kernel, pad=4)
        return convolve

    first, second = build(), build()
    expected = signal.fftconvolve(image.astype(np.float64), psf.astype(np.float64), mode='same')
    for function in [first, second, first]:
        actual = function(tensor(image))
        np.testing.assert_allclose(actual.numpy(force=True), expected, rtol=1e-5, atol=2e-5)


def test_fft_cache_does_not_mix_cpu_gpu_spectra():
    if not torch.cuda.device_count():
        pytest.skip('GPU required')
    image, psf = _scene((192, 192))
    with torch.device('cpu'):
        kernel = tensor(psf)
    for device in ['cpu', 'cuda:0', 'cpu']:
        with torch.device(device):
            actual = fftconv2p(tensor(image), kernel, pad=1)
            expected = fftconv2p(tensor(image), kernel, pad=1, cache_last_y=False)
        assert torch.device(device) == actual.device
        np.testing.assert_array_equal(actual.numpy(force=True), expected.numpy(force=True))


def test_unaffected_fft_keeps_native_single_precision_result(device):
    image, psf = _scene((192, 192))
    with torch.device(device):
        values, kernel = tensor(image), tensor(psf)
        padded = torch.nn.functional.pad(values, (1, 1, 1, 1))
        spectrum = torch.fft.rfft2(padded) * torch.fft.rfft2(torch.nn.functional.pad(kernel, (1, 1, 1, 1)))
        expected = torch.fft.irfft2(spectrum, s=[194, 194])
        expected = torch.roll(expected, [97, 97], [0, 1])[:192, :192]
        actual = fftconv2p(values, kernel, pad=1)
    assert actual.dtype == torch.float32
    np.testing.assert_array_equal(actual.numpy(force=True), expected.numpy(force=True))


def test_fft_gradient_remains_accurate(device):
    rng = np.random.default_rng(73)
    image = rng.uniform(.1, 1, (31, 31)).astype(np.float32)
    psf = np.zeros_like(image)
    psf[15, 15] = 1

    def differentiate(values):
        values.requires_grad_(True)
        actual = fftconv2p(values, tensor(psf), pad=4, cache_last_y=False)
        return torch.autograd.grad(actual.square().sum(), values)[0]

    with torch.device(device):
        gradient = differentiate(tensor(image))
    assert gradient is not None and gradient.dtype == torch.float32
    np.testing.assert_allclose(gradient.numpy(force=True), 2 * image, rtol=1e-5, atol=1e-5)


def test_fft_cache_invalidates_in_place_edits(device):
    with torch.device(device):
        image, psf = [torch.as_tensor(v) for v in _scene((57, 58))]
        before = fftconv2p(image, psf, pad=4)
        psf.mul_(2)
        torch.testing.assert_close(fftconv2p(image, psf, pad=4), before * 2)
