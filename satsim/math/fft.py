"""2-D FFT convolutions with SatSim's original PSF registration."""
from functools import lru_cache
import torch
from torch.nn.functional import pad as pad_image
from satsim.util.system import tensor


def fftshift(x, dims=2):
    if dims not in (1, 2):
        raise ValueError("1 or 2 dimensional tensors supported.")
    return torch.fft.fftshift(tensor(x), dim=tuple(range(dims)))


def fftconv2(x, y, dtype=torch.complex64):
    """Linear convolution cropped to the input shape."""
    x = tensor(x, dtype)
    y = tensor(y, dtype, device=x.device)
    h, w = x.shape
    size = (2*h - 1, 2*w - 1)
    result = torch.fft.ifft2(torch.fft.fft2(x, size) * torch.fft.fft2(y, size)).real
    i, j = (h - 1) // 2, (w - 1) // 2
    return result[i:i+h, j:j+w]


def _spectrum(x, pad, dtype, device):
    x = pad_image(tensor(x, dtype, device=device), (pad,) * 4)
    return torch.fft.fft2(x) if dtype.is_complex else torch.fft.rfft2(x)


@lru_cache(maxsize=1)
def _cached_fftp(kernel, version, pad, dtype, device):
    # Include the mutation counter so in-place edits invalidate the spectrum.
    return _spectrum(kernel, pad, dtype, device)


def fftconv2p(x, y, pad=32, dtype=torch.float32, cache_last_y=True):
    """Padded FFT convolution. Retain odd widths when inverting real spectra."""
    x = tensor(x, dtype)
    h, w = x.shape
    spectrum = _spectrum(x, pad, dtype, x.device)
    if cache_last_y and torch.is_tensor(y) and not y.requires_grad and not y.is_inference():
        kernel = _cached_fftp(y, y._version, pad, dtype, x.device)
    else:
        kernel = _spectrum(y, pad, dtype, x.device)
    product = spectrum * kernel
    if dtype.is_complex:
        full = torch.fft.ifft2(product).real
    else:
        full = torch.fft.irfft2(product, s=(h + 2*pad, w + 2*pad))
    start = pad - 1
    return fftshift(full)[start:start+h, start:start+w]
