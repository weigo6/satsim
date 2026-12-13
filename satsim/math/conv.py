from __future__ import division, print_function, absolute_import

import torch
from torch.nn import functional as F
from satsim.util.system import tensor

from satsim.image import crop


def conv2(x, y, pad=32, dtype=torch.float32):
    """Convolve two 2-dimensional arrays with traditional convolution.

    Args:
        x: `Tensor`, input image as a 2D tensor.
        y: `Tensor`, input kernel as a 2D tensor.
        dtype: `dtype`, `float32`, `complex64` or `complex128`
    Returns:
        A `Tensor`, The 2D tensor containing the approximate discrete linear
        convolution of x with y.
    """
    x = tensor(x, dtype)
    y = tensor(y, dtype, device=x.device)
    h, w = x.shape
    x = F.pad(x, (pad,) * 4)
    out = F.conv2d(x[None, None], y.flip((0, 1))[None, None], padding='same')
    return crop(out[0, 0], pad - 1, pad, h, w)
