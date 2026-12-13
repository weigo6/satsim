"""Batched inverse projective image sampling in pixel coordinates."""
import torch
from satsim.util.system import tensor
from .utils import to_4D_image, from_4D_image, wrap, unwrap


def transform(images, transforms, interpolation="nearest", fill_mode="constant",
              output_shape=None, name=None, fill_value=0.0):
    images = tensor(images)
    data = to_4D_image(images)
    n, h, w, _ = data.shape
    oh, ow = (h, w) if output_shape is None else output_shape
    device = data.device
    coeff = tensor(transforms, torch.float32, device=device).reshape(-1, 8, 1, 1)
    a, b, c, d, e, f, g, j = coeff.unbind(1)
    rows = torch.arange(oh, device=device)[:, None]
    cols = torch.arange(ow, device=device)[None, :]
    denominator = g * cols + j * rows + 1
    x = (a * cols + b * rows + c) / denominator
    y = (d * cols + e * rows + f) / denominator
    batch = torch.arange(n, device=device)[:, None, None]
    fill_mode = fill_mode.lower()
    fill = tensor(fill_value, data.dtype, device=device)

    def bound(coord, length):
        if fill_mode == 'wrap':
            return coord % length
        if fill_mode == 'reflect':
            folded = coord % (2 * length)
            return torch.minimum(folded, 2 * length - 1 - folded)
        if fill_mode in ('constant', 'nearest'):
            return coord.clamp(0, length - 1)
        raise ValueError(f'Unknown fill mode {fill_mode}')

    def sample(r, s):
        valid = denominator != 0
        if fill_mode == 'constant':
            valid = valid & (r >= 0) & (r < h) & (s >= 0) & (s < w)
        values = data[batch, bound(r, h), bound(s, w)]
        return torch.where(valid[..., None], values, fill)

    if interpolation.lower() == 'nearest':
        # Resolve exact half-pixel ties away from zero.
        def nearest(v):
            return (v.sign() * (v.abs() + .5).floor()).long()
        out = sample(nearest(y), nearest(x))
    elif interpolation.lower() == 'bilinear':
        r, s = y.floor().long(), x.floor().long()
        dy, dx = (y-r).nan_to_num()[..., None], (x-s).nan_to_num()[..., None]
        top = (1-dx)*sample(r, s) + dx*sample(r, s+1)
        bottom = (1-dx)*sample(r+1, s) + dx*sample(r+1, s+1)
        out = ((1-dy)*top + dy*bottom).to(images.dtype)
    else:
        raise ValueError(f'Unknown interpolation {interpolation}')
    return from_4D_image(out, images.ndim)


def flat_transforms_to_matrices(transforms, name=None):
    values = tensor(transforms, torch.float32).reshape(-1, 8)
    return torch.cat((values, torch.ones_like(values[:, :1])), 1).reshape(-1, 3, 3)


def matrices_to_flat_transforms(transform_matrices, name=None):
    values = tensor(transform_matrices, torch.float32).reshape(-1, 9)
    return values[:, :8] / values[:, 8:]


def compose_transforms(transforms, name=None):
    matrix = flat_transforms_to_matrices(transforms[0])
    for op in transforms[1:]:
        matrix = matrix @ flat_transforms_to_matrices(op)
    return matrices_to_flat_transforms(matrix)


def angles_to_projective_transforms(angles, image_height, image_width, name=None):
    angle = tensor(angles, torch.float32).flatten()
    c, s = angle.cos(), angle.sin()
    h, w = image_height - 1, image_width - 1
    z = torch.zeros_like(angle)
    return torch.stack((c, -s, (w - c*w + s*h)/2, s, c, (h - s*w - c*h)/2, z, z), 1)


def rotate(images, angles, interpolation="nearest", fill_mode="constant", name=None, fill_value=0.):
    h, w = to_4D_image(images).shape[1:3]
    matrix = angles_to_projective_transforms(angles, h, w)
    return transform(images, matrix, interpolation, fill_mode, fill_value=fill_value)


def shear_x(image, level, replace):
    return unwrap(transform(wrap(image), [1., level, 0., 0., 1., 0., 0., 0.]), replace)


def shear_y(image, level, replace):
    return unwrap(transform(wrap(image), [1., 0., 0., level, 1., 0., 0., 0.]), replace)
