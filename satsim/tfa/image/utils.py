"""Conversions for SatSim's HW, HWC and NHWC image interfaces."""
import torch
from satsim.util.system import tensor


def get_ndims(image):
    return image.ndim


def to_4D_image(image):
    image = tensor(image)
    if image.ndim == 2:
        return image[None, :, :, None]
    if image.ndim == 3:
        return image[None]
    if image.ndim != 4:
        raise ValueError("`image` must be 2/3/4D tensor")
    return image


def from_4D_image(image, ndims):
    if image.ndim != 4:
        raise ValueError("`image` must be 4D tensor")
    if ndims == 4:
        return image
    if image.shape[0] == 1:
        if ndims == 3:
            return image[0]
        if ndims == 2 and image.shape[-1] == 1:
            return image[0, :, :, 0]
    raise ValueError("Removing a non-singleton image dimension")


def wrap(image):
    image = tensor(image)
    return torch.cat((image, torch.ones_like(image[..., :1])), -1)


def unwrap(image, replace):
    return torch.where(image[..., -1:] != 0, image[..., :-1], tensor(replace, image.dtype, device=image.device))
