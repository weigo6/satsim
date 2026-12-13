from __future__ import division, print_function, absolute_import

import math

import numpy as np
import torch
from satsim.util.system import tensor

from satsim.geometry.sprite import load_sprite_from_file
from satsim.math import fftconv2p
from satsim.image.fpa import add_counts
import satsim.tfa as tfa


def scatter_shift_random(image, t, loc, scale, length, spacial_osf=1, normalize=True, mode='fft', interpolation='nearest', dtype=torch.float32):
    """ Shifts the images specified in random directions. If length is
    greater than 1, each shift is combined into a single image by summing.

    Args:
        image: `array`, image to shift.
        t: `time`, simulation time. unused but required by interface.
        loc: `float`, mean of the normal distribution.
        scale: `float`, standard deviation of the normal distribution.
        spacial_osf: `int`, oversample factor of input array. x and y are multiplied by it
        normalize: `boolean`, normalize the output image so its sum is equal to
            the original input image.
        mode: `string`, specify algorithm: fft, roll, shift. default: fft
        interpolation: `string`, specify shift interpolation mode: bilinear, nearest. default: nearest

    Returns:
        An `array`, a two dimensional image.
    """
    if length <= 0:
        return tensor(image, dtype=dtype)

    mag = np.random.normal(loc, scale, size=length)
    angle = np.random.uniform(0, 360, size=length)

    return scatter_shift_polar(image, t, mag, angle, 1.0, spacial_osf=spacial_osf, normalize=normalize, mode=mode, interpolation=interpolation, dtype=dtype)


def scatter_shift_polar(image, t, mag, angle, weights, spacial_osf=1, normalize=True, mode='fft', interpolation='nearest', dtype=torch.float32):
    """ Shifts the images specified by polar coordinates. If multiple shifts are
    specified, each shift is combined into a single image by summing.

    Args:
        image: `array`, image to shift.
        t: `time`, simulation time. unused but required by interface.
        mag: `float`, the amount to shift the image in pixels.
        angle: `float`, the direction to shift the image in degrees.
        weights: `float`, a scale to apply each shift by.
        spacial_osf: `int`, oversample factor of input array. x and y are multiplied by it
        normalize: `boolean`, normalize the output image so its sum is equal to
            the original input image.
        mode: `string`, specify algorithm: fft, roll, shift. default: fft
        interpolation: `string`, specify shift interpolation mode: bilinear, nearest. default: nearest

    Returns:
        An `array`, a two dimensional image.
    """
    image = tensor(image, dtype=dtype)
    mag = tensor(mag, dtype=dtype)
    angle = tensor(angle, dtype=dtype)

    angle = angle * math.pi / 180.0
    x = mag * torch.sin(angle)
    y = mag * torch.cos(angle)

    return scatter_shift(image, t, y, x, weights, spacial_osf, normalize, mode=mode, interpolation=interpolation, dtype=dtype)


def scatter_shift(image, t, y, x, weights, spacial_osf=1, normalize=True, mode='fft', interpolation='nearest', dtype=torch.float32):
    """ Shifts the images specified by cartesian coordinates. If multiple shifts
    are specified, each shift is combined into a single image by summing

    Args:
        image: `array`, image to shift.
        t: `time`, simulation time. unused but required by interface.
        y: `float`, the amount to shift the image up/down in pixels.
        x: `float`, the amount to shift the image left/right in pixels.
        weights: `float`, a scale to apply each shift by.
        spacial_osf: `int`, oversample factor of input array. x and y are multiplied by it
        normalize: `boolean`, normalize the output image so its sum is equal to
            the original input image.
        mode: `string`, specify algorithm: fft, roll, shift. default: fft
        interpolation: `string`, specify shift interpolation mode: bilinear, nearest. default: nearest

    Returns:
        An `array`, a two dimensional image.
    """
    orig_image = tensor(image, dtype=dtype)
    image = torch.zeros_like(orig_image)
    y = tensor(y, dtype=dtype) * spacial_osf
    x = tensor(x, dtype=dtype) * spacial_osf
    weights = torch.broadcast_to(tensor(weights, dtype=dtype), y.shape)

    if mode == 'fft':
        rr = tensor(y + image.shape[0] / 2, torch.int32)
        cc = tensor(x + image.shape[1] / 2, torch.int32)
        delta = add_counts(torch.zeros_like(image, dtype=torch.float32), rr - 1, cc - 1, weights)
        image = fftconv2p(delta, orig_image, pad=1)
    else:
        for dx, dy, weight in zip(x, y, weights):
            if mode == 'roll':
                shifted = torch.roll(orig_image, (int(dy), int(dx)), (0, 1))
            else:
                shifted = tfa.image.translate(orig_image, [dx, dy], interpolation)
            image = image + shifted * weight

    if normalize:
        image = image * torch.sum(orig_image) / torch.sum(image)

    return image


def crop_and_resize(image, t, y_start, x_start, y_box_size, x_box_size):
    """ Crops an image and resizes it to the original image size.

    Args:
        image: `array`, image to shift.
        t: `time`, simulation time. unused but required by interface.
        y_start: `float`, starting y box location in normalized coordinates.
        x_start: `float`, starting x box location in normalized coordinates.
        y_box_size: `float`, y box size in normalized coordinates.
        x_box_size: `float`, x box size in normalized coordinates.

    Returns:
        An `array`, a two dimensional image.
    """
    image = tensor(image, torch.float32)
    if y_start == x_start == 0 and y_box_size >= 1 and x_box_size >= 1:
        return image
    h, w = image.shape
    rows = torch.linspace(y_start, min(1., y_start+y_box_size), h, device=image.device)
    cols = torch.linspace(x_start, min(1., x_start+x_box_size), w, device=image.device)
    y, x = torch.meshgrid(rows, cols, indexing='ij')
    grid = torch.stack((x, y), -1) * 2 - 1
    return torch.nn.functional.grid_sample(image[None, None], grid[None], align_corners=True)[0, 0]


def flip(image, t, up_down=False, left_right=False):
    """ Flips an image about the y and/or x axis.

    Args:
        image: `array`, image to shift.
        t: `time`, simulation time. unused but required by interface.
        up_down: `boolean`, flip image about the x axis.
        left_right: `boolean`, flip image about the y axis.

    Returns:
        An `array`, a two dimensional image.
    """
    dims = [d for d, flip in enumerate((up_down, left_right)) if flip]
    return tensor(image).flip(dims)


def null(image, t):
    """ Null function.

    Args:
        image: `array`, image.
        t: `time`, simulation time.

    Returns:
        An `array`, same as input `image`.
    """
    return image


def resize(image, t, height, width, spacial_osf=1, normalize=True, dtype=torch.float32):
    """ Resize the image.

    Args:
        image: `array`, image.
        t: `time`, simulation time in seconds from epoch.
        height: `int`, height of the new image
        width: `int`, width of the new image
        spacial_osf `int`, multiply height and width by this number

    Returns:
        An `array`, same as input `image`.
    """
    orig_image = tensor(image, dtype=dtype)
    image = torch.nn.functional.interpolate(
        orig_image[None, None], size=(height * spacial_osf, width * spacial_osf),
        mode='bilinear', align_corners=False)[0, 0]
    if normalize:
        image = image * torch.sum(orig_image) / torch.sum(image)

    return image


def rotate(image, t, angle=0, rate=0):
    """ Rotate the image.

    Args:
        image: `array`, image.
        t: `time`, simulation time in seconds from epoch.
        angle: `float`, angle to rotate image in degrees.
        rate: `float`, rate to rotate image in degrees per second.

    Returns:
        An `array`, same as input `image`.
    """
    image = image[None, ..., None]
    image = tfa.image.rotate(image, (angle + rate * t) * math.pi / 180.0)

    return torch.squeeze(image)


def load_from_file(image, t, filename, normalize=True, dtype=torch.float32):
    """ Load an image from file. Wraps `load_sprite_from_file` for
    the SatSim pipeline interface.

    Args:
        image: `array`, base image. (ignored)
        t: `time`, simulation time in seconds from epoch. (unused)
        filename: `float`, filename of file to load.
        normalize: `boolean`, normalize the output image so its sum is equal to 1.

    Returns:
        An `array`, an image.
    """
    return load_sprite_from_file(filename, normalize, dtype)


def pow(image, t, exponent=1, normalize=True, dtype=torch.float32):
    """ Returns the `image` raised to the power `exponent`.

    Args:
        image: `array`, base image.
        t: `time`, simulation time in seconds from epoch.
        exponent: `float`, exponent value.
        normalize: `boolean`, normalize output so sum is equal to input, `image`.

    Returns:
        An `array`, an image.
    """
    orig_image = tensor(image, dtype=dtype)
    image = orig_image ** exponent

    if normalize:
        image = image * torch.sum(orig_image) / torch.sum(image)

    return image

def adjust_brightness(image, delta):
    return tensor(image, torch.float32) + delta


def adjust_gamma(image, gamma=1., gain=1.):
    return gain * tensor(image, torch.float32).pow(gamma)
