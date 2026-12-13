from __future__ import division, print_function, absolute_import

import torch
from satsim.util.system import tensor


def rotate_and_translate(h_m1, w_m1, r, c, t, rotation, translation):
    """Rotate and translate a list of input pixels locations. Typically used to
    transform stars to simulate image drift and rotation during sidereal and
    rate track.

    Examples::

        (yy, xx) = rotate_and_translate(5120, 5120, r, c, 5.0, 0.01, [10,5])

    Args:
        h_m1: `int`, image height in number of pixels minus 1.
        w_m1: `int`, image width in number of pixels minus 1.
        r: `list`, list of row pixel coordinates
        c: `list`, list of col pixel coordinates
        t: `float`, time elapsed from epoch
        rotation: `float`, rotation rate in radians/sec clockwise
        translation: `[float,float]`, translation rate in pixel/sec in
            `[row,col]` order

    Returns:
        A `tuple`, containing:
            rr: `list`, list of transformed row pixel locations
            cc: `list`, list of transformed col pixel locations
    """
    r, c, t, rotation = [tensor(x, torch.float32) for x in (r, c, t, rotation)]
    angles = rotation * t
    sina = torch.sin(angles)
    cosa = torch.cos(angles)
    rr = sina * c + cosa * r + (h_m1 - (sina * w_m1 + cosa * h_m1)) * 0.5 + translation[0] * t
    cc = cosa * c - sina * r + (w_m1 - (cosa * w_m1 - sina * h_m1)) * 0.5 + translation[1] * t

    return [rr, cc]


def apply_wrap_around(height, width, r, c, t_start, t_end, rotation, translation, wrap_around):
    """Applies discrete rotation and translation transformations to a set of
    input points. This has the effect of "smearing" or "streaking" the point
    between times `t_start` and `t_end`. The number of transforms calculated is
    specified by the temporal oversample factor, `t_osf`. The total energy is
    conserved.

    Args:
        height: `int`, height of array
        width: `int`, width of width
        r: `list`, list of row pixel coordinates.
        c: `list`, list of column pixel coordinates.
        t_start: `float`, start time in seconds from t_epoch where t_epoch=0
        t_end: `float`, end time in seconds from t_epoch where t_epoch=0
        rotation: `float`, clockwise rotation rate in radians/sec
        translation: '[float, float]', translation rate in pixels/sec in
            `[row,col]` order
        wrap_around: `[[float,float],[float,float],[float,float]]`, if not
            None, wrap out of bounds coordinates to other side of the fpa.
            The boundaries are specified as 3 lists: upper and lower row
            bounds, left and right column bounds, and center coordinate.
            Useful to wrap stars.

    Returns:
        A `tuple`:
            r: `Tensor`, new row positions with wrap around applied
            c: `Tensor`, new column positions with wrap around applied
            wrap_around: `Tensor`, new wrap around bounds
    """
    h = tensor(height - 1, dtype=torch.float32)
    w = tensor(width - 1, dtype=torch.float32)
    r = tensor(r, dtype=torch.float32)
    c = tensor(c, dtype=torch.float32)

    if wrap_around is not None:
        wrap_around = tensor(wrap_around, dtype=torch.float32)
        (r1, c1) = rotate_and_translate(h, w, 0, 0, t_start, rotation, translation)

        r2 = r1 - wrap_around[2][0]
        c2 = c1 - wrap_around[2][1]
        rwrap = wrap_around[0] - r2
        cwrap = wrap_around[1] - c2

        def wrap(x, bounds, shifted):
            delta = shifted[1] - shifted[0]
            return torch.where(x < bounds[0], x + delta, torch.where(x > bounds[1], x - delta, x))
        r = wrap(r, wrap_around[0], rwrap)
        c = wrap(c, wrap_around[1], cwrap)

        wrap_around = [rwrap, cwrap, [torch.squeeze(r1), torch.squeeze(c1)]]

    return r, c, wrap_around
