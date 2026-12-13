from __future__ import division, print_function, absolute_import

import torch
from satsim.util.system import tensor
import numpy as np

from satsim.geometry.transform import rotate_and_translate
from torch.nn import functional as F
from satsim.math import fftconv2p


MAX_PIXEL_VALUE = {
    'int8': 127.0,
    'uint8': 255.0,
    'int16': 32767.0,
    'uint16': 65535.0,
    'int32': 2147483647.0,
    'uint32': 4294967295.0,
}


def _position_offsets(position_offset):
    if isinstance(position_offset, (tuple, list)):
        return position_offset[0], position_offset[1]
    return position_offset, position_offset


def downsample(fpa, osf, method='conv2d'):
    """Downsample a 2D image tensor. Typically used to calculate the real pixel
    values in an oversampled image.

    Args:
        fpa: `Tensor`, input image as a 2D tensor in oversampled pixel space.
        osf: `int`, oversample factor of the input image.
        method: `string`, conv2d, pool, or block_sum algorithm

    Returns:
        A `Tensor`, the downsampled 2D image tensor.
    """
    fpa = tensor(fpa)
    h, w = fpa.shape
    osf = int(osf)
    if method == 'block_sum' and (h % osf or w % osf):
        raise ValueError('downsample block_sum requires height and width to be divisible by osf')
    if method == 'pool' and (h % osf or w % osf):
        dh, dw = -h % osf, -w % osf
        padding = (dw // 2, dw - dw // 2, dh // 2, dh - dh // 2)
        def pool(x):
            return F.avg_pool2d(F.pad(x[None], padding), osf)[0]
        return osf**2 * pool(fpa) / pool(torch.ones_like(fpa))
    rows, cols = h // osf, w // osf
    return fpa[:rows*osf, :cols*osf].reshape(rows, osf, cols, osf).sum(dim=(1, 3))


def crop(fpa, y_pad, x_pad, y_size, x_size):
    """Crops a 2D image tensor. Typically used to remove pixel padding.

    Args:
        fpa: `Tensor`, input image as a 2D tensor in oversampled pixel space.
        y_pad: `int`, starting y pixel location (number of pad pixels at the top).
        x_pad: `int`, starting x pixel location (number of pad pixels on the left).
        y_size: `int`, total y pixels to crop.
        x_size: `int`, total x pixels to crop.

    Returns:
        A `Tensor`, the cropped 2D image tensor.
    """
    return fpa[y_pad:y_pad+y_size, x_pad:x_pad+x_size]


def analog_to_digital(fpa, gain, fwc, bias=0, dtype='uint16', saturated_pixel_model='max'):
    """Converts photoelectron counts to digital counts. The linear model
    `digital * gain = analog` is used to covert from analog to digital counts.
    Photoelectron counts for each pixel are bound between `0` and `fwc`.

    Args:
        fpa: `Tensor`, input image as a 2D tensor in real pixel space.
        gain: `float`, the digital to analog multiplier.
        fwc: `float`, the maximum value or full well capacity in photoelectrons.
        bias: `float`, bias to add in digital counts. (Default: 0)
        dtype: `string`, pixel data type
        saturated_pixel_model: `string`, `max` will set any value greater than the maximum value
            of the `dtype` to the maximum value, otherwise saturated pixels behavior is undefined

    Returns:
        A `Tensor`, the 2D image tensor as whole number digital counts.
    """
    fpa = tensor(fpa)
    gain, fwc, bias = [tensor(v, fpa.dtype, device=fpa.device) for v in (gain, fwc, bias)]
    signal = torch.minimum(fpa + bias * gain, fwc)
    digital = (signal / gain).floor().clamp_min(0)
    if saturated_pixel_model == 'max' and dtype in MAX_PIXEL_VALUE:
        digital = digital.clamp_max(MAX_PIXEL_VALUE[dtype])
    return digital


def mv_to_pe(zeropoint, mv):
    """Converts visual magnitude to photoelectrons per second. The zeropoint of
    an instrument, by definition, is the magnitude of an object that produces
    one count (or photoelectron) per second. The visual magnitude (MV) of an
    arbitrary object producing photoelectrons in an observation of one second is
    therefore:

        `mv = -2.5 * log10(pe) + zeropoint`

        and

        `mv_to_pe(zeropoint, zeropoint) == 1`

    Args:
        zeropoint: `float`, the zeropoint of the fpa.
        mv: `float`, the visual magnitude of the object.

    Returns:
        A `float`, the visual magnitude in photoelectron per second
    """
    zp = np.asarray(zeropoint)
    mv = np.asarray(mv)
    return 10 ** ((zp - mv) / 2.5)


def pe_to_mv(zeropoint, pe):
    """Converts photoelectrons per second to visual magnitude. The zeropoint of
    an instrument, by definition, is the magnitude of an object that produces
    one count (or photoelectron) per second. The visual magnitude (MV) of an
    arbitrary object producing photoelectrons in an observation of one second is
    therefore:

        `mv = -2.5 * log10(pe) + zeropoint`

        and

        `mv_to_pe(zeropoint, zeropoint) == 1`

    Args:
        zeropoint: `float`, the zeropoint of the fpa.
        pe: `float`, the brightness of the object in photoelectron per second.

    Returns:
        A `float`, the visual magnitude
    """

    zp = np.asarray(zeropoint)
    pe = np.asarray(pe)
    return -2.5 * np.log10(pe) + zp


def add_patch(fpa, r, c, cnt, patch, r_offset=0, c_offset=0, mode='fft'):
    """Add a patch to the input image, `fpa`, centered about each row, column coordinate.
    Patch is multiplied by the `cnt`. `patch` is typically normalized.

    Args:
        fpa: `Tensor`, input image as a 2D tensor.
        r: `list`, list of row pixel coordinates as int.
        c: `list`, list of column pixel coordinates as int.
        cnt: `list`, list of absolute counts. For example, dn or pe.
        patch: `Tensor`, patch image as a 2D tensor
        r_offset: `int`, offset to add to `r` values. Useful to account for
            image pad.
        c_offset: `int`, offset to add to `c` values. Useful to account for
            image pad.
        mode: `string`, specify render mode. fft or overlay. default: fft

    Returns:
        A `Tensor`, a reference to the modified input `fpa` image
    """
    fpa = tensor(fpa)
    patch = tensor(patch, fpa.dtype, device=fpa.device)
    h, w = fpa.shape
    ph, pw = patch.shape
    image = F.pad(fpa, (pw, pw, ph, ph))
    rr = (tensor(r, device=fpa.device) + r_offset).long()
    cc = (tensor(c, device=fpa.device) + c_offset).long()
    cnt = tensor(cnt, fpa.dtype, device=fpa.device)
    if mode == 'fft':
        delta = add_counts(torch.zeros_like(image), rr + 1, cc + 1, cnt)
        image = fftconv2p(delta, _to_shape(patch, image), pad=1)
    else:
        for y, x, v in zip(rr.tolist(), cc.tolist(), cnt):
            if 0 <= y < h + ph and 0 <= x < w + pw:
                image[y:y+ph, x:x+pw] += v * patch
    return crop(image, ph // 2, pw // 2, h, w)


def add_counts(fpa, r, c, cnt, r_offset=0, c_offset=0, interpolation='floor'):
    """Add counts (e.g. digital number (dn), photoelectrons (pe)) to the input
    image.

    Args:
        fpa: `Tensor`, input image as a 2D tensor in real or oversample pixel
            space. Should be a `torch.Variable`.
        r: `list`, list of row pixel coordinates as int
        c: `list`, list of column pixel coordinates as int
        cnt: `list`, list of absolute counts. For example, dn or pe.
        r_offset: `int`, offset to add to `r` values. Useful to account for
            image pad.
        c_offset: `int`, offset to add to `c` values. Useful to account for
            image pad.
        interpolation: `str`, either `floor` to preserve the legacy integer
            scatter behavior, or `bilinear` to distribute fractional counts
            over the four neighboring pixels. Bilinear deposition requires a
            floating point `fpa`; integer FPAs use floor deposition because
            fractional weights cannot be represented in an integer tensor.

    Returns:
        A `Tensor`, a reference to the modified input `fpa` image
    """
    return _deposit(tensor(fpa).clone(), r, c, cnt, r_offset, c_offset, interpolation)


def _deposit(image, r, c, cnt, r_offset=0, c_offset=0, interpolation='floor'):
    """Accumulate duplicates on-device, clipping only out-of-frame contributions."""
    if interpolation not in ('floor', 'bilinear'):
        raise ValueError("interpolation must be 'floor' or 'bilinear'")
    r, c = [tensor(v, torch.float32, device=image.device).flatten() for v in (r, c)]
    values = tensor(cnt, image.dtype, device=image.device).flatten()
    if interpolation == 'bilinear' and image.is_floating_point():
        r, c = r + r_offset, c + c_offset
        y, x = r.floor(), c.floor()
        dy, dx = (r-y).to(image.dtype), (c-x).to(image.dtype)
        r = torch.cat((y, y, y+1, y+1)).long()
        c = torch.cat((x, x+1, x, x+1)).long()
        weights = torch.cat(((1-dy)*(1-dx), (1-dy)*dx, dy*(1-dx), dy*dx))
        values = values.repeat(4) * weights
    else:
        r, c = r.long() + int(r_offset), c.long() + int(c_offset)
    h, w = image.shape
    valid = (r >= 0) & (r < h) & (c >= 0) & (c < w)
    image.index_put_((r.clamp(0, h-1), c.clamp(0, w-1)), values.masked_fill(~valid, 0), accumulate=True)
    return image


def transform_and_fft(fpa, r, c, cnt, t_start, t_end, t_osf, rotation, translation, interpolation='floor', position_offset=0.0):
    """Applies discrete rotation and translation transformations to the center
    point and applies the smear to all other points with an FFT. This has the
    effect of  "smearing" or "streaking" the point between times `t_start` and
    `t_end`. This function has the advantage of a much faster runtime than
    `transform_and_add_counts` when there are many points to transform and the
    disadvantage that all points have the identical smear.

    Args:
        fpa: `Tensor`, input image as a 2D tensor in real or oversample pixel
            space. Should be from a Variable node.
        r: `list`, list of row pixel coordinates.
        c: `list`, list of column pixel coordinates.
        cnt: `list`, list of absolute dn or pe counts.
        t_start: `float`, start time in seconds from t_epoch where t_epoch=0
        t_end: `float`, end time in seconds from t_epoch where t_epoch=0
        t_osf: `int`, temporal oversample factor, determines the number of
            discrete transforms to apply between `t_start` and `t_end`. Value
            should be greather than 0.
        rotation: `float`, clockwise rotation rate in radians/sec
        translation: '[float, float]', translation rate in pixels/sec in
            `[row,col]` order

    Returns:
        A `tuple`:
            fpa: `Tensor`, a reference to the modified input `fpa` image
    """

    s = fpa.shape
    h = tensor(s[0], dtype=torch.float32)
    w = tensor(s[1], dtype=torch.float32)
    h_minus_1 = h - 1.0
    w_minus_1 = w - 1.0
    r = tensor(r, dtype=torch.float32)
    c = tensor(c, dtype=torch.float32)
    cnt = tensor(cnt, dtype=torch.float32)
    t_osf = int(t_osf)

    h_mid = h_minus_1 / 2.0
    w_mid = w_minus_1 / 2.0
    if str(interpolation).lower() == 'bilinear':
        h_mid = torch.floor(h_mid)
        w_mid = torch.floor(w_mid)

    # create PSF by creating point source in the middle then transforming it
    blur = transform_and_add_counts(
        torch.zeros_like(fpa, dtype=torch.float32),
        [h_mid],
        [w_mid],
        [1.0],
        t_start,
        t_end,
        t_osf,
        rotation,
        translation,
        interpolation=interpolation,
    )

    # create delta functions
    (rr, cc) = rotate_and_translate(h_minus_1, w_minus_1, r, c, 0.0, rotation, translation)
    row_offset, col_offset = _position_offsets(position_offset)
    delta = add_counts(
        torch.zeros_like(fpa, dtype=torch.float32),
        rr + row_offset,
        cc + col_offset,
        cnt,
        interpolation=interpolation,
    )

    # FFT
    return fftconv2p(delta, blur, pad=1)


def transform_and_add_counts(fpa, r, c, cnt, t_start, t_end, t_osf, rotation, translation, batch_size=500, filter_out_of_bounds=True, interpolation='floor', position_offset=0.0, position_transform=None):
    """Applies discrete rotation and translation transformations to a set of
    input points. This has the effect of "smearing" or "streaking" the point
    between times `t_start` and `t_end`. The number of transforms calculated is
    specified by the temporal oversample factor, `t_osf`. The total energy is
    conserved.

    Args:
        fpa: `Tensor`, input image as a 2D tensor in real or oversample pixel
            space. Should be from a Variable node.
        r: `list`, list of row pixel coordinates.
        c: `list`, list of column pixel coordinates.
        cnt: `list`, list of absolute dn or pe counts.
        t_start: `float`, start time in seconds from t_epoch where t_epoch=0
        t_end: `float`, end time in seconds from t_epoch where t_epoch=0
        t_osf: `int`, temporal oversample factor, determines the number of
            discrete transforms to apply between `t_start` and `t_end`. Value
            should be greather than 0.
        rotation: `float`, clockwise rotation rate in radians/sec
        translation: '[float, float]', translation rate in pixels/sec in
            `[row,col]` order
        batch_size: `int`: Number of points to process together. Typically a
            larger batch size will process faster due to vectorization at
            the expense of increased memory useage. Default: 500)

    Returns:
        A `tuple`:
            fpa: `Tensor`, a reference to the modified input `fpa` image
    """
    s = fpa.shape
    h = tensor(s[0], dtype=torch.float32)
    w = tensor(s[1], dtype=torch.float32)
    h_minus_1 = h - 1.0
    w_minus_1 = w - 1.0
    r = tensor(r, dtype=torch.float32)
    c = tensor(c, dtype=torch.float32)
    cnt = tensor(cnt, dtype=torch.float32)
    t_osf = int(t_osf)
    row_offset, col_offset = _position_offsets(position_offset)

    # divide pe by the number of discrete points to sample, e.g. for t_osf==2 then i==[0,1]
    cnt_os = cnt / t_osf

    if filter_out_of_bounds and position_transform is None:
        (rr0_tmp, cc0_tmp) = rotate_and_translate(h_minus_1, w_minus_1, r, c, t_start, rotation, translation)
        (rr1_tmp, cc1_tmp) = rotate_and_translate(h_minus_1, w_minus_1, r, c, t_end, rotation, translation)
        rr_lt_0 = torch.logical_and(rr0_tmp < 0, rr1_tmp < 0)
        rr_gt_h = torch.logical_and(rr0_tmp > h, rr1_tmp > h)
        cc_lt_0 = torch.logical_and(cc0_tmp < 0, cc1_tmp < 0)
        cc_gt_w = torch.logical_and(cc0_tmp > w, cc1_tmp > w)
        out_of_bounds = torch.logical_or(torch.logical_or(rr_lt_0, rr_gt_h), torch.logical_or(cc_lt_0, cc_gt_w))
        in_bounds = torch.logical_not(out_of_bounds)
        r_filter = r[in_bounds]
        c_filter = c[in_bounds]
        cnt_os_filter = cnt_os[in_bounds]
    else:
        r_filter = r
        c_filter = c
        cnt_os_filter = cnt_os

    samples = int(t_osf)
    if position_transform is None:
        times = torch.linspace(t_start, t_end, samples, device=fpa.device)
    else:
        batch_size = min(batch_size, max(1, 65536 // samples))
        times = t_start + (torch.arange(samples, device=fpa.device) + .5) * ((t_end - t_start) / samples)
    image = fpa.clone()
    for start in range(0, len(r_filter), batch_size):
        sl = slice(start, start + batch_size)
        tt = times.repeat_interleave(len(r_filter[sl]))
        rr, cc, vv = [v[sl].repeat(samples) for v in (r_filter, c_filter, cnt_os_filter)]
        if position_transform is not None:
            active = vv != 0
            rr, cc, tt, vv = [v[active] for v in (rr, cc, tt, vv)]
        rr, cc = rotate_and_translate(h_minus_1, w_minus_1, rr, cc, tt, rotation, translation)
        if position_transform is not None:
            rr, cc = position_transform(rr, cc)
        _deposit(image, rr + row_offset, cc + col_offset, vv, interpolation=interpolation)
    return image


def _to_shape(a, b):
    y_, x_ = b.shape
    y, x = a.shape
    y_pad = (y_ - y)
    x_pad = (x_ - x)
    return F.pad(a, (x_pad // 2, x_pad - x_pad // 2, y_pad // 2, y_pad - y_pad // 2))
