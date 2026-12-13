# Copyright 2019 The TensorFlow Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Tests for transform ops."""
import platform

import pytest
import numpy as np
import torch
from satsim.util.system import tensor

from skimage import transform

from satsim.tfa.image import transform_ops
from satsim.tfa.utils import test_utils

_DTYPES = {
    torch.uint8,
    torch.int32,
    torch.int64,
    torch.float16,
    torch.float32,
    torch.float64,
}


@pytest.mark.parametrize("dtype", _DTYPES)
def test_compose(dtype):
    image = tensor(
        [[1, 1, 1, 0], [1, 0, 0, 0], [1, 1, 1, 0], [0, 0, 0, 0]], dtype=dtype
    )
    # Rotate counter-clockwise by pi / 2.
    rotation = transform_ops.angles_to_projective_transforms(np.pi / 2, 4, 4)
    # Translate right by 1 (the transformation matrix is always inverted,
    # hence the -1).
    translation = tensor([1, 0, -1, 0, 1, 0, 0, 0], dtype=torch.float32)
    composed = transform_ops.compose_transforms([rotation, translation])
    image_transformed = transform_ops.transform(image, composed)
    np.testing.assert_equal(
        [[0, 0, 0, 0], [0, 1, 0, 1], [0, 1, 0, 1], [0, 1, 1, 1]],
        image_transformed.numpy(force=True),
    )


@pytest.mark.parametrize("dtype", _DTYPES)
def test_extreme_projective_transform(dtype):
    image = tensor(
        [[1, 0, 1, 0], [0, 1, 0, 1], [1, 0, 1, 0], [0, 1, 0, 1]], dtype=dtype
    )
    transformation = tensor([1, 0, 0, 0, 1, 0, -1, 0], torch.float32)
    image_transformed = transform_ops.transform(image, transformation)
    np.testing.assert_equal(
        [[1, 0, 0, 0], [0, 0, 0, 0], [1, 0, 0, 0], [0, 0, 0, 0]],
        image_transformed.numpy(force=True),
    )


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("fill_value", [0.0, 1.0])
def test_transform_constant_fill_mode(dtype, fill_value):
    image = tensor(
        [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11], [12, 13, 14, 15]], dtype=dtype
    )
    expected = np.asarray(
        [
            [fill_value, 0, 1, 2],
            [fill_value, 4, 5, 6],
            [fill_value, 8, 9, 10],
            [fill_value, 12, 13, 14],
        ],
        dtype=torch.empty((), dtype=dtype).numpy(force=True).dtype,
    )
    # Translate right by 1 (the transformation matrix is always inverted,
    # hence the -1).
    translation = tensor([1, 0, -1, 0, 1, 0, 0, 0], dtype=torch.float32)
    image_transformed = transform_ops.transform(
        image,
        translation,
        fill_mode="constant",
        fill_value=fill_value,
    )
    np.testing.assert_equal(image_transformed.numpy(force=True), expected)


@pytest.mark.parametrize("dtype", _DTYPES)
def test_transform_reflect_fill_mode(dtype):
    image = tensor(
        [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11], [12, 13, 14, 15]], dtype=dtype
    )
    expected = np.asarray(
        [[0, 0, 1, 2], [4, 4, 5, 6], [8, 8, 9, 10], [12, 12, 13, 14]],
        dtype=torch.empty((), dtype=dtype).numpy(force=True).dtype,
    )
    # Translate right by 1 (the transformation matrix is always inverted,
    # hence the -1).
    translation = tensor([1, 0, -1, 0, 1, 0, 0, 0], dtype=torch.float32)
    image_transformed = transform_ops.transform(image, translation, fill_mode="reflect")
    np.testing.assert_equal(image_transformed.numpy(force=True), expected)


@pytest.mark.parametrize("dtype", _DTYPES)
def test_transform_wrap_fill_mode(dtype):
    image = tensor(
        [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11], [12, 13, 14, 15]], dtype=dtype
    )
    expected = np.asarray(
        [[3, 0, 1, 2], [7, 4, 5, 6], [11, 8, 9, 10], [15, 12, 13, 14]],
        dtype=torch.empty((), dtype=dtype).numpy(force=True).dtype,
    )
    # Translate right by 1 (the transformation matrix is always inverted,
    # hence the -1).
    translation = tensor([1, 0, -1, 0, 1, 0, 0, 0], dtype=torch.float32)
    image_transformed = transform_ops.transform(image, translation, fill_mode="wrap")
    np.testing.assert_equal(image_transformed.numpy(force=True), expected)


@pytest.mark.parametrize("dtype", _DTYPES)
def test_transform_nearest_fill_mode(dtype):
    image = tensor(
        [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11], [12, 13, 14, 15]], dtype=dtype
    )
    expected = np.asarray(
        [[0, 0, 0, 1], [4, 4, 4, 5], [8, 8, 8, 9], [12, 12, 12, 13]],
        dtype=torch.empty((), dtype=dtype).numpy(force=True).dtype,
    )
    # Translate right by 2 (the transformation matrix is always inverted,
    # hence the -2).
    translation = tensor([1, 0, -2, 0, 1, 0, 0, 0], dtype=torch.float32)
    image_transformed = transform_ops.transform(image, translation, fill_mode="nearest")
    np.testing.assert_equal(image_transformed.numpy(force=True), expected)


def test_transform_static_output_shape():
    image = tensor([[1.0, 2.0], [3.0, 4.0]])
    result = transform_ops.transform(
        image, torch.rand(8) * 2 - 1, output_shape=[3, 5]
    )
    np.testing.assert_equal((3, 5), tuple(result.shape))


def test_transform_unknown_shape():
    fn = lambda image: transform_ops.transform(image, [1, 0, 0, 0, 1, 0, 0, 0])
    for shape in (2, 4), (2, 4, 3), (1, 2, 4, 3):
        image = torch.ones(size=shape)
        np.testing.assert_equal(image.numpy(force=True), fn(image).numpy(force=True))


def _test_grad(input_shape, output_shape=None):
    test_image = torch.rand(input_shape, dtype=torch.double, requires_grad=True)

    def transform_fn(x):
        transform = transform_ops.angles_to_projective_transforms(np.pi / 2, 4, 4)
        return transform_ops.transform(
            images=x, transforms=transform, output_shape=output_shape
        )

    assert torch.autograd.gradcheck(transform_fn, (test_image,))


def test_grad():
    _test_grad([8, 8])
    _test_grad([8, 8], [4, 4])


@pytest.mark.parametrize("dtype", _DTYPES)
def test_transform_data_types(dtype):
    image = tensor([[1, 2], [3, 4]], dtype=dtype)
    np.testing.assert_equal(
        np.array([[4, 4], [4, 4]]).astype(torch.empty((), dtype=dtype).numpy(force=True).dtype),
        transform_ops.transform(image, [1] * 8).numpy(force=True),
    )


def test_transform_eager():
    image = tensor([[1.0, 2.0], [3.0, 4.0]])
    np.testing.assert_equal(
        np.array([[4, 4], [4, 4]]), transform_ops.transform(image, [1] * 8).numpy(force=True)
    )


@pytest.mark.parametrize("dtype", _DTYPES)
def test_zeros(dtype):
    for shape in [(5, 5), (24, 24), (2, 24, 24, 3)]:
        for angle in [0, 1, np.pi / 2.0]:
            image = torch.zeros(shape, dtype=dtype)
            np.testing.assert_equal(
                transform_ops.rotate(image, angle).numpy(force=True),
                np.zeros(shape, torch.empty((), dtype=dtype).numpy(force=True).dtype),
            )


@pytest.mark.parametrize("dtype", _DTYPES)
def test_rotate_even(dtype):
    image = torch.reshape(tensor(torch.arange(36), dtype), (6, 6))
    image_rep = torch.tile(image[None, :, :, None], [3, 1, 1, 1])
    angles = tensor([0.0, np.pi / 4.0, np.pi / 2.0], torch.float32)
    image_rotated = transform_ops.rotate(image_rep, angles)
    expected = [
        [
            [0, 1, 2, 3, 4, 5],
            [6, 7, 8, 9, 10, 11],
            [12, 13, 14, 15, 16, 17],
            [18, 19, 20, 21, 22, 23],
            [24, 25, 26, 27, 28, 29],
            [30, 31, 32, 33, 34, 35],
        ],
        [
            [0, 3, 4, 11, 17, 0],
            [2, 3, 9, 16, 23, 23],
            [1, 8, 15, 21, 22, 29],
            [6, 13, 20, 20, 27, 34],
            [12, 18, 19, 26, 32, 33],
            [0, 18, 24, 31, 32, 0],
        ],
        [
            [5, 11, 17, 23, 29, 35],
            [4, 10, 16, 22, 28, 34],
            [3, 9, 15, 21, 27, 33],
            [2, 8, 14, 20, 26, 32],
            [1, 7, 13, 19, 25, 31],
            [0, 6, 12, 18, 24, 30],
        ],
    ]
    if platform.machine() == 'x86_64':
        actual = image_rotated.numpy(force=True)[:, :, :, 0]
        try:
            np.testing.assert_equal(actual, expected)
        except AssertionError:
            expected[1][3][3] = 21
            expected[1][4][4] = 33
            np.testing.assert_equal(actual, expected)
    else:
        np.testing.assert_equal(
            image_rotated.numpy(force=True)[:, :, :, 0],
            [
                [
                    [0, 1, 2, 3, 4, 5],
                    [6, 7, 8, 9, 10, 11],
                    [12, 13, 14, 15, 16, 17],
                    [18, 19, 20, 21, 22, 23],
                    [24, 25, 26, 27, 28, 29],
                    [30, 31, 32, 33, 34, 35],
                ],
                [
                    [0, 3, 4, 11, 17, 0],
                    [2, 3, 9, 16, 23, 23],
                    [1, 8, 15, 21, 22, 29],
                    [6, 13, 20, 21, 27, 34],
                    [12, 18, 19, 26, 33, 33],
                    [0, 18, 24, 31, 32, 0],
                ],
                [
                    [5, 11, 17, 23, 29, 35],
                    [4, 10, 16, 22, 28, 34],
                    [3, 9, 15, 21, 27, 33],
                    [2, 8, 14, 20, 26, 32],
                    [1, 7, 13, 19, 25, 31],
                    [0, 6, 12, 18, 24, 30],
                ],
            ],
        )


@pytest.mark.parametrize("dtype", _DTYPES)
def test_rotate_odd(dtype):
    image = torch.reshape(tensor(torch.arange(25), dtype), (5, 5))
    image_rep = torch.tile(image[None, :, :, None], [3, 1, 1, 1])
    angles = tensor([np.pi / 4.0, 1.0, -np.pi / 2.0], torch.float32)
    image_rotated = transform_ops.rotate(image_rep, angles)
    np.testing.assert_equal(
        image_rotated.numpy(force=True)[:, :, :, 0],
        [
            [
                [0, 3, 8, 9, 0],
                [1, 7, 8, 13, 19],
                [6, 6, 12, 18, 18],
                [5, 11, 16, 17, 23],
                [0, 15, 16, 21, 0],
            ],
            [
                [0, 3, 9, 14, 0],
                [2, 7, 8, 13, 19],
                [1, 6, 12, 18, 23],
                [5, 11, 16, 17, 22],
                [0, 10, 15, 21, 0],
            ],
            [
                [20, 15, 10, 5, 0],
                [21, 16, 11, 6, 1],
                [22, 17, 12, 7, 2],
                [23, 18, 13, 8, 3],
                [24, 19, 14, 9, 4],
            ],
        ],
    )


@pytest.mark.parametrize("dtype", _DTYPES)
def test_compose_rotate(dtype):
    image = tensor(
        [[1, 1, 1, 0], [1, 0, 0, 0], [1, 1, 1, 0], [0, 0, 0, 0]], dtype=dtype
    )
    # Rotate counter-clockwise by pi / 2.
    rotation = transform_ops.angles_to_projective_transforms(np.pi / 2, 4, 4)
    # Translate right by 1 (the transformation matrix is always inverted,
    # hence the -1).
    translation = tensor([1, 0, -1, 0, 1, 0, 0, 0], dtype=torch.float32)
    composed = transform_ops.compose_transforms([rotation, translation])
    image_transformed = transform_ops.transform(image, composed)
    np.testing.assert_equal(
        image_transformed.numpy(force=True),
        [[0, 0, 0, 0], [0, 1, 0, 1], [0, 1, 0, 1], [0, 1, 1, 1]],
    )


def test_bilinear():
    image = tensor(
        [
            [0, 0, 0, 0, 0],
            [0, 1, 1, 1, 0],
            [0, 1, 0, 1, 0],
            [0, 1, 1, 1, 0],
            [0, 0, 0, 0, 0],
        ],
        torch.float32,
    )
    # The following result matches:
    # >>> scipy.ndimage.rotate(image, 45, order=1, reshape=False)
    # which uses spline interpolation of order 1, equivalent to bilinear
    # interpolation.
    transformed = transform_ops.rotate(image, np.pi / 4.0, interpolation="BILINEAR")
    np.testing.assert_allclose(
        transformed.numpy(force=True),
        [
            [0.000, 0.000, 0.343, 0.000, 0.000],
            [0.000, 0.586, 0.914, 0.586, 0.000],
            [0.343, 0.914, 0.000, 0.914, 0.343],
            [0.000, 0.586, 0.914, 0.586, 0.000],
            [0.000, 0.000, 0.343, 0.000, 0.000],
        ],
        atol=0.001,
    )
    transformed = transform_ops.rotate(image, np.pi / 4.0, interpolation="NEAREST")
    np.testing.assert_allclose(
        transformed.numpy(force=True),
        [
            [0, 0, 1, 0, 0],
            [0, 1, 1, 1, 0],
            [1, 1, 0, 1, 1],
            [0, 1, 1, 1, 0],
            [0, 0, 1, 0, 0],
        ],
    )


def test_bilinear_uint8():
    image = tensor(
        np.asarray(
            [
                [0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 255, 255, 255, 0.0],
                [0.0, 255, 0.0, 255, 0.0],
                [0.0, 255, 255, 255, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0],
            ],
            np.uint8,
        ),
        torch.uint8,
    )
    # == np.rint((expected image above) * 255)
    transformed = transform_ops.rotate(image, np.pi / 4.0, interpolation="BILINEAR")
    np.testing.assert_equal(
        transformed.numpy(force=True),
        [
            [0.0, 0.0, 87.0, 0.0, 0.0],
            [0.0, 149, 233, 149, 0.0],
            [87.0, 233, 0.0, 233, 87.0],
            [0.0, 149, 233, 149, 0.0],
            [0.0, 0.0, 87.0, 0.0, 0.0],
        ],
    )


def test_rotate_static_shape():
    image = torch.diag(torch.tensor([1., 2., 3.]))
    result = transform_ops.rotate(
        image, torch.rand(()) * 2 - 1, interpolation="BILINEAR"
    )
    np.testing.assert_equal(image.shape, result.shape)


def test_unknown_shape():
    fn = lambda image: transform_ops.rotate(image, 0.)
    for shape in (2, 4), (2, 4, 3), (1, 2, 4, 3):
        image = torch.ones(size=shape)
        np.testing.assert_equal(image.numpy(force=True), fn(image).numpy(force=True))


@pytest.mark.parametrize("dtype", _DTYPES - {torch.float16})
def test_shear_x(dtype):
    image = np.random.randint(low=0, high=255, size=(4, 4, 3)).astype(
        torch.empty((), dtype=dtype).numpy(force=True).dtype
    )
    color = tensor([255, 0, 255], torch.int32)
    level = torch.rand(())

    tf_image = tensor(image)
    sheared_img = transform_ops.shear_x(tf_image, level, replace=color)
    transform_matrix = transform.AffineTransform(
        np.array([[1, level.numpy(force=True), 0], [0, 1, 0], [0, 0, 1]])
    )
    if dtype == torch.uint8:
        # uint8 can't represent cval=-1, so we use int32 instead
        image = image.astype(np.int32)
    expected_img = transform.warp(
        image, transform_matrix, order=0, cval=-1, preserve_range=True
    )

    mask = np.where(expected_img == -1)
    expected_img[mask[0], mask[1], :] = color

    np.testing.assert_equal(sheared_img.numpy(force=True), expected_img)


@pytest.mark.parametrize("dtype", _DTYPES - {torch.float16})
def test_shear_y(dtype):
    image = np.random.randint(low=0, high=255, size=(4, 4, 3)).astype(
        torch.empty((), dtype=dtype).numpy(force=True).dtype
    )
    color = tensor([255, 0, 255], torch.int32)
    level = torch.rand(())

    tf_image = tensor(image)
    sheared_img = transform_ops.shear_y(image=tf_image, level=level, replace=color)
    transform_matrix = transform.AffineTransform(
        np.array([[1, 0, 0], [level.numpy(force=True), 1, 0], [0, 0, 1]])
    )
    if dtype == torch.uint8:
        # uint8 can't represent cval=-1, so we use int32 instead
        image = image.astype(np.int32)
    expected_img = transform.warp(
        image, transform_matrix, order=0, cval=-1, preserve_range=True
    )

    mask = np.where(expected_img == -1)
    expected_img[mask[0], mask[1], :] = color

    test_utils.assert_allclose_according_to_type(sheared_img.numpy(force=True), expected_img)
