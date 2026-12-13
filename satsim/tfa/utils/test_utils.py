import numpy as np


def assert_allclose_according_to_type(actual, expected):
    tolerance = 1e-3 if actual.dtype == np.float16 else 1e-6
    np.testing.assert_allclose(actual, expected, rtol=tolerance, atol=tolerance)
