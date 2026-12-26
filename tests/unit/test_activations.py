import warnings

import numpy as np

from nndemo.core.activations import sigmoid, sigmoid_derivative


def test_sigmoid_middle_is_half():
    assert sigmoid(np.array(0.0)) == 0.5


def test_sigmoid_extremes_without_overflow():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = sigmoid(np.array([-1000.0, -50.0, 50.0, 1000.0]))
    assert out[0] >= 0.0 and out[0] < 1e-20
    assert out[-1] <= 1.0 and out[-1] > 1 - 1e-12
    assert np.all(np.diff(out) >= 0)


def test_sigmoid_known_value():
    assert np.isclose(sigmoid(np.array(1.0)), 1 / (1 + np.exp(-1.0)))


def test_sigmoid_derivative_matches_finite_difference():
    z = np.linspace(-4, 4, 17)
    eps = 1e-6
    numeric = (sigmoid(z + eps) - sigmoid(z - eps)) / (2 * eps)
    analytic = sigmoid_derivative(sigmoid(z))
    assert np.allclose(analytic, numeric, rtol=1e-6, atol=1e-10)
