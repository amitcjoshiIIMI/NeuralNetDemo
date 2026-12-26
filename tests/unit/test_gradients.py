"""Numerical gradient checks: compare hand-derived gradients with small nudges."""

import numpy as np

from nndemo.core.losses import binary_cross_entropy, binary_cross_entropy_grad
from nndemo.core.network import DenseLayer

EPS = 1e-6
TOL = 1e-6


def rel_error(a, b):
    return np.max(np.abs(a - b) / np.maximum(1e-8, np.abs(a) + np.abs(b)))


def test_loss_gradient_matches_numerical():
    rng = np.random.default_rng(0)
    p = rng.uniform(0.1, 0.9, size=(5, 1))
    y = rng.integers(0, 2, size=(5, 1)).astype(float)
    analytic = binary_cross_entropy_grad(p, y)
    numeric = np.zeros_like(p)
    for i in range(p.shape[0]):
        up, down = p.copy(), p.copy()
        up[i] += EPS
        down[i] -= EPS
        numeric[i] = (binary_cross_entropy(up, y) - binary_cross_entropy(down, y)) / (2 * EPS)
    assert rel_error(analytic, numeric) < TOL


def test_dense_layer_gradients_match_numerical():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(4, 3))
    layer = DenseLayer(rng.normal(size=(3, 2)), rng.normal(size=2))
    # A simple scalar function of the outputs, with a known gradient dA = C.
    C = rng.normal(size=(4, 2))

    def f():
        return float(np.sum(layer.forward(X) * C))

    f()
    dX = layer.backward(C)

    def numeric_grad(array):
        grad = np.zeros_like(array)
        it = np.nditer(array, flags=["multi_index"])
        for _ in it:
            idx = it.multi_index
            old = array[idx]
            array[idx] = old + EPS
            hi = f()
            array[idx] = old - EPS
            lo = f()
            array[idx] = old
            grad[idx] = (hi - lo) / (2 * EPS)
        return grad

    assert rel_error(layer.dW.copy(), numeric_grad(layer.W)) < TOL
    assert rel_error(layer.db.copy(), numeric_grad(layer.b)) < TOL
    assert rel_error(dX, numeric_grad(X)) < TOL
