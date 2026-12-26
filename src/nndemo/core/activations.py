"""Activation functions: the rule a neuron applies to its combined input.

Plain-language idea
-------------------
A neuron first adds up its weighted inputs into one number, which can be anything from very
negative to very positive. The activation function then turns that number into the neuron's
output. This demo uses one activation everywhere: the **sigmoid**.

Think of sigmoid as **a dimmer switch**. A very negative input turns the light almost fully off
(output near 0), a very positive input turns it almost fully on (output near 1), and inputs near
zero give a half-lit glow (output near 0.5)::

    sigmoid(z) = 1 / (1 + e^(-z))

Without an activation, stacking layers would only ever produce a straight-line rule, however
many layers there were. The bend in the sigmoid curve is what lets a network learn curved
boundaries, such as "inside the circle" versus "outside the circle".
"""

import numpy as np


def sigmoid(z: np.ndarray) -> np.ndarray:
    """Squash any number into the range 0 to 1 (the "dimmer switch").

    Args:
        z: Combined inputs, any shape, e.g. ``(n_samples, n_neurons)``.

    Returns:
        Array of the same shape as ``z`` with values strictly between 0 and 1.

    Note:
        Computed in two branches so that ``exp`` is only ever applied to a non-positive
        number. This avoids overflow warnings for large ``|z|`` without changing the result.
    """
    z = np.asarray(z, dtype=float)
    out = np.empty_like(z)
    positive = z >= 0
    # For z >= 0:  1 / (1 + e^-z), and e^-z <= 1 so it cannot overflow.
    out[positive] = 1.0 / (1.0 + np.exp(-z[positive]))
    # For z < 0: multiply top and bottom by e^z to get e^z / (1 + e^z), and e^z < 1.
    exp_z = np.exp(z[~positive])
    out[~positive] = exp_z / (1.0 + exp_z)
    return out


def sigmoid_derivative(a: np.ndarray) -> np.ndarray:
    """How steep the sigmoid curve is at a point, given the sigmoid's output there.

    If ``a = sigmoid(z)``, the slope of the curve at ``z`` is ``a * (1 - a)``. It is largest
    (0.25) in the middle of the curve and close to 0 at the flat ends. Learning uses this slope
    to know how much a small change in ``z`` would change the output.

    Args:
        a: Sigmoid outputs (not the raw inputs), any shape.

    Returns:
        Array of the same shape as ``a``.
    """
    a = np.asarray(a, dtype=float)
    return a * (1.0 - a)
