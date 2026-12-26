"""Neurons, layers and networks, written from scratch with NumPy.

Plain-language idea
-------------------
* A **neuron** takes some numbers in, multiplies each by a **weight** (how much it "listens" to
  that input), adds them up, adds a **bias** (its own nudge up or down), and passes the total
  through the activation function. It is a weighted vote followed by a dimmer switch.
* A **layer** is a group of neurons that all look at the same inputs.
* A **network** is layers in a row: each layer's outputs become the next layer's inputs. The
  first layer of numbers is the **input layer**, the last layer of neurons is the **output
  layer**, and every layer of neurons in between is a **hidden layer**.
* A network with **two or more hidden layers** is called a **deep** neural network.

Notation (standard, explained once here)
----------------------------------------
* ``X``: inputs, shape ``(n_samples, n_in)``, one row per example.
* ``W``: weights, shape ``(n_in, n_out)``; ``W[i, j]`` is how much neuron ``j`` listens to
  input ``i``.
* ``b``: biases, shape ``(n_out,)``, one per neuron.
* ``Z = X @ W + b``: each neuron's combined input; ``A = sigmoid(Z)``: each neuron's output.
* ``dW``, ``db``, ``dA``: how much the loss would change if that value changed slightly (its
  gradient). Learning nudges each weight a little in the direction that lowers the loss.
"""

from __future__ import annotations

import numpy as np

from nndemo.core.activations import sigmoid, sigmoid_derivative

#: Most neurons any one layer may have, so every connection stays visible on a projector.
MAX_NEURONS_PER_LAYER = 6


def neuron_output(x: np.ndarray, w: np.ndarray, b: float) -> dict:
    """Work through one neuron's calculation step by step, keeping every intermediate value.

    The four steps, in plain language:

    1. **Multiply**: each input times its weight ("how loudly each voter speaks").
    2. **Add**: sum those products ("count the votes").
    3. **Add the bias**: the neuron's own nudge up or down.
    4. **Activate**: pass the total through the sigmoid dimmer switch.

    Args:
        x: Inputs, shape ``(n_in,)``.
        w: Weights, shape ``(n_in,)``.
        b: Bias, a single number.

    Returns:
        Dict with ``products`` (shape ``(n_in,)``), ``weighted_sum`` (float),
        ``with_bias`` (float, the value before activation) and ``output`` (float, after it).
    """
    x = np.asarray(x, dtype=float)
    w = np.asarray(w, dtype=float)
    if x.shape != w.shape or x.ndim != 1:
        raise ValueError(f"x and w must be 1-D with the same length, got {x.shape} and {w.shape}")
    products = x * w
    weighted_sum = float(products.sum())
    with_bias = weighted_sum + float(b)
    output = float(sigmoid(np.array(with_bias)))
    return {
        "products": products,
        "weighted_sum": weighted_sum,
        "with_bias": with_bias,
        "output": output,
    }


class DenseLayer:
    """A layer of sigmoid neurons, each connected to every output of the previous layer.

    Attributes:
        W: Weights, shape ``(n_in, n_out)``.
        b: Biases, shape ``(n_out,)``.
        activation: Always ``"sigmoid"`` in this demo.
        dW, db: Gradients from the last ``backward`` call, same shapes as ``W`` and ``b``.
    """

    activation = "sigmoid"

    def __init__(self, W: np.ndarray, b: np.ndarray):
        """Create a layer from given weights and biases.

        Args:
            W: Weights, shape ``(n_in, n_out)`` with ``n_in >= 1`` and ``1 <= n_out <= 6``.
            b: Biases, shape ``(n_out,)``.

        Raises:
            ValueError: If the shapes disagree or the layer has more than 6 neurons.
        """
        W = np.array(W, dtype=float)
        b = np.array(b, dtype=float)
        if W.ndim != 2 or W.shape[0] < 1 or W.shape[1] < 1:
            raise ValueError(f"W must have shape (n_in, n_out) with both >= 1, got {W.shape}")
        if W.shape[1] > MAX_NEURONS_PER_LAYER:
            raise ValueError(
                f"A layer may have at most {MAX_NEURONS_PER_LAYER} neurons, got {W.shape[1]}"
            )
        if b.shape != (W.shape[1],):
            raise ValueError(f"b must have shape ({W.shape[1]},), got {b.shape}")
        self.W = W
        self.b = b
        self.dW = np.zeros_like(W)
        self.db = np.zeros_like(b)
        self._X: np.ndarray | None = None
        self._A: np.ndarray | None = None

    @property
    def n_in(self) -> int:
        """Number of inputs each neuron receives."""
        return self.W.shape[0]

    @property
    def n_out(self) -> int:
        """Number of neurons in this layer."""
        return self.W.shape[1]

    def forward(self, X: np.ndarray) -> np.ndarray:
        """Compute this layer's outputs: ``A = sigmoid(X @ W + b)``.

        Args:
            X: Inputs, shape ``(n_samples, n_in)``.

        Returns:
            Outputs ``A``, shape ``(n_samples, n_out)``. ``X`` and ``A`` are kept for
            ``backward``.
        """
        X = np.asarray(X, dtype=float)
        Z = X @ self.W + self.b  # each neuron's weighted vote plus its bias
        A = sigmoid(Z)  # each neuron's dimmer switch
        self._X, self._A = X, A
        return A

    def backward(self, dA: np.ndarray) -> np.ndarray:
        """Work out how each weight and bias affected the loss (backpropagation for one layer).

        Plain-language idea: we are told how much the loss would change if each of this
        layer's outputs changed (``dA``). We pass that blame backwards through the dimmer
        switch, then share it out between the weights, the biases and the inputs.

        Args:
            dA: Gradient of the loss with respect to this layer's outputs,
                shape ``(n_samples, n_out)``.

        Returns:
            Gradient with respect to this layer's inputs, shape ``(n_samples, n_in)``, which
            becomes ``dA`` for the previous layer. Also stores ``self.dW`` and ``self.db``.
        """
        if self._X is None or self._A is None:
            raise RuntimeError("Call forward() before backward()")
        # Through the dimmer switch: a change in Z changes A by the curve's slope there.
        dZ = dA * sigmoid_derivative(self._A)
        # Each weight W[i, j] was multiplied by input i, so its blame is input i times dZ[j],
        # added up over all examples.
        self.dW = self._X.T @ dZ
        # Each bias was added directly, so its blame is just dZ, added up over all examples.
        self.db = dZ.sum(axis=0)
        # Each input reached every neuron through a weight, so its blame flows back through
        # those same weights.
        return dZ @ self.W.T


class Network:
    """An ordered list of ``DenseLayer``s, where each layer feeds the next."""

    def __init__(self, layers: list[DenseLayer]):
        """Create a network from layers.

        Args:
            layers: At least one layer; each layer's ``n_out`` must equal the next layer's
                ``n_in``.

        Raises:
            ValueError: If there are no layers or consecutive sizes disagree.
        """
        if not layers:
            raise ValueError("A network needs at least one layer")
        for k in range(len(layers) - 1):
            if layers[k].n_out != layers[k + 1].n_in:
                raise ValueError(
                    f"Layer {k} has {layers[k].n_out} outputs but layer {k + 1} expects "
                    f"{layers[k + 1].n_in} inputs"
                )
        self.layers = layers

    @classmethod
    def init(cls, layer_sizes: list[int], rng: np.random.Generator) -> Network:
        """Build a network with random starting weights and zero biases.

        Args:
            layer_sizes: Inputs first, then the neurons in each layer, e.g. ``[2, 4, 1]``.
            rng: The only source of randomness, so the same seed always gives the same network.

        Returns:
            A new ``Network`` with ``len(layer_sizes) - 1`` layers.
        """
        if len(layer_sizes) < 2:
            raise ValueError("layer_sizes needs at least an input size and one layer size")
        layers = [
            DenseLayer(rng.normal(0.0, 1.0, size=(n_in, n_out)), np.zeros(n_out))
            for n_in, n_out in zip(layer_sizes[:-1], layer_sizes[1:])
        ]
        return cls(layers)

    @property
    def layer_sizes(self) -> list[int]:
        """Inputs first, then the neurons in each layer, e.g. ``[2, 4, 1]``."""
        return [self.layers[0].n_in] + [layer.n_out for layer in self.layers]

    @property
    def hidden_layer_count(self) -> int:
        """Number of hidden layers: every layer of neurons except the output layer."""
        return len(self.layers) - 1

    @property
    def is_deep(self) -> bool:
        """True when the network has two or more hidden layers (a "deep" neural network)."""
        return self.hidden_layer_count >= 2

    def forward(self, X: np.ndarray) -> np.ndarray:
        """Run the inputs through every layer in order.

        Args:
            X: Inputs, shape ``(n_samples, n_in)``.

        Returns:
            Network outputs, shape ``(n_samples, n_out_of_last_layer)``.
        """
        A = np.asarray(X, dtype=float)
        for layer in self.layers:
            A = layer.forward(A)
        return A

    def forward_trace(self, X: np.ndarray) -> list[np.ndarray]:
        """Run the inputs through the network and keep the values at every layer.

        Used to show a signal flowing from input to output, layer by layer.

        Args:
            X: Inputs, shape ``(n_samples, n_in)``.

        Returns:
            ``[X, A_1, ..., A_L]``: the inputs, then each layer's outputs, each of shape
            ``(n_samples, size_of_that_layer)``.
        """
        trace = [np.asarray(X, dtype=float)]
        for layer in self.layers:
            trace.append(layer.forward(trace[-1]))
        return trace

    def get_params(self) -> list[tuple[np.ndarray, np.ndarray]]:
        """Copies of every layer's ``(W, b)``, safe to store as a snapshot."""
        return [(layer.W.copy(), layer.b.copy()) for layer in self.layers]

    @classmethod
    def from_params(cls, params: list[tuple[np.ndarray, np.ndarray]]) -> Network:
        """Rebuild a network from ``get_params()`` output (used to replay snapshots)."""
        return cls([DenseLayer(W.copy(), b.copy()) for W, b in params])
