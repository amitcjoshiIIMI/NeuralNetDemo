# Contract: Core Math API (`nndemo.core`)

The from-scratch neural network code used by the demo and covered by tests. Shapes follow
[data-model.md](../data-model.md). Every public function documents its inputs, outputs and
array shapes (constitution Principle I). NumPy only (Principle II).

## `nndemo.core.activations`

| Function | Signature | Behavior |
|----------|-----------|----------|
| `sigmoid` | `(z: ndarray) -> ndarray` | `1 / (1 + exp(-z))`, element-wise; numerically stable for large `|z|` |
| `sigmoid_derivative` | `(a: ndarray) -> ndarray` | `a * (1 - a)`, where `a = sigmoid(z)` |

## `nndemo.core.network`

| Name | Signature | Behavior |
|------|-----------|----------|
| `neuron_output` | `(x: (n_in,), w: (n_in,), b: float) -> dict` | Single-neuron worked example: returns `products`, `weighted_sum`, `with_bias`, `output` (all intermediate values for FR-003) |
| `DenseLayer` | `(W: (n_in, n_out), b: (n_out,))` | Raises `ValueError` if shapes disagree or `n_out > 6` |
| `DenseLayer.forward` | `(X: (n, n_in)) -> (n, n_out)` | Stores `X` and outputs for `backward` |
| `DenseLayer.backward` | `(dA: (n, n_out)) -> (n, n_in)` | Computes and stores `dW`, `db`; returns gradient for the previous layer |
| `Network` | `(layers: list[DenseLayer])` | Raises `ValueError` if consecutive sizes disagree |
| `Network.init` | `(layer_sizes: list[int], rng: np.random.Generator) -> Network` | Random weights from the given generator only; zero biases |
| `Network.forward` | `(X: (n, n_in)) -> (n, n_out)` | Runs every layer in order |
| `Network.forward_trace` | `(X: (n, n_in)) -> list[ndarray]` | Values at every layer, for showing the signal flowing (FR-008) |
| `Network.hidden_layer_count` | property `-> int` | `len(layers) - 1` |
| `Network.is_deep` | property `-> bool` | `hidden_layer_count >= 2` |

## `nndemo.core.losses`

| Function | Signature | Behavior |
|----------|-----------|----------|
| `binary_cross_entropy` | `(p: (n, 1), y: (n, 1)) -> float` | Mean loss; clips `p` away from 0 and 1 |
| `binary_cross_entropy_grad` | `(p: (n, 1), y: (n, 1)) -> (n, 1)` | Gradient with respect to `p` |

## `nndemo.core.data`

| Function | Signature | Behavior |
|----------|-----------|----------|
| `ring_dataset` | `() -> (X: (16, 2), y: (16, 1))` | Fixed 8 inside / 8 outside points; identical every call |

## `nndemo.core.training`

| Name | Signature | Behavior |
|------|-----------|----------|
| `TrainingConfig` | dataclass | Fields and defaults as in the data model |
| `accuracy` | `(p: (n, 1), y: (n, 1)) -> float` | Fraction where `(p > 0.5) == y` |
| `run_learning_session` | `(config: TrainingConfig) -> LearningSession` | Deterministic for a given config; returns 11 snapshots (rounds 0–10) and the per-epoch `epoch_history` (500 entries) |

## `nndemo.runs`

| Function | Signature | Behavior |
|----------|-----------|----------|
| `write_run_record` | `(session: LearningSession, runs_dir: Path) -> Path` | Writes the JSON run record and returns its path |

## Guarantees checked by tests

- `neuron_output` matches a hand calculation for the exact numbers used in the demo.
- Analytic gradients of `DenseLayer` and `binary_cross_entropy` match numerical (finite
  difference) gradients to within `1e-6` relative error.
- `run_learning_session(TrainingConfig())`: round 0 accuracy ≤ 0.6, final accuracy ≥ 0.9.
- Two calls with the same config return identical snapshots.
- `Network.is_deep` is false for 0 or 1 hidden layers and true for 2 or more.
