"""Learning: guess, measure how wrong, nudge every weight, repeat.

Plain-language idea
-------------------
One **update** works like this:

1. The network guesses an answer for all 16 dots (the forward pass).
2. The loss measures how wrong those guesses are.
3. Backpropagation works out, for every weight and bias, which direction would make the loss
   a little smaller.
4. Every weight and bias is nudged a small step in that direction. The step size is the
   **learning rate**.

This is called **gradient descent**: like walking downhill in fog by always stepping the way
the ground slopes down. Each update uses all 16 dots, so one update is also one **epoch** (one
full pass over the data).

The demo shows 10 **rounds** of 300 updates each. The whole session is computed once at start-up
from a fixed seed, so it replays identically every time.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

from nndemo import config
from nndemo.core.data import ring_dataset
from nndemo.core.losses import binary_cross_entropy, binary_cross_entropy_grad
from nndemo.core.network import Network


@dataclass(frozen=True)
class TrainingConfig:
    """Settings for one learning session; defaults come from ``nndemo.config``."""

    seed: int = config.SEED
    layer_sizes: tuple[int, ...] = tuple(config.LAYER_SIZES)
    learning_rate: float = config.LEARNING_RATE
    rounds: int = config.ROUNDS
    updates_per_round: int = config.UPDATES_PER_ROUND

    def to_dict(self) -> dict:
        """Plain dict for the run record."""
        d = asdict(self)
        d["layer_sizes"] = list(self.layer_sizes)
        return d


@dataclass
class TrainingSnapshot:
    """The network's state after a given number of updates.

    Attributes:
        round: 0 means before any learning; 1 to ``rounds`` after each round.
        updates: Total weight updates so far (``round * updates_per_round``).
        weights: Copies of every layer's ``(W, b)``.
        loss: Average loss on the 16 dots.
        accuracy: Fraction of the 16 dots answered correctly, 0 to 1.
    """

    round: int
    updates: int
    weights: list[tuple[np.ndarray, np.ndarray]]
    loss: float
    accuracy: float

    def network(self) -> Network:
        """Rebuild the network exactly as it was at this snapshot."""
        return Network.from_params(self.weights)


@dataclass
class LearningSession:
    """A complete, precomputed learning run.

    Attributes:
        config: The settings used.
        snapshots: ``rounds + 1`` snapshots, rounds 0 to ``rounds``.
        epoch_history: One ``{"epoch", "loss", "accuracy"}`` entry after every update
            (``rounds * updates_per_round`` entries).
    """

    config: TrainingConfig
    snapshots: list[TrainingSnapshot] = field(default_factory=list)
    epoch_history: list[dict] = field(default_factory=list)

    @property
    def final(self) -> TrainingSnapshot:
        """The last snapshot, after all rounds."""
        return self.snapshots[-1]


def accuracy(p: np.ndarray, y: np.ndarray) -> float:
    """Fraction of guesses on the right side of 0.5.

    Args:
        p: Network outputs between 0 and 1, shape ``(n, 1)``.
        y: Correct answers, 0 or 1, shape ``(n, 1)``.

    Returns:
        A number from 0 (all wrong) to 1 (all right).
    """
    return float(np.mean((np.asarray(p) > 0.5) == (np.asarray(y) > 0.5)))


def run_learning_session(cfg: TrainingConfig | None = None) -> LearningSession:
    """Train the demo network from scratch and record every round and every epoch.

    Args:
        cfg: Settings; ``TrainingConfig()`` if omitted.

    Returns:
        A ``LearningSession``. The same settings always give an identical session.
    """
    cfg = cfg or TrainingConfig()
    X, y = ring_dataset()
    net = Network.init(list(cfg.layer_sizes), np.random.default_rng(cfg.seed))
    session = LearningSession(config=cfg)
    total_updates = cfg.rounds * cfg.updates_per_round

    for update in range(total_updates + 1):
        # 1. Guess: run all 16 dots through the network.
        p = net.forward(X)
        loss = binary_cross_entropy(p, y)
        acc = accuracy(p, y)

        # Record how things stand after `update` updates.
        if update > 0:
            session.epoch_history.append({"epoch": update, "loss": loss, "accuracy": acc})
        if update % cfg.updates_per_round == 0:
            session.snapshots.append(
                TrainingSnapshot(
                    round=update // cfg.updates_per_round,
                    updates=update,
                    weights=net.get_params(),
                    loss=loss,
                    accuracy=acc,
                )
            )
        if update == total_updates:
            break

        # 2 and 3. Measure the error and pass the blame backwards, layer by layer.
        grad = binary_cross_entropy_grad(p, y)
        for layer in reversed(net.layers):
            grad = layer.backward(grad)

        # 4. Nudge every weight and bias a small step downhill.
        for layer in net.layers:
            layer.W -= cfg.learning_rate * layer.dW
            layer.b -= cfg.learning_rate * layer.db

    return session
