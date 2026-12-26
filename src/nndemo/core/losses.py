"""The loss: one number that says how wrong the network's guesses are.

Plain-language idea
-------------------
For each dot the network outputs a number between 0 and 1: its confidence that the dot is
"inside". **Binary cross-entropy** turns those guesses into a single score of wrongness:

* confident and right (say 0.95 when the answer is 1): a tiny penalty;
* unsure (0.5): a medium penalty;
* confident and wrong (0.05 when the answer is 1): a big penalty.

Formula, averaged over all ``n`` dots::

    loss = -mean( y * log(p) + (1 - y) * log(1 - p) )

Learning means changing the weights to make this number smaller.
"""

import numpy as np

#: Keeps p away from exactly 0 or 1, where log() would be infinite.
EPSILON = 1e-12


def binary_cross_entropy(p: np.ndarray, y: np.ndarray) -> float:
    """Average wrongness of the guesses ``p`` against the answers ``y``.

    Args:
        p: Network outputs between 0 and 1, shape ``(n, 1)``.
        y: Correct answers, 0 or 1, shape ``(n, 1)``.

    Returns:
        The mean loss, a single non-negative number (0 would be perfect).
    """
    p = np.clip(np.asarray(p, dtype=float), EPSILON, 1 - EPSILON)
    y = np.asarray(y, dtype=float)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def binary_cross_entropy_grad(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    """How much the loss would change if each guess changed slightly.

    Positive where the guess is too high, negative where it is too low, and larger the more
    confidently wrong the guess is.

    Args:
        p: Network outputs between 0 and 1, shape ``(n, 1)``.
        y: Correct answers, 0 or 1, shape ``(n, 1)``.

    Returns:
        Gradient with respect to ``p``, shape ``(n, 1)``.
    """
    p = np.clip(np.asarray(p, dtype=float), EPSILON, 1 - EPSILON)
    y = np.asarray(y, dtype=float)
    n = p.shape[0]
    return (p - y) / (p * (1 - p)) / n
