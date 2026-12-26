"""The example task: is a dot inside or outside the circle?

Plain-language idea
-------------------
We place 16 dots in a square. Eight sit on a small ring near the middle ("inside") and eight sit
on a larger ring further out ("outside"). The network sees only each dot's two coordinates
(how far across, how far up) and must answer "inside" or "outside".

No straight line can split the inside dots from the outside dots, so a network needs a hidden
layer (and an activation function) to solve it. The dots come from a fixed formula, so they are
identical every time and nothing needs downloading.
"""

import numpy as np

CENTER = 0.5
INNER_RADIUS = 0.15
OUTER_RADIUS = 0.42
POINTS_PER_RING = 8


def ring_dataset() -> tuple[np.ndarray, np.ndarray]:
    """Return the 16 fixed dots and their answers.

    Returns:
        ``X``: coordinates, shape ``(16, 2)``, all within the unit square.
        ``y``: answers, shape ``(16, 1)``; 1 = inside (first 8 rows), 0 = outside (last 8).
    """
    angles = np.arange(POINTS_PER_RING) * 2 * np.pi / POINTS_PER_RING
    inner = CENTER + INNER_RADIUS * np.column_stack([np.cos(angles), np.sin(angles)])
    # The outer ring is turned by half a step so its dots sit between the inner ones.
    shifted = angles + np.pi / POINTS_PER_RING
    outer = CENTER + OUTER_RADIUS * np.column_stack([np.cos(shifted), np.sin(shifted)])
    X = np.vstack([inner, outer])
    y = np.concatenate([np.ones(POINTS_PER_RING), np.zeros(POINTS_PER_RING)]).reshape(-1, 1)
    return X, y
