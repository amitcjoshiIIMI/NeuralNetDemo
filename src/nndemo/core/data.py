"""The example task: is this room comfortable?

Plain-language idea
-------------------
A smart thermostat reads a room's **temperature** and **humidity** and has to decide whether
people will feel comfortable. People are comfortable only in a middle zone, roughly 18 to 24 °C
and 35 to 65% humidity. Too hot or too cold, too humid or too dry, and the room is
uncomfortable.

We use 16 example readings that people have labeled. Eight are comfortable and sit on a small
ring around the middle (the **comfort zone**); eight are uncomfortable and sit on a larger ring
further out. The network sees only each reading's two numbers and must answer "comfortable" or
"uncomfortable".

No straight line can split them, because uncomfortable readings lie on every side: too hot and
too cold are both uncomfortable. So the network needs a hidden layer and an activation function.

Networks work best with inputs of similar size, so readings are **rescaled to 0 to 1**:
temperature 11 to 31 °C becomes 0 to 1, and humidity 0 to 100% becomes 0 to 1. The readings come
from a fixed formula, so they are identical every time and nothing needs downloading. They are
illustrative examples, not measured data.
"""

import numpy as np

CENTER = 0.5
INNER_RADIUS = 0.15
OUTER_RADIUS = 0.42
POINTS_PER_RING = 8

#: Real units for the two rescaled inputs: 0 maps to the first value, 1 to the second.
TEMPERATURE_RANGE = (11.0, 31.0)  # degrees Celsius
HUMIDITY_RANGE = (0.0, 100.0)  # percent


def ring_dataset() -> tuple[np.ndarray, np.ndarray]:
    """Return the 16 fixed dots and their answers.

    Returns:
        ``X``: rescaled readings, shape ``(16, 2)``, all within 0 to 1; column 0 is temperature,
        column 1 is humidity.
        ``y``: answers, shape ``(16, 1)``; 1 = comfortable (first 8 rows), 0 = uncomfortable
        (last 8).
    """
    angles = np.arange(POINTS_PER_RING) * 2 * np.pi / POINTS_PER_RING
    inner = CENTER + INNER_RADIUS * np.column_stack([np.cos(angles), np.sin(angles)])
    # The outer ring is turned by half a step so its dots sit between the inner ones.
    shifted = angles + np.pi / POINTS_PER_RING
    outer = CENTER + OUTER_RADIUS * np.column_stack([np.cos(shifted), np.sin(shifted)])
    X = np.vstack([inner, outer])
    y = np.concatenate([np.ones(POINTS_PER_RING), np.zeros(POINTS_PER_RING)]).reshape(-1, 1)
    return X, y


def to_readings(X: np.ndarray) -> np.ndarray:
    """Convert rescaled inputs back to real units.

    Args:
        X: Rescaled readings, shape ``(n, 2)``, values 0 to 1.

    Returns:
        Shape ``(n, 2)``: column 0 in degrees Celsius, column 1 in percent humidity.
    """
    X = np.asarray(X, dtype=float)
    (t0, t1), (h0, h1) = TEMPERATURE_RANGE, HUMIDITY_RANGE
    return np.column_stack([t0 + (t1 - t0) * X[:, 0], h0 + (h1 - h0) * X[:, 1]])
