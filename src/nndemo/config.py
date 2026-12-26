"""Every demo setting in one place, including the only random seed (constitution Principle IV)."""

# --- Learning session --------------------------------------------------------------------
#: The only source of randomness. Chosen from seeds 0-39 because the network starts near chance
#: (6 of 16 correct) and then improves a little every round until all 16 are correct
#: (6, 9, 9, 9, 10, 11, 12, 13, 14, 15, 16), which shows learning gradually. Checked by
#: tests/unit/test_training.py.
SEED = 13
#: Inputs, hidden neurons, output.
LAYER_SIZES = [2, 4, 1]
#: Size of each weight nudge.
LEARNING_RATE = 2.0
#: Rounds shown in the demo, and weight updates between rounds (10 x 50 = 500 updates).
#: 50 per round (not the 300 first planned) so that accuracy rises across all 10 rounds instead
#: of reaching 16 of 16 by round 3 and then standing still.
ROUNDS = 10
UPDATES_PER_ROUND = 50

# --- Worked single-neuron example (Math segment) -------------------------------------------
#: Small one-decimal numbers so students can check the arithmetic by hand.
WORKED_INPUTS = (0.5, 0.8)
WORKED_WEIGHTS = (0.4, -0.2)
WORKED_BIAS = 0.3

# --- Presentation ---------------------------------------------------------------------------
FIGURE_SIZE = (16, 9)  # inches, 16:9
TITLE_SIZE = 30  # points; at least 28
LABEL_SIZE = 18  # points; minimum for any text on screen
PHRASE_SIZE = 22  # on-screen key phrases
AUTO_PLAY_SECONDS = 10  # seconds per learning round when playing

# Colorblind-safe palette (Okabe-Ito). Highlights never rely on color alone.
COLORS = {
    "input": "#0072B2",  # blue
    "hidden": "#009E73",  # bluish green
    "output": "#D55E00",  # vermillion
    "highlight": "#E69F00",  # orange
    "inside": "#0072B2",
    "outside": "#D55E00",
    "neutral": "#555555",
    "faint": "#BBBBBB",
    "background": "#FFFFFF",
    "text": "#111111",
}
