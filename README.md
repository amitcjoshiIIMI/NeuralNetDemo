# How a Neural Network Works: a 10-minute demo

A presenter-led demonstration for undergraduates with no background in neural networks. It
shows on a projector:

1. **The parts** of a neural network: input layer, neurons, hidden layer, output layer,
   weights, bias and the activation function.
2. **The math in plain language**: one neuron worked through with small numbers you can check
   by hand.
3. **How a network is built**, step by step, and a short **learning session** where the network
   learns to tell, like a smart thermostat, whether a room is comfortable from its temperature
   and humidity.
4. **When a network becomes "deep"**: two or more hidden layers.

All the neural network math is written from scratch with NumPy (no machine-learning
frameworks), and every run shows exactly the same numbers.

## Setup

Requires [uv](https://docs.astral.sh/uv/). From this folder:

```bash
uv sync
```

## Presenting

```bash
uv run nndemo
```

The demo opens full screen. If a key press does nothing, click the demo window once to give it
keyboard focus (a click also moves forward). **Use an extended display**, not mirroring: put the demo window on
the projector and keep the terminal on your laptop screen. The terminal shows the full
presenter notes for every step, plus a pacing readout such as
`[3/6 math · step 12 of 38 · ~3:00 elapsed budget of 10:00]`.

| Key | Action |
|-----|--------|
| Right arrow, Space, Page Down, left-click | Next step (presentation clickers work too) |
| Left arrow, Page Up, right-click | Previous step |
| `1` to `6` | Jump to a segment (shows a short recap first) |
| `p` | During learning: play or pause the rounds (about 10 seconds each) |
| `e` | During learning: jump to the final round |
| `f` | Toggle full screen |
| `q`, Escape | Quit |

Options:

| Option | Effect |
|--------|--------|
| `--windowed` | Normal window instead of full screen (for rehearsing) |
| `--start SEGMENT` | Start at `intro`, `parts`, `math`, `build`, `deep` or `summary` |
| `--notes-file PATH` | Write all presenter notes as Markdown to PATH (to print), then exit |
| `--no-record` | Do not write a run record |

Before class, rehearse once with `uv run nndemo --windowed` and time yourself: the segments
are planned as 0.5 + 2 + 2 + 3 + 2 + 0.5 = 10 minutes.

## Run records

Each launch writes a record of the learning session to the `runs/` folder (not tracked by
git), named like `runs/20261226-101500-learning-session.json`. It holds the settings and random
seed, the git commit, the loss and accuracy after every one of the 500 training updates, the
per-round summaries shown on screen, and the final result. The settings live in
`src/nndemo/config.py`.

## For developers

```bash
uv run pytest
```

The tests cover the from-scratch math: activations, network shapes, the hand-worked neuron
example, numerical gradient checks, the learning session reaching at least 90% accuracy, and
reproducibility.

- `src/nndemo/core/`: the neural network math (tested)
- `src/nndemo/demo/`: the presentation: steps and notes (`steps.py`), drawing (`render.py`),
  window and keys (`app.py`), terminal notes (`notes.py`)
- `specs/001-nn-intro-demo/`: the specification, plan and tasks this was built from
- `.specify/memory/constitution.md`: the project's principles
