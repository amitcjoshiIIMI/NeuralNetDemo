# Quickstart: Validate the Neural Network Introduction Demo

How to prove the feature works end to end. Interfaces are defined in
[contracts/presenter-cli.md](./contracts/presenter-cli.md) and
[contracts/core-api.md](./contracts/core-api.md).

## Prerequisites

- macOS, Windows or Linux with a display (the demo opens a window).
- `uv` installed.
- For a real session: a projector set up as an extended display, so the terminal with notes
  stays on the laptop screen.

## Setup

```bash
uv sync
```

Creates the environment from `uv.lock` (pinned NumPy, Matplotlib, pytest).

## 1. Core math is correct

```bash
uv run pytest
```

Expected: all tests pass, including the gradient checks, the hand-calculation check, and the
learning session reaching at least 90% accuracy.

## 2. The demo opens and records its run

```bash
uv run nndemo --windowed
```

Expected:
- A window opens on the title step, with a short overview of the four segments.
- The terminal prints the notes for the title step, the run record path in `runs/`, and a final
  learning accuracy of at least 90%.
- The run record JSON contains the seed, git commit, loss and accuracy for every one of the
  500 epochs, the summaries for rounds 0–10, and the final result.

## 3. Walk through every segment

With the window focused, press Right arrow through the whole demo and check:

| Segment | Check | Spec |
|---------|-------|------|
| Parts | All seven parts highlighted one at a time, each with a name and a description; highlight visible in grayscale | Story 1, FR-001/002, FR-016 |
| Math | Four stages with each intermediate number; sigmoid read from the curve; with/without activation compared; the dimmer-switch screen shows the circle, a "preview of a later task" caption, the comfort zone and the legend "comfortable" / "uncomfortable" | Story 2, FR-003 to FR-006a, CR-001, CR-002 |
| Build | Three build stages; "The task: is this room comfortable?" explains the readings, a smart-thermostat use and why a straight line fails, with axes in °C and % humidity; a room reading (24 °C, 50%) flows layer by layer; 10 learning rounds with accuracy rising | Story 3, FR-007 to FR-009a, CR-002 |
| Deep | Hidden layers added one at a time; label changes from "shallow" to "deep" at 2 hidden layers | Story 4, FR-010/011 |
| Summary | Key terms recapped | FR-012 |

Also check by hand: redo the worked neuron calculation on paper and get the same output.

## 4. Navigation and edge cases

- Press Left arrow several times, then Right again: each screen is identical to before.
- Press `4` from the title: the Build segment opens with its recap.
- In the learning steps press `p`: rounds advance on their own; `p` again pauses; `e` jumps to
  the final round.
- Quit and relaunch: the learning rounds show exactly the same numbers.
- If you have a presentation clicker, check that its forward and back buttons work.

## 5. Timing rehearsal (SC-001)

Run `uv run nndemo` full screen, talk through it at a normal pace using the terminal notes, and
time it. Expected: 10 minutes or less. The terminal step counter shows elapsed budget per
segment to help adjust pacing.

## 6. Printable notes

```bash
uv run nndemo --notes-file presenter-notes.md
```

Expected: a Markdown file with every step's title and notes in order, and no window opens.
