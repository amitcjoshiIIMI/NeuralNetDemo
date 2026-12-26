# Contract: Presenter Command and Controls

How a presenter starts and drives the demo. See [data-model.md](../data-model.md) for the
navigation state machine.

## Command

```text
uv run nndemo [--windowed] [--start SEGMENT] [--notes-file PATH] [--no-record]
```

| Option | Default | Effect |
|--------|---------|--------|
| (none) | | Opens the demo full screen at the title step; prints notes to the terminal |
| `--windowed` | off | Opens in a normal window instead of full screen (for rehearsal) |
| `--start SEGMENT` | `intro` | Starts at a segment (`intro`, `parts`, `math`, `build`, `deep`, `summary`) |
| `--notes-file PATH` | none | Writes all presenter notes as Markdown to PATH, then exits without opening the demo |
| `--no-record` | off | Skips writing the run record to `runs/` |

Also runnable as `uv run python -m nndemo` with the same options.

Exit codes: `0` normal quit; `2` invalid option or segment name (message on stderr).

## Keyboard controls (demo window focused)

| Key | Action |
|-----|--------|
| Right arrow, Space, Page Down, left mouse click | Next step |
| Left arrow, Page Up, right mouse click | Previous step |
| `1`–`6` | Jump to the start of segment 1–6 (shows its recap) |
| `p` | Learning steps only: play or pause automatic rounds (about 10 s each) |
| `e` | Learning steps only: jump to the final round |
| `f` | Toggle full screen |
| `q`, Escape | Quit |

Keys that do not apply to the current step do nothing; unused keys are named in the terminal so
the presenter can tell the window is receiving key presses. Full screen is switched on just
after the window appears, so the window keeps keyboard focus.

## Terminal output (presenter screen)

On every step change the terminal prints:

```text
[3/6 math · step 12 of 40 · ~4:30 elapsed budget]
<step title>
<full presenter notes for this step>
```

On start-up it prints the run record path (unless `--no-record`) and the final accuracy of the
learning session, so the presenter knows before class that the session succeeds.
