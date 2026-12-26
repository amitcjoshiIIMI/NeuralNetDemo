"""Presenter notes: printed to the terminal on every step, and exportable as Markdown."""

from __future__ import annotations

import textwrap
from pathlib import Path

from nndemo.demo.steps import SEGMENTS, SEGMENTS_BY_ID, Step

TOTAL_MINUTES = sum(s.minutes for s in SEGMENTS)


def elapsed_budget(steps: list[Step], index: int) -> float:
    """Minutes the plan says should have passed when this step appears.

    Each segment's budget is shared equally between its steps.
    """
    step = steps[index]
    minutes = 0.0
    for seg in SEGMENTS:
        if seg.id == step.segment:
            seg_steps = [i for i, s in enumerate(steps) if s.segment == seg.id]
            minutes += seg.minutes * seg_steps.index(index) / len(seg_steps)
            break
        minutes += seg.minutes
    return minutes


def header(steps: list[Step], index: int) -> str:
    """E.g. ``[3/6 math · step 12 of 38 · ~4:30 elapsed budget of 10:00]``."""
    seg = SEGMENTS_BY_ID[steps[index].segment]
    m = elapsed_budget(steps, index)
    total = TOTAL_MINUTES
    return (f"[{seg.number}/{len(SEGMENTS)} {seg.id} \u00b7 step {index + 1} of {len(steps)} "
            f"\u00b7 ~{int(m)}:{round((m % 1) * 60):02d} elapsed budget of "
            f"{int(total)}:{round((total % 1) * 60):02d}]")


def print_step(steps: list[Step], index: int, recap: bool = False) -> None:
    """Print the header, title and full notes for a step."""
    step = steps[index]
    print("\n" + "-" * 78)
    print(header(steps, index))
    if recap:
        seg = SEGMENTS_BY_ID[step.segment]
        print(f"RECAP before '{seg.name}' (press Right to start the segment):")
        for line in seg.recap:
            print(f"  - {line}")
        return
    print(step.title.upper())
    print(textwrap.fill(step.notes, width=78))


def export_markdown(steps: list[Step], path: Path) -> Path:
    """Write every step's title and notes, in order, as a Markdown file."""
    lines = ["# Presenter notes: How a Neural Network Works", ""]
    current = None
    for i, step in enumerate(steps):
        if step.segment != current:
            current = step.segment
            seg = SEGMENTS_BY_ID[current]
            lines += [f"## {seg.number}. {seg.name} (about {seg.minutes:g} min)", ""]
        lines += [f"### Step {i + 1}: {step.title}", ""]
        lines += [f"*On screen:* {' / '.join(step.on_screen)}", ""] if step.on_screen else []
        lines += [step.notes, ""]
    path = Path(path)
    path.write_text("\n".join(lines))
    return path
