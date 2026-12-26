"""Command line: ``uv run nndemo [--windowed] [--start SEGMENT] [--notes-file PATH] [--no-record]``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from nndemo.core.training import run_learning_session
from nndemo.demo.steps import SEGMENTS, build_steps

#: Run records go in runs/ at the repository root.
RUNS_DIR = Path(__file__).resolve().parents[2] / "runs"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="nndemo",
        description="A 10-minute, presenter-led introduction to neural networks.",
    )
    parser.add_argument("--windowed", action="store_true",
                        help="open in a normal window instead of full screen (for rehearsal)")
    parser.add_argument("--start", default="intro", choices=[s.id for s in SEGMENTS],
                        metavar="SEGMENT",
                        help="segment to start at: " + ", ".join(s.id for s in SEGMENTS))
    parser.add_argument("--notes-file", type=Path, metavar="PATH",
                        help="write all presenter notes as Markdown to PATH, then exit")
    parser.add_argument("--no-record", action="store_true",
                        help="do not write a run record to runs/")
    return parser.parse_args(argv)  # exits with code 2 on invalid options


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    session = run_learning_session()
    steps = build_steps(session)

    if args.notes_file:
        from nndemo.demo.notes import export_markdown

        path = export_markdown(steps, args.notes_file)
        print(f"Presenter notes written to {path}")
        return 0

    if not args.no_record:
        from nndemo.runs import write_run_record

        print(f"Run record: {write_run_record(session, RUNS_DIR)}")
    final = session.final
    print(f"Learning session: {round(session.snapshots[0].accuracy * 16)} -> "
          f"{round(final.accuracy * 16)} of 16 correct ({final.accuracy:.0%}) after "
          f"{final.updates} updates.")
    print(f"{len(steps)} steps. Keys: Right/Space/PageDown next, Left/PageUp back, 1-6 jump, "
          "p play/pause, e end of learning, f full screen, q quit. Click = next.")

    from nndemo.demo.app import Presenter

    Presenter(steps, session, start=args.start, fullscreen=not args.windowed).show()
    return 0


if __name__ == "__main__":
    sys.exit(main())
