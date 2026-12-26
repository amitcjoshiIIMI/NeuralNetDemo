"""The presenter window: one full-screen figure, driven from the keyboard or a clicker.

Keys: Right / Space / Page Down = next; Left / Page Up = back; 1-6 = jump to a segment (shows
its recap first); on learning steps, p = play or pause and e = jump to the final round;
f = full screen; q / Escape = quit.

Each step is drawn only from its own data, so going back always shows exactly what was shown
before.
"""

from __future__ import annotations

import matplotlib
import matplotlib.pyplot as plt

from nndemo import config
from nndemo.core.training import LearningSession
from nndemo.demo import notes
from nndemo.demo.render import RenderContext, render_step
from nndemo.demo.steps import SEGMENTS, SEGMENTS_BY_ID, Step, first_step_of

NEXT_KEYS = {"right", " ", "pagedown", "down"}
BACK_KEYS = {"left", "pageup", "up", "backspace"}


def _disable_default_keys() -> None:
    """Matplotlib's own shortcuts (p = pan, s = save, ...) would clash with ours."""
    for name in list(matplotlib.rcParams):
        if name.startswith("keymap."):
            matplotlib.rcParams[name] = []


class Presenter:
    """Navigation state ``(index, recap, playing)`` plus the window that shows it."""

    def __init__(self, steps: list[Step], session: LearningSession, start: str = "intro",
                 fullscreen: bool = True):
        _disable_default_keys()
        self.steps = steps
        self.session = session
        self.index = first_step_of(steps, start)
        self.recap = start != "intro"  # a mid-demo start shows that segment's recap first
        self.playing = False
        self.fig = plt.figure(figsize=config.FIGURE_SIZE)
        self.fig.canvas.manager.set_window_title("How a Neural Network Works")
        self.fig.canvas.mpl_connect("key_press_event", self._on_key)
        self.fig.canvas.mpl_connect("button_press_event", self._on_click)
        self.timer = self.fig.canvas.new_timer(interval=config.AUTO_PLAY_SECONDS * 1000)
        self.timer.add_callback(self._on_tick)
        self.fullscreen = fullscreen
        # Full screen and focus are applied just after the window appears (see show()):
        # switching to full screen before the window exists can leave it without keyboard focus.
        self._startup = self.fig.canvas.new_timer(interval=300)
        self._startup.single_shot = True
        self._startup.add_callback(self._after_window_shown)

    # --- Drawing ---------------------------------------------------------------------------

    def show(self) -> None:
        """Draw the first step and hand control to the window until it closes."""
        self._draw()
        print("Tip: if a key press does nothing, click once on the demo window to give it "
              "focus. Left-click also moves forward, right-click moves back.")
        self._startup.start()
        plt.show()

    def _after_window_shown(self) -> None:
        """Bring the demo window to the front, then go full screen if requested."""
        manager = self.fig.canvas.manager
        try:
            # The default macOS backend (and some others) can raise and focus the window.
            if hasattr(manager, "window") and hasattr(manager.window, "activateWindow"):
                manager.window.activateWindow()  # Qt
            elif hasattr(manager, "window") and hasattr(manager.window, "focus_force"):
                manager.window.focus_force()  # Tk
        except Exception:  # focus is a convenience; never fail the demo over it
            pass
        if self.fullscreen:
            manager.full_screen_toggle()
        self.fig.canvas.draw_idle()

    def _draw(self) -> None:
        step = self.steps[self.index]
        seg = SEGMENTS_BY_ID[step.segment]
        seg_steps = [i for i, s in enumerate(self.steps) if s.segment == seg.id]
        position = f"{seg.name}  \u00b7  {seg_steps.index(self.index) + 1} of {len(seg_steps)}"
        if self.playing:
            position = "\u25b6 playing  \u00b7  " + position
        ctx = RenderContext(self.session, position, seg.recap if self.recap else None)
        render_step(self.fig, step, ctx)
        self.fig.canvas.draw_idle()
        notes.print_step(self.steps, self.index, recap=self.recap)

    # --- Navigation ------------------------------------------------------------------------

    def _is_learning(self, index: int) -> bool:
        return self.steps[index].scene.kind == "learning"

    def next(self) -> None:
        if self.recap:
            self.recap = False
        elif self.index < len(self.steps) - 1:
            self.index += 1
        self._draw()

    def back(self) -> None:
        if self.recap:
            self.recap = False
            self.index = max(0, self.index - 1)
        elif self.index > 0:
            self.index -= 1
        self._stop()
        self._draw()

    def jump(self, number: int) -> None:
        seg = next(s for s in SEGMENTS if s.number == number)
        self.index = first_step_of(self.steps, seg.id)
        self.recap = bool(seg.recap)
        self._stop()
        self._draw()

    def toggle_play(self) -> None:
        if not self._is_learning(self.index) or self.recap:
            return
        if self.playing:
            self._stop()
        else:
            self.playing = True
            self.timer.start()
        self._draw()

    def end(self) -> None:
        if not self._is_learning(self.index) or self.recap:
            return
        while self.index + 1 < len(self.steps) and self._is_learning(self.index + 1):
            self.index += 1
        self._stop()
        self._draw()

    def _stop(self) -> None:
        if self.playing:
            self.playing = False
            self.timer.stop()

    def _on_tick(self) -> None:
        if self.playing and self.index + 1 < len(self.steps) and self._is_learning(self.index + 1):
            self.index += 1
            if not (self.index + 1 < len(self.steps) and self._is_learning(self.index + 1)):
                self._stop()  # reached the final round
            self._draw()
        else:
            self._stop()
            self._draw()

    def _on_click(self, event) -> None:
        """Left-click = next step, right-click = previous step (also gives the window focus)."""
        if event.button == 1:
            self._stop()
            self.next()
        elif event.button == 3:
            self.back()

    def _on_key(self, event) -> None:
        key = (event.key or "").lower()
        if key in NEXT_KEYS:
            self._stop()
            self.next()
        elif key in BACK_KEYS:
            self.back()
        elif key in {str(s.number) for s in SEGMENTS}:
            self.jump(int(key))
        elif key == "p":
            self.toggle_play()
        elif key == "e":
            self.end()
        elif key == "f":
            self.fig.canvas.manager.full_screen_toggle()
        elif key in {"q", "escape"}:
            self._stop()
            plt.close(self.fig)
        elif key not in {"shift", "control", "alt", "cmd", "super", ""}:
            print(f"(key {key!r} is not used by the demo)")
