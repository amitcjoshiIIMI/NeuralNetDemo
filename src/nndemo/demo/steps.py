"""The demo's content: six segments, each a list of steps (one screen each).

Every step has a short title and a few short phrases for the projector, and full plain-language
notes that only the presenter sees (printed in the terminal). What each step draws is described
by its ``Scene``; ``nndemo.demo.render`` turns scenes into pictures.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from nndemo import config
from nndemo.core.network import neuron_output
from nndemo.core.training import LearningSession

MAX_PHRASE_WORDS = 12

#: The seven parts named in the Parts segment, in teaching order.
PARTS = ["input_layer", "neuron", "hidden_layer", "output_layer", "weight", "bias", "activation"]


@dataclass(frozen=True)
class Segment:
    """One part of the demo.

    Attributes:
        number: 1 to 6, also the key that jumps to it.
        id: Short name used on the command line (``--start``).
        name: Display name.
        minutes: Time budget for this segment.
        recap: Shown when the presenter jumps straight here; empty for the intro.
    """

    number: int
    id: str
    name: str
    minutes: float
    recap: list[str]


SEGMENTS = [
    Segment(1, "intro", "Introduction", 0.5, []),
    Segment(2, "parts", "The parts", 2.0, [
        "A neural network turns input numbers into an answer.",
    ]),
    Segment(3, "math", "The math", 2.0, [
        "Neurons sit in layers: input, hidden, output.",
        "Weights say how much one neuron listens to another.",
    ]),
    Segment(4, "build", "Building and learning", 3.0, [
        "A neuron: multiply, add, add the bias, then the dimmer switch.",
        "The dimmer switch (sigmoid) turns any number into 0 to 1.",
    ]),
    Segment(5, "deep", "Going deep", 2.0, [
        "Layers connect: each layer's outputs feed the next layer.",
        "Learning nudges the weights until the answers get better.",
    ]),
    Segment(6, "summary", "Summary", 0.5, [
        "We covered the parts, the math, building, learning and depth.",
    ]),
]
SEGMENTS_BY_ID = {s.id: s for s in SEGMENTS}


@dataclass(frozen=True)
class Scene:
    """What to draw. ``kind`` is one of: ``text``, ``network``, ``neuron_math``,
    ``sigmoid_curve``, ``straight_line``, ``dataset``, ``learning``, ``comparison``.
    ``params`` holds the settings that kind needs."""

    kind: str
    params: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Step:
    """One screen of the presentation."""

    segment: str
    title: str
    on_screen: list[str]
    notes: str
    scene: Scene


def _fmt(x: float) -> str:
    """Two decimal places, with a real minus sign for negative numbers."""
    return f"{x:.2f}".replace("-", "\u2212")


# --- Segment builders ----------------------------------------------------------------------


def _intro() -> list[Step]:
    return [
        Step(
            "intro",
            "How a Neural Network Works",
            [
                "A 10-minute tour, in four parts:",
                "1  The parts    2  The math",
                "3  Building and learning    4  Going deep",
            ],
            "Welcome. In about ten minutes we'll take apart a small neural network, see the "
            "simple arithmetic inside it, build one up piece by piece, watch it learn, and find "
            "out what makes a network 'deep'. No calculus and no programming needed: if you can "
            "multiply and add, you can follow everything.",
            Scene("text", {"big": True}),
        )
    ]


def _parts() -> list[Step]:
    text = {
        "input_layer": (
            "The input layer",
            ["Where the numbers come in.", "No calculating happens here."],
            "The input layer just holds the numbers we give the network. In our example each "
            "room is described by two numbers: its temperature and its humidity.",
        ),
        "neuron": (
            "A neuron",
            ["A tiny calculator.", "It combines its inputs into one number."],
            "A neuron takes in several numbers and combines them into a single number. It is "
            "the basic building block: everything else is neurons wired together.",
        ),
        "hidden_layer": (
            "The hidden layer",
            ["Neurons between the input and the output.", "They pick out useful patterns."],
            "A hidden layer is a group of neurons that sit between the input and the output. "
            "They're 'hidden' only because we never see their numbers directly; they find "
            "patterns that help the output decide.",
        ),
        "output_layer": (
            "The output layer",
            ["The network's answer.", "Here: how sure it is the room is comfortable."],
            "The output layer gives the network's answer. Ours has one neuron that says how "
            "sure the network is that a room is comfortable, from 0 (no) to 1 (yes).",
        ),
        "weight": (
            "A weight",
            ["How much one neuron listens to another.", "Every connection line has one."],
            "Every connection has a weight: a number saying how much the receiving neuron "
            "listens to the sending one. Big means listen closely, near zero means ignore, and "
            "negative means 'do the opposite'.",
        ),
        "bias": (
            "The bias",
            ["A neuron's own nudge, up or down.", "Every neuron has one."],
            "Each neuron also has a bias: its own number that it adds on, nudging its result up "
            "or down. It sets how easily that neuron 'switches on'.",
        ),
        "activation": (
            "The activation function",
            ["A dimmer switch on each neuron.", "It decides how strongly the neuron fires."],
            "Finally, each neuron passes its total through an activation function, like a "
            "dimmer switch. Low totals give a dim output near 0, high totals a bright output "
            "near 1.",
        ),
    }
    steps = [
        Step(
            "parts",
            "Meet a small neural network",
            ["2 inputs  \u2192  4 hidden neurons  \u2192  1 output", "Each line is a connection."],
            "This is the network we'll use all the way through. Numbers come in on the left, "
            "flow along the lines, and an answer comes out on the right. Let's name each part.",
            Scene("network", {"sizes": [2, 4, 1]}),
        )
    ]
    for part in PARTS:
        title, phrases, notes = text[part]
        steps.append(
            Step("parts", title, phrases, notes,
                 Scene("network", {"sizes": [2, 4, 1], "highlight": part}))
        )
    return steps


def _math() -> list[Step]:
    x, w, b = config.WORKED_INPUTS, config.WORKED_WEIGHTS, config.WORKED_BIAS
    r = neuron_output(x, w, b)
    p1, p2 = r["products"]
    s, z, out = r["weighted_sum"], r["with_bias"], r["output"]
    base = {"x": x, "w": w, "b": b}
    return [
        Step(
            "math",
            "One neuron is a weighted vote",
            ["Each input is a voter.", "Each weight is how loudly that voter speaks."],
            "Let's zoom in on one neuron with two inputs. Think of it as a vote: each input is a "
            "voter, and its weight says how loudly that voter speaks. A negative weight is a "
            f"voter arguing against. Our inputs are {x[0]} and {x[1]}, with weights {w[0]} and "
            f"{w[1]}, and a bias of {b}.",
            Scene("neuron_math", {**base, "stage": 0}),
        ),
        Step(
            "math",
            "Step 1: Multiply",
            ["How loud is each voter?", "Each input \u00d7 its weight."],
            f"First, multiply each input by its weight. {x[0]} times {w[0]} is {_fmt(p1)}, and "
            f"{x[1]} times {w[1]} is {_fmt(p2)}. The second voter speaks against.",
            Scene("neuron_math", {**base, "stage": 1}),
        ),
        Step(
            "math",
            "Step 2: Add up the votes",
            ["Count the votes.", "Add the results together."],
            f"Next, add the results: {_fmt(p1)} plus {_fmt(p2)} gives {_fmt(s)}. That's the "
            "neuron's total vote.",
            Scene("neuron_math", {**base, "stage": 2}),
        ),
        Step(
            "math",
            "Step 3: Add the bias",
            ["The neuron's own nudge.", "Add the bias to the total."],
            f"Then add the bias, the neuron's own nudge: {_fmt(s)} plus {b} gives {_fmt(z)}. "
            "Notice we've only used multiplication and addition so far.",
            Scene("neuron_math", {**base, "stage": 3}),
        ),
        Step(
            "math",
            "Step 4: The dimmer switch",
            ["Turn any total into a number from 0 to 1.", "Read the answer off the curve."],
            f"Last, the dimmer switch. This curve, called the sigmoid, turns any total into a "
            f"number between 0 and 1. We don't calculate it; we read it off. Find {_fmt(z)} "
            f"along the bottom, go up to the curve, and read across: about {_fmt(out)}. That's "
            "the neuron's output.",
            Scene("sigmoid_curve", {"z": z, "output": out}),
        ),
        Step(
            "math",
            "Why the dimmer switch matters",
            [f"Without it: {_fmt(z)}.   With it: {_fmt(out)}.",
             "Without it, every layer just draws straight lines."],
            f"Without the dimmer switch the neuron would just output {_fmt(z)}. That might seem "
            "fine, but here's the catch. On the right is a preview of the task we'll teach the "
            "network later: 16 room readings, 8 comfortable (round dots, inside the comfort "
            "zone) and 8 uncomfortable (crosses), "
            "and the network must sort them. Without the dimmer switch, stacking any number of "
            "layers still only gives a straight-line rule, and as the dashed line shows, no "
            "straight line can separate the comfortable readings from the others. The "
            "bend in the curve is what lets networks learn curved, real-world patterns.",
            Scene("straight_line", {"z": z, "output": out}),
        ),
    ]


def _build(session: LearningSession) -> list[Step]:
    first, final = session.snapshots[0], session.final
    n_points = 16
    steps = [
        Step(
            "build",
            "Start with one neuron",
            ["Two inputs feed one neuron.", "It can only draw one straight dividing line."],
            "Let's build a network from scratch. We start with a single neuron that looks at our "
            "two inputs. On its own, it can only split the world with one straight line.",
            Scene("network", {"sizes": [2, 1], "new": "layer1"}),
        ),
        Step(
            "build",
            "Add neurons side by side: a layer",
            ["Four neurons look at the same inputs.", "Each one can spot something different."],
            "Now put four neurons side by side. They all look at the same two inputs, but each "
            "has its own weights, so each one notices something different. A group like this is "
            "a layer.",
            Scene("network", {"sizes": [2, 4], "new": "layer1"}),
        ),
        Step(
            "build",
            "Connect them to an output",
            ["The layer's results feed one output neuron.", "Now the four neurons are hidden."],
            "Finally, connect those four neurons to one output neuron. The four now form a "
            "hidden layer, and the output combines their opinions into one answer. That's a "
            "complete neural network: input layer, hidden layer, output layer.",
            Scene("network", {"sizes": [2, 4, 1], "new": "output"}),
        ),
        Step(
            "build",
            "The task: is this room comfortable?",
            ["Each dot is a room reading: temperature and humidity.",
             "People labeled each one comfortable or uncomfortable.",
             "Too hot or too cold are both uncomfortable."],
            "Here's a real job for our network: the dots you saw earlier on the dimmer-switch "
            "slide. Imagine a smart thermostat. It reads a room's temperature and humidity and "
            "has to decide: will people feel comfortable, or should it switch on the heating, "
            "cooling or dehumidifier? Each dot is one reading, temperature across and humidity "
            "up, and people have labeled each one. The 8 round dots in the middle were "
            "comfortable: roughly 18 to 24 degrees and 35 to 65 percent humidity. The 8 crosses "
            "were not: too hot, too cold, too humid or too dry. Notice the uncomfortable rooms "
            "lie on every side, so no single straight line can separate them. That's why the "
            "network needs its hidden layer. One detail: networks work best when inputs are a "
            "similar size, so we rescale each reading to a number from 0 to 1 before it goes in.",
            Scene("dataset", {}),
        ),
        Step(
            "build",
            "Send a room reading through the network",
            ["Numbers flow from left to right, layer by layer.",
             "Every neuron does the same four steps."],
            "Let's send one reading through: 24 degrees and 50 percent humidity, rescaled to two "
            "numbers between 0 and 1. They go in on the left, every hidden neuron does the same "
            "multiply, add, nudge and dimmer-switch steps we just did, and the output neuron "
            "does the same with their results. The output is how sure the network is that the "
            "room is comfortable. Right now the weights are random, so the answer is just a "
            "guess.",
            Scene("network", {"sizes": [2, 4, 1], "trace_round": 0, "point": 0}),
        ),
    ]
    for snap in session.snapshots:
        correct = round(snap.accuracy * n_points)
        if snap.round == 0:
            title = "Before learning: random weights"
            phrases = [f"{correct} of {n_points} correct: about as good as guessing.",
                       "Shading shows what the network currently thinks."]
            notes = (f"Before any learning, with random weights, the network gets {correct} of "
                     f"{n_points} right: no better than guessing. The shading shows where it "
                     "currently thinks the comfort zone is. Line thickness shows each weight's size.")
        else:
            title = f"Learning: round {snap.round} of {session.config.rounds}"
            phrases = [f"{correct} of {n_points} correct.",
                       "Guess, measure the error, nudge every weight."]
            notes = (f"Round {snap.round}: after {snap.updates} small nudges, it gets "
                     f"{correct} of {n_points} right.")
            if snap.round == 1:
                notes += (" Each round, the network guesses all 16 readings, measures how wrong it "
                          "was, and nudges every weight a tiny bit in the direction that "
                          "reduces the error. Watch the lines change thickness and the shaded "
                          "region reshape itself.")
            if snap.round == session.config.rounds:
                notes += (" The shaded region now wraps around the comfortable readings: the "
                          "network has found the comfort zone.")
        steps.append(Step("build", title, phrases, notes,
                          Scene("learning", {"round": snap.round})))
    steps.append(
        Step(
            "build",
            "What just happened?",
            ["Guess \u2192 measure the error \u2192 nudge the weights \u2192 repeat.",
             f"From {round(first.accuracy * n_points)} to {round(final.accuracy * n_points)} "
             f"of {n_points} correct."],
            "That's all learning is. Guess, measure how wrong the guesses were, nudge every "
            "weight a little in the direction that makes the error smaller, and repeat many "
            f"times. After {final.updates} nudges it went from "
            f"{round(first.accuracy * n_points)} to {round(final.accuracy * n_points)} correct. "
            "Nobody told it the rule '18 to 24 degrees and 35 to 65 percent'; it found the "
            "comfort zone from labeled examples. That's the big idea behind real systems too.",
            Scene("text", {}),
        )
    )
    return steps


def _deep() -> list[Step]:
    return [
        Step(
            "deep",
            "One hidden layer: a shallow network",
            ["The network we just trained.", "One hidden layer = shallow."],
            "The network we just trained has one hidden layer. That makes it a shallow network. "
            "So when does a network become 'deep'?",
            Scene("network", {"sizes": [2, 4, 1], "depth_badge": True}),
        ),
        Step(
            "deep",
            "Add a second hidden layer: now it's deep",
            ["Two or more hidden layers = a deep neural network.",
             "That's all 'deep' means."],
            "Add a second hidden layer, and it becomes a deep neural network. That's the whole "
            "definition: two or more hidden layers. Deep doesn't mean mysterious, just more "
            "layers stacked up.",
            Scene("network", {"sizes": [2, 4, 4, 1], "depth_badge": True, "new": "last_hidden"}),
        ),
        Step(
            "deep",
            "A third hidden layer: deeper still",
            ["Each layer builds on the one before.", "Real networks can have dozens of layers."],
            "We can keep going: three hidden layers, or dozens in real systems. Each layer works "
            "with what the layer before it found.",
            Scene("network", {"sizes": [2, 4, 4, 4, 1], "depth_badge": True,
                              "new": "last_hidden"}),
        ),
        Step(
            "deep",
            "Why more layers help",
            ["Like recognizing a face:", "edges \u2192 shapes \u2192 parts \u2192 a face."],
            "Why stack layers? Think of how you might recognize a face in a photo. First you "
            "notice edges, then edges form shapes, shapes form parts like eyes and a nose, and "
            "parts form a face. In a deep network each layer can build on the simpler patterns "
            "found by the layer before it.",
            Scene("comparison", {"left": [2, 4, 1], "right": [2, 4, 4, 4, 1]}),
        ),
        Step(
            "deep",
            "Deeper isn't automatically better",
            ["More layers need more examples to learn from.", "They also take more computing."],
            "One caution: deeper isn't automatically better. More layers means more weights to "
            "learn, which needs more examples and more computing time. For our simple comfort "
            "task, one hidden layer was plenty.",
            Scene("text", {}),
        ),
    ]


def _summary() -> list[Step]:
    return [
        Step(
            "summary",
            "Summary",
            [
                "Parts: input, hidden and output layers; weights; bias; activation.",
                "A neuron: multiply, add, add the bias, dimmer switch.",
                "Learning: guess, measure the error, nudge the weights, repeat.",
                "Deep: two or more hidden layers.",
            ],
            "To sum up. A network is layers of neurons joined by weighted connections. Each "
            "neuron multiplies, adds, adds its bias, and applies the dimmer switch. Learning "
            "means repeatedly nudging the weights to reduce the error. And a network with two or "
            "more hidden layers is called deep. Questions?",
            Scene("text", {}),
        )
    ]


def build_steps(session: LearningSession) -> list[Step]:
    """All steps in presentation order. Numbers in the Build segment come from ``session``."""
    steps = _intro() + _parts() + _math() + _build(session) + _deep() + _summary()
    validate_steps(steps)
    return steps


def validate_steps(steps: list[Step]) -> None:
    """Check every step is presentable.

    Raises:
        ValueError: If a step has an empty title or notes, an unknown segment, or an on-screen
            phrase longer than ``MAX_PHRASE_WORDS`` words.
    """
    for i, step in enumerate(steps):
        where = f"step {i + 1} ({step.title!r})"
        if step.segment not in SEGMENTS_BY_ID:
            raise ValueError(f"{where}: unknown segment {step.segment!r}")
        if not step.title.strip():
            raise ValueError(f"{where}: empty title")
        if not step.notes.strip():
            raise ValueError(f"{where}: empty notes")
        for phrase in step.on_screen:
            if len(phrase.split()) > MAX_PHRASE_WORDS:
                raise ValueError(f"{where}: phrase over {MAX_PHRASE_WORDS} words: {phrase!r}")


def first_step_of(steps: list[Step], segment_id: str) -> int:
    """Index of the first step belonging to a segment."""
    for i, step in enumerate(steps):
        if step.segment == segment_id:
            return i
    raise ValueError(f"No steps in segment {segment_id!r}")
