# Feature Specification: Neural Network Introduction Demo

**Feature Branch**: `001-nn-intro-demo`

**Created**: 2026-12-26

**Status**: Draft

**Input**: User description: "I want to create a Neural Network Demonstration for undergraduate
students that shows 1. The different parts of a Neural Network (the Input Layer, the hidden
layers, the weights, the activation function, and so on) 2. The demo should explain the math in
layman's terms 3. How a network is built 4. Explain when the Network becomes a Deep Neural
Network. It can be a 10-minute demonstration."

## Change Requests

### CR-001 (2026-12-26): Explain "inside" and "outside" on the dimmer-switch screen

- **Source**: Presenter feedback after the first build.
- **Problem**: On "Why the dimmer switch matters" (Math segment) the dots appear for the first
  time, labeled only "inside" and "outside", with no circle drawn. The task they belong to is not
  explained until the Build segment, so viewers cannot tell what the dots are inside or outside
  of.
- **Change**: Wherever the dots appear, the two groups MUST be named in full ("inside the
  circle", "outside the circle") and the circle itself MUST be visible wherever it would not be
  confused with the network's own boundary. On the dimmer-switch screen the demo MUST briefly
  introduce the dots as a preview of the later task before using them to make the straight-line
  point.
- **Affects**: User Story 2 (acceptance scenario 4), FR-006a, FR-016; Scene kinds `straight_line`,
  `dataset` and `learning` in data-model.md; tasks T052 to T057.

### CR-002 (2026-12-26): Give the example task a realistic background

- **Source**: Presenter feedback: "inside or outside a circle" feels abstract.
- **Problem**: The learning task is presented as a geometry exercise, so students cannot connect
  it to anything a neural network would really be used for.
- **Change**: The dots MUST be presented as **room readings**: temperature (across) and
  humidity (up). Readings inside the circle are **comfortable** (the comfort zone); readings
  outside are **uncomfortable** (too hot, too cold, too humid or too dry). The demo MUST give
  this background once, in plain language, when the task is introduced, including where such a
  task appears in real life (for example a smart thermostat deciding whether to act), and MUST
  explain why a straight line cannot solve it (too hot and too cold are both uncomfortable).
  Plots MUST show real units (°C and % humidity). The underlying numbers, network and learning
  session are unchanged.
- **Affects**: User Stories 1 to 3 wording; FR-006a (group names); new FR-008a; Assumptions;
  research.md R2; data-model.md `Dataset`; tasks T058 to T065. Supersedes the group names in
  CR-001.

## Clarifications

### Session 2026-12-26

- Q: Should the demo show the network actually learning, or only describe it? → A: Show a short
  learning run where the weights change over a few rounds and accuracy visibly improves.
- Q: Is the demo presenter-led only, or must students run it on their own too? → A:
  Presenter-led only, shown on a projector.
- Q (CR-002): Which real-world story should the dots represent? → A: Room comfort: temperature
  and humidity readings, comfortable inside the comfort zone and uncomfortable outside it.

## User Scenarios & Testing *(mandatory)*

**Actors**:
- **Presenter**: the instructor running the demo for a class.
- **Student**: an undergraduate with no prior neural network knowledge and only school-level math.

The demo is organized as a sequence of short segments that together fit in about 10 minutes.

### User Story 1 - Meet the parts of a neural network (Priority: P1)

A student sees a picture of a small neural network and has each part pointed out and named:
input layer, neurons, hidden layer, output layer, weights (the connections), bias, and the
activation function. Each part gets a one-sentence, everyday-language description of its job
(for example, "a weight is how much one neuron listens to another").

**Why this priority**: Naming the parts is the foundation; nothing else in the demo makes sense
without it. On its own it is already a useful 3-minute mini-lesson.

**Independent Test**: Run only this segment for someone unfamiliar with neural networks, then
ask them to label each part on an unlabeled diagram of the same network.

**Acceptance Scenarios**:

1. **Given** the demo is at the "parts" segment, **When** the presenter advances through it,
   **Then** each of the seven parts (input layer, neuron, hidden layer, output layer, weight,
   bias, activation function) is highlighted on the diagram one at a time, with its name and a
   plain-language description.
2. **Given** a part is highlighted, **When** the student looks at the diagram, **Then** the
   highlighted part is visually distinct from all other parts.

---

### User Story 2 - Understand the math in plain language (Priority: P1)

A student follows one concrete number flowing through a single neuron: inputs are multiplied by
weights, added together with the bias, and passed through the activation function. Every step is
explained in everyday terms first (for example, "weighted vote", "a dimmer switch") and then
shown with small, real numbers the student can check by hand.

**Why this priority**: Explaining the math in layman's terms is an explicit goal of the request
and the part students most often find intimidating.

**Independent Test**: After this segment alone, a student can compute the output of a
two-input neuron by hand, given the inputs, weights, bias and activation rule.

**Acceptance Scenarios**:

1. **Given** a neuron with two inputs, **When** the presenter steps through the calculation,
   **Then** each step (multiply, add, add bias, apply activation) is shown separately with its
   intermediate number and a one-line everyday explanation.
2. **Given** the worked example, **When** a student redoes it on paper, **Then** they reach the
   same output the demo shows, using only multiplication and addition plus reading the
   activation rule.
3. **Given** the activation function step, **When** it is explained, **Then** the demo shows
   what the output would be with and without the activation, and says in one sentence why the
   activation matters.
4. **Given** the "why the dimmer switch matters" step shows dots for the first time, **When**
   a student looks at it, **Then** the screen shows the comfort zone, names the two groups
   "comfortable" and "uncomfortable", and says in one line that the dots are a preview of the
   task the network will learn later (CR-001, CR-002).

---

### User Story 3 - Watch a network being built step by step (Priority: P2)

A student watches a network grow from a single neuron into a full network: first one neuron,
then a layer of several neurons, then a hidden layer connected to an output layer. At each step
the demo shows what was added and how the parts connect, and a signal is shown flowing from
input to output through the finished network.

**Why this priority**: It connects the individual parts (Story 1) and the math (Story 2) into
the idea of a working system, but depends on those concepts being introduced first.

**Independent Test**: After this segment, a student can describe, in order, the steps to go
from one neuron to a network with one hidden layer.

**Acceptance Scenarios**:

1. **Given** the "building" segment, **When** the presenter advances, **Then** the network is
   assembled in at least three visible stages (single neuron → one layer → input, hidden and
   output layers connected), with each newly added piece labeled.
2. **Given** the assembled network, **When** an example input is fed in, **Then** the demo shows
   the values moving layer by layer to produce an output.
3. **Given** the finished network, **When** the presenter starts the learning step, **Then** the
   demo runs a short learning session in which the weights change over several rounds, and
   shows after each round both the changing weights and how many example answers the network
   gets right.
4. **Given** the learning session, **When** it finishes, **Then** the network gets visibly more
   answers right than before it started, and the demo explains in one or two plain-language
   sentences what happened ("after each guess, every weight is nudged in the direction that
   makes the error smaller").
5. **Given** the learning session, **When** it runs, **Then** it takes no more than about 2
   minutes, and the presenter can pause it or step through it one round at a time.
6. **Given** the task is introduced before the learning session, **When** the presenter shows
   it, **Then** the demo explains that each dot is a room reading (temperature and humidity)
   labeled comfortable or uncomfortable, names a real use (a smart thermostat), shows the axes
   in °C and % humidity, and explains why no straight line can separate the groups (CR-002).

---

### User Story 4 - See when a network becomes "deep" (Priority: P2)

A student sees hidden layers added one at a time to the network built in Story 3 and is told
the rule: a network with two or more hidden layers is called a deep neural network. The demo
compares a shallow network and a deep network side by side and explains in everyday terms why
extra layers help (each layer builds on the previous one, like recognizing edges, then shapes,
then objects).

**Why this priority**: Explaining "deep" is an explicit goal, but it builds on the network
assembled in Story 3.

**Independent Test**: After this segment, a student shown three network diagrams (zero, one
and three hidden layers) correctly picks which ones are deep and says why.

**Acceptance Scenarios**:

1. **Given** the network from Story 3, **When** the presenter adds hidden layers one at a time,
   **Then** the demo labels the network "shallow" while it has one hidden layer and "deep" as
   soon as it has two or more.
2. **Given** the side-by-side comparison, **When** it is shown, **Then** the demo states the
   definition of a deep network in one sentence and gives one everyday analogy for why more
   layers help.
3. **Given** the comparison, **When** it ends, **Then** the demo notes in one sentence that
   deeper is not automatically better (more layers need more data and computing effort).

---

### User Story 5 - Present it smoothly in 10 minutes (Priority: P3)

The presenter runs the whole demo in one session, moving between segments at their own pace,
and can go back to a previous step when a student asks a question.

**Why this priority**: It makes the demo usable in a real class, but the teaching content
(Stories 1 to 4) is what delivers the value.

**Independent Test**: A presenter who has not built the demo runs it end to end, unrehearsed,
within 10 minutes, including going back once to repeat a step.

**Acceptance Scenarios**:

1. **Given** the demo is open, **When** the presenter starts it, **Then** it opens on a title
   and a short overview of the four segments.
2. **Given** any step, **When** the presenter chooses to go forward or back, **Then** the demo
   moves exactly one step in that direction without restarting.
3. **Given** the full sequence, **When** it is run at a steady pace, **Then** it finishes in
   10 minutes or less.
4. **Given** the demo is presenter-led, **When** it is projected, **Then** the screen shows the
   diagram, numbers and short key phrases, while the longer explanations are in presenter notes
   that the presenter can read but the class does not see.

---

### Edge Cases

- A student asks to see a step again: the presenter can step back any number of times and the
  diagram and numbers return to exactly what they showed before.
- The presenter jumps ahead to a later segment: earlier concepts it depends on are briefly
  recapped so the segment still makes sense.
- The demo is shown on a low-resolution projector or viewed from the back of a room: labels and
  numbers remain readable, and highlighting does not rely on color alone.
- The same demo is run twice: it shows exactly the same numbers and results both times,
  including every round of the learning session.
- The learning session runs long or the class runs short on time: the presenter can skip to the
  end of the session and see the final, trained result straight away.
- A network with many neurons would clutter the diagram: the demo keeps networks small enough
  (no more than about 6 neurons in any layer) that every connection stays visible.

## Requirements *(mandatory)*

### Functional Requirements

**Content: parts of a network**
- **FR-001**: The demo MUST name and visually identify the input layer, neurons, hidden
  layer(s), output layer, weights, bias and activation function.
- **FR-002**: Each part MUST have a plain-language description of at most two sentences that
  uses no unexplained technical terms.

**Content: math in plain language**
- **FR-003**: The demo MUST walk through one complete neuron calculation (weighted sum, bias,
  activation) with small concrete numbers, showing every intermediate value.
- **FR-004**: Every mathematical step MUST be introduced first with an everyday analogy and only
  then with numbers or a formula.
- **FR-005**: The math shown MUST be limited to multiplication, addition and reading the
  activation rule; any formula shown MUST be accompanied by its plain-language meaning.
- **FR-006**: The demo MUST show at least one activation function and explain why networks need
  one, by comparing the result with and without it.
- **FR-006a**: Every screen that shows the example dots MUST name the two groups in words
  ("comfortable", "uncomfortable"), not by color or marker alone. Screens that show the dots
  without the network's learned boundary MUST also draw the comfort zone. The first screen to
  show the dots MUST introduce them in one line as the task the network will learn later
  (CR-001; group names updated by CR-002).

**Content: building a network**
- **FR-007**: The demo MUST show a network being assembled in at least three stages, from a
  single neuron to a network with input, hidden and output layers.
- **FR-008**: The demo MUST show an example input flowing through the assembled network, layer
  by layer, to an output.
- **FR-008a**: When the learning task is introduced, the demo MUST explain in plain language
  that each dot is a room reading (temperature and humidity), that people labeled each reading
  comfortable or uncomfortable, where a task like this is used in real life, and why no single
  straight line can separate the groups. Every plot of the dots MUST label its axes with real
  units (°C, % humidity) (CR-002).
- **FR-009**: The demo MUST include a short learning session in which the weights change over
  several rounds and the number of correct answers visibly improves, with the change in weights
  and correct answers shown after each round.
- **FR-009a**: The learning session MUST take no more than about 2 minutes, MUST be pausable and
  steppable one round at a time, and MUST be explained in plain language without calculus.

**Content: deep networks**
- **FR-010**: The demo MUST state that a network with two or more hidden layers is a deep
  neural network, and show the switch from "shallow" to "deep" as layers are added.
- **FR-011**: The demo MUST give at least one everyday analogy for why more layers help, and
  note that more layers also need more data and computing effort.

**Delivery**
- **FR-012**: The demo MUST be organized into an introduction, four segments matching Stories 1
  to 4, and a closing summary that recaps the key terms.
- **FR-013**: The presenter MUST be able to step forward and backward one step at a time.
- **FR-014**: The full demo MUST be presentable in 10 minutes or less at a steady pace.
- **FR-015**: The demo MUST produce identical numbers and visuals every time it is run.
- **FR-016**: Text and numbers MUST be readable on a classroom projector, and highlighted parts
  MUST be distinguishable without relying on color alone.
- **FR-017**: The demo MUST be designed for presenter-led delivery on a projector: the screen
  shows visuals and key phrases, and the full explanations are provided as presenter notes.
  Running it self-paced by students is out of scope.

### Key Entities

- **Network**: the whole model being demonstrated; made of an ordered list of layers.
- **Layer**: a group of neurons at the same stage (input, hidden or output).
- **Neuron**: a unit that combines its inputs using weights and a bias, then applies an
  activation function to produce one output.
- **Weight**: a number on a connection between two neurons saying how strongly one influences
  the other.
- **Bias**: a number added inside a neuron that shifts its output up or down.
- **Activation function**: the rule a neuron applies to its combined input to decide its output.
- **Room reading**: one example: a temperature and a humidity, labeled comfortable or
  uncomfortable. Shown as a dot.
- **Demo step**: one screen-sized unit of the presentation, belonging to one segment, that the
  presenter moves between.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: A presenter runs the complete demo, start to finish, in 10 minutes or less.
- **SC-002**: After the demo, at least 80% of students correctly label at least 6 of the 7 parts
  on an unlabeled network diagram.
- **SC-003**: After the demo, at least 75% of students correctly compute a two-input neuron's
  output by hand from given numbers.
- **SC-004**: After the demo, at least 80% of students correctly identify which of three shown
  networks are "deep" and give the reason (two or more hidden layers).
- **SC-005**: At least 80% of students rate the math explanation as "easy" or "fairly easy" to
  follow in a short post-demo survey.
- **SC-006**: A presenter who did not build the demo can run it without help after reading its
  instructions for no more than 5 minutes.
- **SC-007**: In the learning session, the network answers at least 90% of the example cases
  correctly by the end, up from at or near chance at the start (no more than 60% correct, which
  allows for the luck of a random start on 16 cases).

## Assumptions

- Students are undergraduates of any major, with school-level algebra but no prior knowledge of
  neural networks, calculus or programming.
- The demo runs on the presenter's own computer and is projected for the class; no internet
  connection is required during the session.
- The example task is a small, relatable problem: deciding from a room's temperature and
  humidity whether it feels comfortable (CR-002). The 16 readings are illustrative, not measured
  data; the comfort zone is roughly 18 to 24 °C and 35 to 65% humidity. The network works on the
  readings rescaled to 0 to 1, which the demo mentions in one sentence.
- One activation function is explained in depth; others may be mentioned by name only.
- The learning session is shown, but its detailed math (gradients, calculus, backpropagation
  formulas) is out of scope for the 10-minute version; it is explained only in plain language.
- A rough time budget: introduction 0.5 min, parts 2 min, math 2 min, building and learning
  3 min, deep networks 2 min, summary 0.5 min.
- Following the project constitution, the network math is computed by the project's own code
  rather than a ready-made machine learning library, and every run uses fixed settings so the
  numbers shown are always the same.
- Student comprehension (SC-002 to SC-005) is measured by the presenter with a short quiz and
  survey after the demo; building that quiz is not part of this feature.
