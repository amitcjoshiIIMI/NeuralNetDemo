---

description: "Task list for the Neural Network Introduction Demo"
---

# Tasks: Neural Network Introduction Demo

**Input**: [Design documents](./)

**Prerequisites**: plan.md (required), spec.md (required for user stories), research.md, data-model.md, contracts/

**Tests**: The spec does not ask for test-first, but the constitution (Development Workflow)
requires pytest tests for core math, including a numerical gradient check per layer and loss.
Those tests are included next to the code they cover; they may be written before or after it.
Presentation code (`src/nndemo/demo/`) is exempt and has no test tasks.

**Organization**: Tasks are grouped by user story to enable independent implementation and testing of each story.

## Format: `[ID] [P?] [Story] Description`

- **[P]**: Can run in parallel (different files, no dependencies)
- **[Story]**: Which user story this task belongs to (e.g., US1, US2, US3)
- Include exact file paths in descriptions

## Path Conventions

Single project: `src/nndemo/` and `tests/unit/` at the repository root (see plan.md).

Several stories add to the same files (`src/nndemo/demo/steps.py`, `src/nndemo/demo/render.py`),
so tasks touching those files are not marked [P] across stories.

---

## Phase 1: Setup (Shared Infrastructure)

**Purpose**: Project initialization and basic structure

- [X] T001 Create `pyproject.toml` for package `nndemo` with a `src/` layout, `requires-python = ">=3.12"`, runtime dependencies `numpy` and `matplotlib`, dev dependency group with `pytest`, console script `nndemo = "nndemo.cli:main"`, and pytest `testpaths = ["tests"]` (research.md R8)
- [X] T002 Create `.python-version` containing `3.12` and run `uv lock` to generate `uv.lock` at the repository root (research.md R8)
- [X] T003 [P] Add `runs/` and `presenter-notes.md` to `.gitignore` at the repository root (research.md R7)
- [X] T004 [P] Create empty package files `src/nndemo/__init__.py`, `src/nndemo/core/__init__.py`, `src/nndemo/demo/__init__.py` and the `tests/unit/` folder per plan.md Project Structure
- [X] T005 Run `uv sync` and confirm `uv run python -c "import numpy, matplotlib"` succeeds

---

## Phase 2: Foundational (Blocking Prerequisites)

**Purpose**: Core math for a forward pass, the step/scene model, a network diagram renderer and a
window with basic forward/back navigation. Every story builds on these.

**⚠️ CRITICAL**: No user story work can begin until this phase is complete

- [X] T006 [P] Implement `sigmoid` (numerically stable) and `sigmoid_derivative` in `src/nndemo/core/activations.py`, with a module docstring explaining sigmoid as "a dimmer switch" and function docstrings giving shapes (contracts/core-api.md; constitution Principle I)
- [X] T007 [P] Implement `DenseLayer` (constructor and `forward` only) and `Network` (`__init__`, `init(layer_sizes, rng)`, `forward`, `forward_trace`, `hidden_layer_count`, `is_deep`) in `src/nndemo/core/network.py`; validate shapes and size limits per data-model.md `DenseLayer.W`, `DenseLayer.b`, `DenseLayer.activation`; enforce layer agreement and compute `is_deep` per data-model.md `Network.is_deep`; raise `ValueError` as specified in contracts/core-api.md
- [X] T008 [P] Create `src/nndemo/config.py` holding all demo settings in one place: seed, layer sizes `[2, 4, 1]`, learning rate, rounds and updates per round per data-model.md `TrainingConfig.seed`, `TrainingConfig.layer_sizes`, `TrainingConfig.learning_rate`, `TrainingConfig.rounds`, `TrainingConfig.updates_per_round`; plus display settings (16:9 figure, 18 pt minimum label size, 28 pt titles, colorblind-safe palette) per research.md R9
- [X] T009 [P] Write `tests/unit/test_activations.py`: sigmoid values at 0 and ±large inputs, no overflow warnings, and `sigmoid_derivative` matching a finite difference
- [X] T010 Write `tests/unit/test_network.py`: forward output shapes, `ValueError` on mismatched sizes and on more than 6 neurons in a layer, `hidden_layer_count`, `is_deep` false for 0 and 1 hidden layers and true for 2 and 3, and `Network.init` giving identical weights for the same seed (depends on T007)
- [X] T011 Define `Segment`, `Step` and `Scene` dataclasses and the ordered segment list (`intro`, `parts`, `math`, `build`, `deep`, `summary`) with time budgets in `src/nndemo/demo/steps.py`, per data-model.md `Segment` (number, id, time budget, `recap`), `Step.segment`, `Step.title`, `Step.on_screen`, `Step.notes`, `Step.scene`, and `Scene` kinds; add a `validate_steps()` function that rejects empty `Step.title` or `Step.notes` and `Step.on_screen` phrases over 12 words; leave each segment's step list empty for later stories
- [X] T012 Implement the base renderer in `src/nndemo/demo/render.py`: figure layout (title area, main drawing area, on-screen phrases), a `draw_network(ax, layer_sizes, highlight=None, values=None, labels=True)` function that draws neurons as circles in columns with every connection visible, and a highlight style that uses a thick outline plus a text label, not color alone (research.md R9; FR-016); plus a `draw_text_scene` for the `text` Scene kind
- [X] T013 Implement the presenter window in `src/nndemo/demo/app.py`: opens a Matplotlib figure, renders the current step from its own data only, and handles Right arrow, Space and Page Down (next), Left arrow and Page Up (back), `f` (full screen) and `q` or Escape (quit) per contracts/presenter-cli.md and data-model.md "State transitions: presenter navigation" (`next`, `back`)
- [X] T014 [P] Implement terminal notes output in `src/nndemo/demo/notes.py`: on each step change, print the header line, title and full notes in the format given in contracts/presenter-cli.md "Terminal output"
- [X] T015 Implement `src/nndemo/cli.py` (`main()` parsing `--windowed`; other options added in later stories) and `src/nndemo/__main__.py`; exit code 2 with a message on stderr for invalid options per contracts/presenter-cli.md
- [X] T016 Add a placeholder title step to the `intro` segment in `src/nndemo/demo/steps.py` and confirm `uv run nndemo --windowed` opens it and quits on `q`

**Checkpoint**: `uv run pytest` passes; the demo window opens, navigates and quits. User stories can now begin.

---

## Phase 3: User Story 1 - Meet the parts of a neural network (Priority: P1) 🎯 MVP

**Goal**: A segment that highlights the seven parts of a small network one at a time, each with
a name and a plain-language description (FR-001, FR-002).

**Independent Test**: Run `uv run nndemo --windowed`, step through the Parts segment, and check
that all seven parts are highlighted in turn with a name and a description of at most two
sentences; then show a viewer an unlabeled diagram and ask them to label it.

### Implementation for User Story 1

- [X] T017 [US1] Extend `draw_network` in `src/nndemo/demo/render.py` to highlight each of the seven parts named in data-model.md `Scene` (`network` kind, `highlight`): input layer, a single neuron, hidden layer, output layer, a weight (one connection), the bias (drawn as a small labeled input to a neuron) and the activation function (drawn as a symbol inside a neuron)
- [X] T018 [US1] Add the `parts` segment to `src/nndemo/demo/steps.py`: one overview step, then seven steps, one per part, on the 2-4-1 network; each step's `on_screen` holds the part name and a short phrase, and `notes` holds the description of at most two sentences with no unexplained terms (FR-002), cited by data-model.md `Step.on_screen` and `Step.notes`; set the segment `recap` per data-model.md `Segment` recap
- [X] T019 [US1] Run `validate_steps()` for the Parts segment, then check by eye in `uv run nndemo --windowed` that each highlight is visible when the screen is viewed in grayscale (FR-016)

**Checkpoint**: The Parts segment works on its own: a 3-minute mini-lesson.

---

## Phase 4: User Story 2 - Understand the math in plain language (Priority: P1)

**Goal**: A segment that walks one neuron's calculation step by step with small numbers, reads
the sigmoid from a curve, and compares the result with and without activation (FR-003 to FR-006).

**Independent Test**: After the Math segment alone, a viewer computes the same output on paper
from the numbers shown; `uv run pytest tests/unit/test_network.py` confirms the demo's numbers
match a hand calculation.

### Implementation for User Story 2

- [X] T020 [US2] Implement `neuron_output(x, w, b)` in `src/nndemo/core/network.py`, returning `products`, `weighted_sum`, `with_bias` and `output` per contracts/core-api.md, with a docstring that explains each step in plain language
- [X] T021 [US2] Choose the worked-example numbers (two inputs and two weights with one decimal place, one bias) and store them in `src/nndemo/config.py`; add a test in `tests/unit/test_network.py` that `neuron_output` on those numbers matches values written out by hand in the test (research.md R4)
- [X] T022 [US2] Add the `neuron_math` Scene renderer to `src/nndemo/demo/render.py`: one neuron with its inputs, weights and bias, showing the intermediate value for the current `stage` 1–4 and the result `with_activation` on or off (data-model.md `Scene`, `neuron_math` kind)
- [X] T023 [US2] Add the `sigmoid_curve` Scene renderer to `src/nndemo/demo/render.py`: the sigmoid graph with the worked example's value marked and a small lookup table of rounded values (research.md R4)
- [X] T024 [US2] Add the `math` segment to `src/nndemo/demo/steps.py`: an analogy step ("weighted vote"), four stage steps (multiply, add, add bias, apply activation) each giving the everyday explanation before the numbers (FR-004), a sigmoid-curve step, and a with/without-activation step whose notes say that without activations stacked layers collapse to a single straight-line rule (research.md R5); set the segment `recap` per data-model.md `Segment` recap
- [X] T025 [US2] Run `uv run pytest` and `validate_steps()`, then check the Math segment in `uv run nndemo --windowed`

**Checkpoint**: Parts and Math segments both work on their own.

---

## Phase 5: User Story 3 - Watch a network being built step by step (Priority: P2)

**Goal**: A segment that grows a network from one neuron to a 2-4-1 network, shows values
flowing through it, then plays a 10-round learning session where accuracy rises to at least
90% (FR-007 to FR-009a, SC-007).

**Independent Test**: `uv run pytest` passes the gradient and training tests; in
`uv run nndemo --windowed` the Build segment shows three build stages, a forward pass, and 10
learning rounds that can be stepped, played, paused and skipped to the end.

### Core math for User Story 3

- [X] T026 [P] [US3] Implement `ring_dataset()` in `src/nndemo/core/data.py`: 8 inner-ring and 8 outer-ring points generated by a fixed formula per data-model.md `Dataset.X` and `Dataset.y` and research.md R2
- [X] T027 [P] [US3] Implement `binary_cross_entropy` (with clipping) and `binary_cross_entropy_grad` in `src/nndemo/core/losses.py`, with a plain-language docstring ("how wrong the guesses are") and shapes per contracts/core-api.md
- [X] T028 [US3] Implement `DenseLayer.backward` in `src/nndemo/core/network.py`, storing `dW` and `db` and returning the gradient for the previous layer, with comments explaining each line of the chain rule in plain language (constitution Principle I; contracts/core-api.md)
- [X] T029 [US3] Write `tests/unit/test_gradients.py`: numerical (finite difference) gradient checks for `DenseLayer.backward` and for `binary_cross_entropy_grad`, each within `1e-6` relative error (contracts/core-api.md "Guarantees checked by tests")
- [X] T030 [US3] Implement `TrainingConfig`, `TrainingSnapshot`, `LearningSession`, `accuracy` and `run_learning_session(config)` in `src/nndemo/core/training.py`: plain gradient descent, a snapshot before learning and after each round, per data-model.md `TrainingConfig` (all fields, defaults read from `src/nndemo/config.py`), `TrainingSnapshot.round`, `TrainingSnapshot.updates`, `TrainingSnapshot.weights`, `TrainingSnapshot.loss`, `TrainingSnapshot.accuracy`, and `LearningSession.config`, `LearningSession.snapshots`, `LearningSession.epoch_history` (record loss and accuracy after every update)
- [X] T031 [US3] Write `tests/unit/test_training.py`: the default config gives 11 snapshots, round 0 accuracy ≤ 0.6 and final accuracy ≥ 0.9 per data-model.md `LearningSession.snapshots` validation, `LearningSession.epoch_history` has exactly rounds × updates per round entries (500 with the defaults) and its last entry's loss and accuracy equal the final snapshot's, and two runs give identical snapshots and epoch histories; if the test fails, pick a different `TrainingConfig.seed` in `src/nndemo/config.py` until it passes and note the chosen seed in that file
- [X] T032 [US3] Implement `write_run_record(session, runs_dir)` in `src/nndemo/runs.py`, writing `runs/<YYYYMMDD-HHMMSS>-learning-session.json` with data-model.md `RunRecord` fields (`created_at`, `git_commit` or `"unknown"` when git is unavailable, `config`, `rounds`, `epochs` from data-model.md `LearningSession.epoch_history`, `final`) (constitution Principle V: per-epoch metrics) (depends on T030)

### Presentation for User Story 3

- [X] T033 [US3] Add a `values` option to `draw_network` in `src/nndemo/demo/render.py` that prints numbers on neurons, used to show an example input moving layer by layer using `Network.forward_trace` (FR-008)
- [X] T034 [US3] Add the `learning` Scene renderer to `src/nndemo/demo/render.py`: the network diagram with connection thickness showing weight size, the 16 dataset points with the network's current inside/outside regions shaded, and a readout of round number and "N of 16 correct" for a given data-model.md `TrainingSnapshot.round`
- [X] T035 [US3] Add the `build` segment to `src/nndemo/demo/steps.py`: three build steps (one neuron, one layer, input-hidden-output connected) labeling each new piece (FR-007), a forward-pass step, an introduction to the learning task, 11 learning steps (one per snapshot; data-model.md says each round is its own step), and a closing step explaining learning in one or two sentences without calculus; set the segment `recap`
- [X] T036 [US3] Add play/pause (`p`, a round about every 10 seconds) and jump-to-final-round (`e`) to `src/nndemo/demo/app.py`, active only on learning steps, per contracts/presenter-cli.md and data-model.md "State transitions" (`play/pause`, `end`)
- [X] T037 [US3] In `src/nndemo/cli.py`, compute the learning session at start-up, write the run record unless `--no-record` is given, and print the record path and final accuracy to the terminal (contracts/presenter-cli.md)
- [X] T038 [US3] Run `uv run pytest` and `validate_steps()`, then check the Build segment in `uv run nndemo --windowed`, including stepping back through the learning rounds; time a spoken run-through of the Build segment alone and confirm it fits its 3-minute budget (spec time budget; data-model.md `Segment` time budget); if it runs over, lower the auto-play interval in `src/nndemo/demo/app.py` from about 10 s to about 8 s per round, and trim the build-step notes

**Checkpoint**: Parts, Math and Build segments work, including a learning session that replays identically.

---

## Phase 6: User Story 4 - See when a network becomes "deep" (Priority: P2)

**Goal**: A segment that adds hidden layers one at a time, switches the label from "shallow" to
"deep" at two hidden layers, and compares shallow and deep side by side (FR-010, FR-011).

**Independent Test**: In `uv run nndemo --windowed --start deep` (or by pressing `5`), the label
changes to "deep" exactly when the second hidden layer appears, and the comparison step states
the definition, an analogy and the cost of extra layers.

### Implementation for User Story 4

- [X] T039 [US4] Add the `comparison` Scene renderer to `src/nndemo/demo/render.py`: two network diagrams side by side, each labeled "shallow" or "deep" using `Network.is_deep` (data-model.md `Network.is_deep`), with at most 6 neurons per layer (data-model.md `DenseLayer.b`)
- [X] T040 [US4] Add the `deep` segment to `src/nndemo/demo/steps.py`: steps showing networks with 1, 2 and 3 hidden layers, each labeled from `Network.is_deep`; a side-by-side comparison step with the one-sentence definition and the edges → shapes → objects analogy; and a step noting that more layers need more data and computing effort (FR-011); set the segment `recap`
- [X] T041 [US4] Run `validate_steps()` and check the Deep segment in `uv run nndemo --windowed`

**Checkpoint**: All four teaching segments work.

---

## Phase 7: User Story 5 - Present it smoothly in 10 minutes (Priority: P3)

**Goal**: A complete, presentable session: title and overview, summary, segment jumps with recaps,
start options, exportable notes, and a time-budget readout (FR-012 to FR-014, FR-017).

**Independent Test**: A presenter who did not build the demo runs `uv run nndemo` full screen,
unrehearsed, in 10 minutes or less, going back at least once, using only the terminal notes.

### Implementation for User Story 5

- [X] T042 [US5] Replace the placeholder in `src/nndemo/demo/steps.py` with the real `intro` segment (title and a short overview of the four segments) and add the `summary` segment recapping the key terms (FR-012)
- [X] T043 [US5] Add number keys `1`–`6` to `src/nndemo/demo/app.py`, jumping to the first step of a segment and showing that segment's recap first, per data-model.md "State transitions" (`jump(n)`) and `Segment` recap
- [X] T044 [US5] Add `--start SEGMENT`, `--notes-file PATH` and full-screen-by-default (with `--windowed` to opt out) to `src/nndemo/cli.py` per contracts/presenter-cli.md, including exit code 2 for an unknown segment name
- [X] T045 [US5] Add Markdown export of all steps' titles and notes in order to `src/nndemo/demo/notes.py`, used by `--notes-file` (contracts/presenter-cli.md)
- [X] T046 [US5] Add the elapsed-budget readout to the terminal header in `src/nndemo/demo/notes.py`, computed from each data-model.md `Segment` time budget so the presenter can track pacing against 10 minutes (FR-014)

**Checkpoint**: The full demo is presentable end to end.

---

## Phase 8: Polish & Cross-Cutting Concerns

**Purpose**: Improvements that affect multiple user stories

- [X] T047 [P] Write `README.md` at the repository root: what the demo is, `uv sync`, `uv run nndemo`, the keyboard controls, and how to set up an extended display for presenter notes
- [X] T048 [P] Review every public function in `src/nndemo/core/` for docstrings with array shapes and a plain-language explanation of the math (constitution Principle I)
- [X] T049 Review all on-screen phrases and notes in `src/nndemo/demo/steps.py` for plain language and consistent terms with the spec's Key Entities, and confirm every step passes `validate_steps()`
- [X] T050 Run every scenario in `specs/001-nn-intro-demo/quickstart.md`, including the grayscale readability check, the clicker check and the 10-minute timing rehearsal (SC-001), and fix any failures
- [X] T051 Confirm `uv.lock` is up to date (`uv lock --check`) and that `runs/` is not tracked by git

---

## Phase 9: Change Request CR-001 - Explain "inside" and "outside" (User Story 2)

**Goal**: Viewers understand what the dots mean the first time they see them, on "Why the
dimmer switch matters" (spec CR-001, FR-006a, User Story 2 acceptance scenario 4).

**Independent Test**: Render the "Why the dimmer switch matters" step; it shows the circle, a
one-line caption introducing the dots as a preview of the later task, and a legend reading
"inside the circle" / "outside the circle". Every other screen with dots uses the same legend
wording.

- [X] T052 [US2] In `draw_dataset` in `src/nndemo/demo/render.py`, change the legend labels to "inside the circle" and "outside the circle" (spec FR-006a; data-model.md `Scene`, all kinds that show dots)
- [X] T053 [US2] In `draw_straight_line` in `src/nndemo/demo/render.py`, draw the circle and add a one-line caption above the dots introducing them as a preview of the task the network will learn later, keeping the straight-line message (data-model.md `Scene`, `straight_line` kind; spec CR-001)
- [X] T054 [US2] Update the "Why the dimmer switch matters" step in `src/nndemo/demo/steps.py`: notes introduce the dots ("16 dots, 8 inside a circle and 8 outside; we'll teach the network to sort them later") before making the straight-line point; keep every on-screen phrase within data-model.md `Step.on_screen` limits
- [X] T055 [US2] Update "The task: inside or outside?" step notes in `src/nndemo/demo/steps.py` to refer back to the preview ("these are the dots you saw earlier")
- [X] T056 [US2] Run `uv run pytest` and `validate_steps()`, re-render every step that shows dots (straight_line, dataset, learning) and check the wording, the circle and that nothing overlaps
- [X] T057 [P] Update the Math segment row in `specs/001-nn-intro-demo/quickstart.md` to check that the dimmer-switch screen explains the dots

**Checkpoint**: CR-001 done; the Math segment can be shown on its own without confusion about the dots.

---

## Phase 10: Change Request CR-002 - A realistic background for the task (User Stories 1 to 3)

**Goal**: The learning task reads as a real problem: deciding whether a room is comfortable from
its temperature and humidity (spec CR-002, FR-008a, FR-006a, User Story 3 scenario 6).

**Independent Test**: Render every step that shows dots or describes the task: axes read in °C
and % humidity, groups are "comfortable" / "uncomfortable", the circle is labeled "comfort
zone", and "The task" step explains the background, a real use and why a straight line fails.

- [X] T058 [US3] Add `TEMPERATURE_RANGE`, `HUMIDITY_RANGE` and `to_readings(X)` to `src/nndemo/core/data.py` and update its module docstring to tell the room-comfort story, per data-model.md `Dataset.X` and `Dataset.y` (real units); the generated values must not change
- [X] T059 [US3] Add tests to `tests/unit/test_training.py`: `to_readings` maps the centre to 21 °C and 50%, every comfortable reading lies within 18 to 24 °C and 35 to 65% humidity, and every uncomfortable reading lies outside that range on at least one axis
- [X] T060 [US3] In `src/nndemo/demo/render.py`, label dot-plot axes "temperature (°C)" and "humidity (%)" with ticks in real units, rename the legend groups "comfortable" / "uncomfortable", and label the dashed circle "comfort zone" (spec FR-006a, FR-008a; data-model.md `Scene`)
- [X] T061 [US3] In `src/nndemo/demo/render.py`, show the example reading in real units on the "send a reading through" step (e.g. "24 °C, 50% humidity → 0.65, 0.50") and phrase the verdict as comfortable / uncomfortable
- [X] T062 [US3] Rewrite "The task" step in `src/nndemo/demo/steps.py` (title "The task: is this room comfortable?"): readings labeled by people, a smart-thermostat use, why a straight line fails (too hot and too cold are both uncomfortable), and one sentence on rescaling readings to 0 to 1 (FR-008a)
- [X] T063 [US1] [US2] [US3] Update wording in `src/nndemo/demo/steps.py` that refers to dots, circles or inside/outside: Parts (input and output layer), Math (dimmer-switch preview), Build (send a reading through, learning rounds, "What just happened?") and the segment recaps, keeping data-model.md `Step.on_screen` limits
- [X] T064 [US3] Run `uv run pytest` and `validate_steps()`, re-render every step, and check the new wording, units and that nothing overlaps
- [X] T065 [P] Update `README.md` and the Build and Math rows of `specs/001-nn-intro-demo/quickstart.md` to describe the room-comfort task

**Checkpoint**: CR-002 done; the demo teaches the same network on a task students recognize.

---

## Dependencies & Execution Order

### Phase Dependencies

- **Setup (Phase 1)**: No dependencies - can start immediately
- **Foundational (Phase 2)**: Depends on Setup completion - BLOCKS all user stories
- **User Stories (Phase 3+)**: All depend on Foundational phase completion
- **Polish (Final Phase)**: Depends on all desired user stories being complete
- **Change Request CR-002 (Phase 10)**: Depends on Phase 9 (CR-001); T058 to T064 run in order (shared files), T065 can run alongside
- **Change Request CR-001 (Phase 9)**: Depends on Phase 4 (US2) and Phase 5 (US3) being complete, because it edits their screens; T052 to T056 run in order (same files), T057 can run alongside

### User Story Dependencies

- **User Story 1 (P1)**: Starts after Foundational. No dependency on other stories.
- **User Story 2 (P1)**: Starts after Foundational. No dependency on other stories.
- **User Story 3 (P2)**: Starts after Foundational. Reuses the highlight-free `draw_network` from Phase 2; no dependency on US1 or US2.
- **User Story 4 (P2)**: Starts after Foundational. Uses `Network.is_deep` from Phase 2; no dependency on US3 (diagrams only, no training).
- **User Story 5 (P3)**: Starts after Foundational, but is only fully testable (10-minute run) once US1 to US4 exist.

Because US1 to US4 all edit `src/nndemo/demo/steps.py` and `src/nndemo/demo/render.py`, run
them one after another in priority order (US1 → US2 → US3 → US4 → US5) unless those files are
split first.

### Within Each User Story

- Core math before the tests that check it (tests may come first; either order is allowed)
- Core math before the renderer that displays it
- Renderer before the steps that use it
- Story's validation task last

### Parallel Opportunities

- Setup: T003 and T004
- Foundational: T006, T007, T008, T009 and T014 (separate files)
- US3: T026 and T027 (separate files), alongside each other
- Polish: T047 and T048

---

## Parallel Example: User Story 3

```bash
# Core math pieces in separate files, together:
Task: "Implement ring_dataset() in src/nndemo/core/data.py"
Task: "Implement binary_cross_entropy and its gradient in src/nndemo/core/losses.py"
# write_run_record (T032) waits for T030, because it writes LearningSession.epoch_history
```

## Parallel Example: Foundational

```bash
Task: "Implement sigmoid in src/nndemo/core/activations.py"
Task: "Implement DenseLayer and Network forward pass in src/nndemo/core/network.py"
Task: "Create src/nndemo/config.py"
Task: "Write tests/unit/test_activations.py"
Task: "Implement terminal notes output in src/nndemo/demo/notes.py"
```

---

## Implementation Strategy

### MVP First (User Story 1 Only)

1. Complete Phase 1: Setup
2. Complete Phase 2: Foundational (CRITICAL - blocks all stories)
3. Complete Phase 3: User Story 1 (Parts segment)
4. **STOP and VALIDATE**: present the Parts segment on its own
5. Demo if ready

### Incremental Delivery

1. Setup + Foundational → window opens and navigates
2. + US1 Parts → first usable mini-lesson (MVP)
3. + US2 Math → parts and math, about 4 minutes of content
4. + US3 Build and learning → the network learns live
5. + US4 Deep → all four teaching goals covered
6. + US5 Polish of the session → full 10-minute presentation

---

## Notes

- [P] tasks = different files, no dependencies
- [Story] label maps task to specific user story for traceability
- Each user story should be independently completable and testable
- Commit after each task or logical group
- Stop at any checkpoint to validate story independently
- Avoid: vague tasks, same file conflicts, cross-story dependencies that break independence
