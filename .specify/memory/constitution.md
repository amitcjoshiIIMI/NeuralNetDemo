# NeuralNetDemo Constitution

## Core Principles

### I. Learning-First Clarity

The project exists to teach how neural networks work. Code MUST be readable by a learner.

- Every public function and class MUST have a docstring stating its purpose, inputs, outputs
  and array shapes (e.g. `X: (n_samples, n_features)`).
- The math behind each core operation (forward pass, loss, gradients, parameter updates) MUST
  be explained next to the code, in comments, docstrings or an accompanying Markdown note.
- Descriptive names MUST be used over terse ones, except for standard notation (`W`, `b`, `dW`)
  that is explained where it is introduced.
- When clarity and performance conflict, clarity wins unless the slowdown blocks learning.

Rationale: a learner who cannot follow the code learns nothing from it running correctly.

### II. From-Scratch Implementation

Neural network mechanics MUST be implemented by hand with Python and NumPy.

- Layers, activations, losses, backpropagation and optimizers MUST be written in this repo.
- Deep-learning frameworks (PyTorch, TensorFlow, Keras, JAX and similar) MUST NOT be used for
  model code or automatic differentiation.
- Such frameworks MAY be used only to cross-check results in tests or comparison notes, and
  never as a runtime dependency of the core package.

Rationale: writing backprop yourself is the lesson; a framework would hide it.

### III. Simplicity (YAGNI)

Build the smallest design that makes the current feature work.

- No abstraction, configuration option or generalization MAY be added before a concrete
  feature needs it.
- Any added complexity (new dependency, extra layer of indirection, performance optimization)
  MUST be justified in the feature's plan.
- Prefer plain functions and small classes over frameworks of our own.

Rationale: every extra moving part is one more thing a learner has to understand.

### IV. Reproducibility

Every result MUST be re-runnable to the same outcome.

- All randomness (weight initialization, data shuffling, splits) MUST flow from an explicit
  seed, passed in or set in one documented place; hidden global randomness is not allowed.
- Dependencies MUST be pinned in a lock or requirements file committed to the repo.
- Datasets MUST be either committed (if small) or fetched by a script that pins the source and
  verifies a checksum.

Rationale: a learner must be able to reproduce a result before they can trust or vary it.

### V. Experiment Tracking

Every training run MUST leave a record.

- A run MUST save its full configuration (hyperparameters, seed, dataset, code version or git
  commit), per-epoch metrics (at least loss) and final results.
- Records MUST be written in a plain, human-readable format (JSON, CSV or Markdown) under a
  single documented runs directory.
- Large generated outputs (weights, plots) MUST NOT be committed unless small and used in docs.

Rationale: comparing runs is how a learner sees what each change actually does.

## Technology Constraints

- Language: Python 3 (version pinned in project config).
- Core dependency: NumPy. Plotting (e.g. Matplotlib) and test tooling (pytest) are allowed.
- Any other runtime dependency MUST be justified under Principle III.
- Notebooks MAY be used for walkthroughs, but reusable logic MUST live in importable modules,
  not only in notebooks.

## Development Workflow & Quality Gates

- Testing is deliberately light: automated tests (pytest) are REQUIRED for core math and
  training logic, including at least one numerical gradient check per layer or loss type.
  Demos, notebooks, plotting and scripts are exempt.
- Tests MAY be written before or after the code, but a change to core math MUST NOT be merged
  while its tests fail.
- Each feature follows the Spec Kit flow: specify → plan → tasks → implement. The plan MUST
  include a Constitution Check confirming compliance with Principles I–V.
- Before a change is considered done, a reviewer (human or agent) MUST confirm that docs and
  explanations were updated alongside the code.

## Governance

- This constitution supersedes other project practices. Where a guide or plan conflicts with
  it, the constitution wins until it is amended.
- Amendments are made through `/speckit-constitution`, recorded with a Sync Impact Report, and
  committed with a message stating the new version.
- Versioning follows semantic versioning: MAJOR for removing or redefining a principle, MINOR
  for adding a principle or materially expanding guidance, PATCH for clarifications and wording.
- Compliance is checked in every feature plan's Constitution Check and during review. Any
  deliberate deviation MUST be documented with its justification in that feature's plan.

**Version**: 1.0.0 | **Ratified**: 2026-12-26 | **Last Amended**: 2026-12-26
