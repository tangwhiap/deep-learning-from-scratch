# Deep Learning From Scratch to miniTorch

**A beginner-friendly, notebook-based course that teaches deep learning by rebuilding the core ideas one step at a time.**

This project is designed for learners who know basic Python but are still new to machine learning. Instead of starting with a large framework and asking students to trust the magic, the course begins with plain NumPy, shows every important calculation, and gradually builds toward a small PyTorch-style teaching framework called `mini_torch`.

The central idea is simple: students learn best when they can see what each line is doing, why it matters, and how it connects to the training loop. Each notebook follows that rhythm with careful markdown explanations, short code comments, runnable examples, visual checks, and practice prompts.

## What Makes This Course Useful

- **Zero-baseline teaching style:** concepts are introduced patiently, with special attention to shapes, variables, losses, gradients, and parameter updates.
- **From math to code:** the course starts with manual NumPy implementations before moving to autograd and reusable neural-network abstractions.
- **Readable notebooks:** each major code block is introduced before it runs and explained after it runs, so students can follow the story without guessing.
- **Framework intuition:** PyTorch comparisons appear at key moments to show that the same mathematical ideas are being automated by real tools.
- **A small educational library:** `mini_torch` is intentionally compact, commented, and tested so students can read the source and understand the moving parts.
- **Practice-oriented learning:** each lesson ends with exercises that ask students to modify, inspect, or explain the model rather than only run cells.

## Learning Path

| Lesson | Notebook | What students learn |
| --- | --- | --- |
| 1 | `notebooks/01_linear_regression_numpy.ipynb` | Linear regression, synthetic data, MSE loss, mini-batches, gradients, SGD, training vs. validation loss |
| 2 | `notebooks/02_softmax_classifier_numpy.ipynb` | FashionMNIST, image flattening, logits, softmax, cross-entropy, accuracy, learned class templates |
| 3 | `notebooks/03_mlp_manual_backprop.ipynb` | Two-layer MLP, hidden layers, ReLU, chain rule, manual backpropagation through each parameter |
| 4 | `notebooks/04_autograd_from_scratch.ipynb` | `Tensor`, `Function`, computation graphs, reverse-mode autodiff, gradient checks against PyTorch |
| 5 | `notebooks/05_modules_parameters_layers.ipynb` | `Parameter`, `Module`, `Linear`, recursive parameter collection, model organization |
| 6 | `notebooks/06_minitorch_training_loop.ipynb` | Final `mini_torch` package, `CrossEntropyLoss`, `SGD`, PyTorch-style training loop, prediction visualization |

The six notebooks are meant to be read in order. Each lesson removes a little more manual bookkeeping while keeping the underlying math visible.

## Repository Structure

```text
.
|-- notebooks/          # The main course path, lessons 1-6
|-- mini_torch/         # A tiny teaching framework built with NumPy
|-- tests/              # Unit tests for gradients, modules, and optimizer behavior
|-- requirements.txt    # Python dependencies
`-- README.md
```

## The miniTorch Teaching Library

`mini_torch` is not trying to replace PyTorch. It is small on purpose, so students can read the whole thing and understand how the pieces cooperate.

It includes:

- NumPy-backed `Tensor` objects
- reverse-mode autodiff through a tiny `Function` system
- differentiable add, subtract, multiply, matrix multiplication, sum, reshape, ReLU, and cross-entropy
- broadcasting-aware gradients for elementwise operations
- `Parameter`, `Module`, `Linear`, `ReLU`, and `SGD`
- beginner-oriented source comments explaining the role of each major line

It intentionally does not include GPU execution, convolution layers, mixed precision, distributed training, or the full PyTorch API. The goal is conceptual clarity, not production coverage.

## Setup

Create an environment and install the dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Start Jupyter from the repository root:

```bash
jupyter notebook
```

Running from the root keeps local imports such as `from mini_torch import Tensor` working consistently.

## Suggested Use

For self-study, run each notebook from top to bottom and pause after every printed result or plot. Ask:

- What shape does this value have?
- What does this loss measure?
- Which parameters receive gradients here?
- Did the held-out loss or accuracy improve?
- How does the PyTorch version automate the same idea?

For teaching, the notebooks work well as live coding material. The markdown cells provide the classroom narrative, while the code comments help students stay oriented when they reread the notebook later.

## Testing

Run the test suite with:

```bash
pytest
```

The tests check core learning-library behavior:

- broadcasting gradients
- multiplication and matrix multiplication backward passes
- ReLU and reshape gradients
- cross-entropy agreement with PyTorch
- recursive module parameter collection
- `SGD.step()` and `SGD.zero_grad()`

## Project Philosophy

Good beginner material should not hide the important ideas behind polished APIs too early. This course keeps the training loop visible until students have built enough intuition to appreciate why frameworks are useful.

By the end, a learner should be able to read a basic PyTorch training loop and explain what is happening underneath: where the data goes, how the loss is computed, how gradients flow backward, and how parameters change after each update.
