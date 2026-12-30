# torch-steps

Learn to write PyTorch in about 8 hours, in the browser. You start with drag-and-drop diagrams, then fill gaps, complete code, find bugs, and at the end write a whole program from memory.

**Open it: https://pooyasp2.github.io/torch-steps/**

## What is inside

- **Shared skeleton**: data, model, loss and optimizer, training, evaluation. The part that every model has in common.
- **12 chapters**: fundamentals, FFNN, RNN, CNN, GNN, embeddings, shallow and deep anomaly detection, Word2Vec, DarkVec, Transformers, pretrained models.
- **Final practice**: mixed code reviews and one complete program from memory.

The code runs on your own computer. Python runs in the page ([Pyodide](https://pyodide.org)), and `py/minitorch.py` is a small NumPy library that copies the parts of PyTorch, PyTorch Geometric and scikit-learn that the exercises use. There is no server, and progress is saved only in your browser.

## Run it locally

```
python3 -m http.server
```

Then open http://localhost:8000. There is no build step.

## Change or add an exercise

Exercises are plain text in `content/`. Each one starts with `=== id`, then `type`, `title`, `block`, `min`, and sections that start with `---`.

| type | sections |
|---|---|
| `order` | `diagram` (`group`, `slot text \|\| note`), `extra` for wrong pieces |
| `sort` | `bins` |
| `quiz` | `quiz` (`Q:` question, `*` right, `-` wrong, `>` reason) |
| `blanks` | `code` with `⟦answer\|other answer⟧`, `mode: drag` or `type` |
| `code`, `debug`, `memory` | `given`, `starter`, `solution`, `tests`, `hints`, and `bugs` (what \| effect \| fix) for `debug` |

## Tests

```
python tests/check_content.py mini     # every solution passes, every starter fails
python tests/check_content.py real     # the same with real PyTorch
python tests/compare_with_pytorch.py   # same outputs and gradients as PyTorch
node tests/browser.mjs http://localhost:8000/   # solves everything in Chrome (needs playwright-core)
```

## Third-party software in `vendor/`

Pyodide (MPL-2.0), CPython standard library (PSF), NumPy (BSD-3-Clause, licence inside the wheel), CodeMirror and Lezer (MIT), IBM Plex (OFL-1.1). torch-steps is not connected to the PyTorch project.
