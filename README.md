# FG-IDEA

Python implementation accompanying *A Feedback-Guided I-Ching Divination
Evolutionary Algorithm for Multitask Optimization* by Yijia Qiu, Ganke Zhang,
and Hainan Zhang. This implementation optimizes two continuous minimization
tasks under separate function-evaluation budgets.

## Installation and quick start

Use Python 3.10 or newer with NumPy and SciPy. From the repository directory:

```sh
python -m pip install .
python -m fg_idea --problem demo --budget 1000
```

The demo runs two synthetic shifted Sphere tasks. The command reports the
evaluation count and the best objective value for each task as JSON.

## Run a paper benchmark pair

Obtain the benchmark matrices from the supplemental material for
[Da et al. (2017)](https://arxiv.org/abs/1706.03470). Point the runner at the
directory containing their `.mat` files.

```sh
python -m fg_idea --problem PI_LS --task-data /path/to/matrices --budget 50000
```

Supported pairs are `CI_HS`, `CI_MS`, `CI_LS`, `PI_HS`, `PI_MS`,
`PI_LS`, `NI_HS`, `NI_MS`, and `NI_LS`. Each pair uses a shared
50-dimensional representation. The second task of `PI_LS` uses its first
25 coordinates. The benchmark defaults are a population of 100 and 50,000
objective evaluations per task. Use `--help` to see the available options.

The package exposes `fg_idea.run(evaluator, seed, population_size=100)` for
Python callers. It retains the frozen implementation's NumPy and Python
random-number streams. Run concurrent searches in separate processes.

## Provenance

The search logic in `fg_idea/_core.py` was copied from the frozen main
algorithm used in the paper's experiments. Its original SHA-256 is
`c3ae6be4ab4aefac83b3563b9ca458b60b9491344fd5b0c5dabb1595034620c1`.
The package uses relative imports and adds a single-run command-line
entry point. The benchmark matrices and experiment outputs are kept outside
the repository.

### SHA-256 of the benchmark matrices used in the paper

| File | SHA-256 |
| --- | --- |
| `CI_H.mat` | `72ebe319f822d815407ee593846f3c00425070ed351edfca92e4219b09e6f825` |
| `CI_L.mat` | `4b8db1b249d78316dc41b402ab85104b7a2a8ce30ea6297ad873748d6f72541d` |
| `CI_M.mat` | `f3956bfe9ea7e5d4929f7ce2c81dbf952fc20adabd0a719d92c21a73535ebf0e` |
| `NI_H.mat` | `81777400db62a4be9a1b104f588a0452eb9b04583471d0e9e4801afedc8a1cf2` |
| `NI_L.mat` | `3e47e91959b014cc30e46e2ee14f2ce28146c7d1667c9ba117c971b39dbf8bb5` |
| `NI_M.mat` | `d25fb90324bdcb860fbedca75b3a88e2efe9eaef2420e902e47c2a5b485f5ccc` |
| `PI_H.mat` | `b0a94619a0eaf4d4479e06e1a45bb98aac1de33511c9179943a90802247eb298` |
| `PI_L.mat` | `ae93581e8c424ce7f8e6811bccd383fb5476f8696f6f48da39aa1de7b43574a2` |
| `PI_M.mat` | `040131ffab6941035a0e3bb8ad916ad15155d7478ab82ae73ac185ef299f9d4f` |
