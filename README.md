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
