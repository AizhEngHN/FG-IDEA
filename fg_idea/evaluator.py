"""Batch objectives and per-task function-evaluation accounting."""

import numpy as np


class BatchObjective:
    """Numerically equivalent batched form of the existing basic.py functions."""

    def __init__(self, task):
        self.task = task
        self.basic = task.objective.__self__
        self.name = type(self.basic).__name__
        self.dim = task.dim

    def __call__(self, genes):
        lower, upper = self.task.DNA_BOUND
        x = lower + (genes[:, :self.dim] + 1.0) * ((upper - lower) / 2.0)
        if hasattr(self.basic, 'opt'):
            x = x - self.basic.opt
        if hasattr(self.basic, 'M'):
            x = x @ self.basic.M.T
        if self.name == 'Ackley':
            return (-20 * np.exp(-0.2 * np.sqrt(np.mean(x*x, axis=1)))
                    - np.exp(np.mean(np.cos(2*np.pi*x), axis=1)) + 20 + np.e)
        if self.name == 'Griewank':
            return (1 + np.sum(x*x, axis=1)/4000
                    - np.prod(np.cos(x/np.sqrt(np.arange(1, self.dim+1))), axis=1))
        if self.name == 'Rastrigin':
            return 10*self.dim + np.sum(x*x - 10*np.cos(2*np.pi*x), axis=1)
        if self.name == 'Rosenbrock':
            return np.sum(100*(x[:, 1:] - x[:, :-1]**2)**2
                          + (x[:, :-1] - 1)**2, axis=1)
        if self.name == 'Schwefel':
            return 418.9829*self.dim - np.sum(x*np.sin(np.sqrt(np.abs(x))), axis=1)
        if self.name == 'Sphere':
            return np.sum(x*x, axis=1)
        if self.name == 'Weierstrass':
            k = np.arange(21)
            a, b = 0.5**k, 3.0**k
            return (np.sum(a * np.cos(2*np.pi*(x[:, :, None]+0.5)*b), axis=(1, 2))
                    - self.dim*np.sum(a*np.cos(np.pi*b)))
        raise ValueError('Unsupported benchmark objective: ' + self.name)


class BudgetEvaluator:
    def __init__(self, tasks, budget_per_task=50000, checkpoints=101):
        self.tasks = tuple(tasks)
        if len(self.tasks) != 2:
            raise ValueError("FG-IDEA requires exactly two tasks")
        if not isinstance(budget_per_task, int) or budget_per_task < 1:
            raise ValueError("The per-task evaluation budget must be a positive integer")
        if not isinstance(checkpoints, int) or checkpoints < 1:
            raise ValueError("The number of checkpoints must be a positive integer")
        self.objectives = [BatchObjective(task) for task in self.tasks]
        self.dim = max(task.dim for task in self.tasks)
        self.n_tasks = len(self.tasks)
        self.budget_per_task = int(budget_per_task)
        self.counts = np.zeros(self.n_tasks, dtype=np.int64)
        self.best = np.full(self.n_tasks, np.inf)
        self.best_vectors = np.full((self.n_tasks, self.dim), np.nan)
        self.fe_grid = np.unique(np.linspace(1, budget_per_task,
                                             min(checkpoints, budget_per_task),
                                             dtype=np.int64))
        self.history = np.full((self.n_tasks, len(self.fe_grid)), np.nan)

    def remaining(self, k):
        return self.budget_per_task - int(self.counts[k])

    def evaluate(self, k, points):
        points = np.asarray(points, dtype=float)
        if points.ndim != 2 or points.shape[1] != self.dim:
            raise ValueError('Evaluation requires an n by shared-dimension array')
        n = len(points)
        if n > self.remaining(k):
            raise RuntimeError('Attempted to exceed the task FE budget')
        if not n:
            return np.empty(0)
        if not np.isfinite(points).all() or np.max(np.abs(points)) > 1 + 1e-12:
            raise ValueError('Nonfinite or out-of-bounds candidate')
        costs = np.asarray(self.objectives[k](points), dtype=float)
        if costs.shape != (n,) or not np.isfinite(costs).all():
            raise ValueError('Invalid benchmark objective values')
        old_count = int(self.counts[k])
        running = np.minimum.accumulate(np.r_[self.best[k], costs])[1:]
        inside = ((self.fe_grid > old_count) & (self.fe_grid <= old_count+n))
        self.history[k, inside] = running[self.fe_grid[inside]-old_count-1]
        best_index = int(np.argmin(costs))
        if costs[best_index] < self.best[k]:
            self.best[k] = costs[best_index]
            self.best_vectors[k] = points[best_index].copy()
        self.counts[k] += n
        return costs

    def validate_complete(self):
        if not np.all(self.counts == self.budget_per_task):
            raise RuntimeError('Algorithm exited before using every task budget')
        if not np.isfinite(self.history).all():
            raise RuntimeError('Missing/nonfinite FE checkpoints')
        if np.any(np.diff(self.history, axis=1) > 1e-10):
            raise RuntimeError('Best-so-far trace increased')
        np.testing.assert_allclose(self.history[:, -1], self.best, rtol=0, atol=0)
        # This audit is outside the optimization budget and never feeds back.
        for k, task in enumerate(self.tasks):
            np.testing.assert_allclose(task.fnc(self.best_vectors[k]), self.best[k],
                                       rtol=1e-10, atol=1e-7)
