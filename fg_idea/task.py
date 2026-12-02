import numpy as np


class NormalizedTask:
    """Evaluate a benchmark task from the shared [-1, 1] chromosome."""

    def __init__(self, dim, objective, lower_bound, upper_bound):
        self.dim = dim
        self.objective = objective
        self.DNA_BOUND = [lower_bound, upper_bound]

    def fnc(self, var):
        var = np.asarray(var, dtype=float).reshape(-1)
        if var.size < self.dim:
            raise ValueError(
                f"Task requires {self.dim} coordinates, got {var.size}"
            )
        lower, upper = self.DNA_BOUND
        # PI_LS task 2 uses only the first 25 genes of the shared 50-vector.
        decoded = lower + (var[:self.dim] + 1.0) * (upper - lower) / 2.0
        return float(self.objective(decoded))
