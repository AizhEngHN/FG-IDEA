"""Run one FG-IDEA search and print a summary."""

import argparse
import json
from pathlib import Path

from . import run
from .benchmark import PROBLEMS, demo_tasks, load_tasks
from .evaluator import BudgetEvaluator


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--problem", choices=("demo", *PROBLEMS), default="demo")
    parser.add_argument("--task-data", type=Path, help="Directory of benchmark .mat files")
    parser.add_argument("--budget", type=int, help="Function evaluations per task")
    parser.add_argument("--population-size", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.budget is not None and args.budget < 1:
        parser.error("--budget must be positive")
    if args.population_size < 1:
        parser.error("--population-size must be positive")
    if not 0 <= args.seed < 2**32:
        parser.error("--seed must be between 0 and 2**32 - 1")

    if args.problem == "demo":
        tasks = demo_tasks()
        default_budget = 1_000
    else:
        try:
            tasks = load_tasks(args.problem, args.task_data)
        except (FileNotFoundError, ValueError) as exc:
            parser.error(str(exc))
        default_budget = 50_000

    budget = default_budget if args.budget is None else args.budget
    evaluator = BudgetEvaluator(tasks, budget)
    details = run(evaluator, args.seed, args.population_size)
    evaluator.validate_complete()
    print(json.dumps({
        "algorithm": "FG-IDEA",
        "problem": args.problem,
        "task_dimensions": [task.dim for task in tasks],
        "function_evaluations": evaluator.counts.tolist(),
        "best_objective_values": evaluator.best.tolist(),
        "generations": details["generations"],
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
