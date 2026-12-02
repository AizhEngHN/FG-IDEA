from ._functions import Ackley, Griewank, Rastrigin, Rosenbrock, \
                                Schwefel, Sphere, Weierstrass
from .task import NormalizedTask as Task

from pathlib import Path

import numpy as np
import scipy.io as sio

def mat2python(filename, flags):
    data = sio.loadmat(filename)
    names = ['GO_Task1', 'GO_Task2', 'Rotation_Task1', 'Rotation_Task2']
    parameters = []
    for i, flag in enumerate(flags):    # enumerate 把flags 变为 [(0,'GO_Task1'),(1,'GO_Task2'),(2,'Rotation_Task1'),(3,'Rotation_Task2')]
        if flag!= None:
            name = names[i]
            parameters.append(data[name])
        else:
            parameters.append(None)
    return parameters

def CI_HS(filename):
    #  Complete Intersection and High Similarity (CI+HS)
    flags = ['GO_Task1', 'GO_Task2', 'Rotation_Task1', 'Rotation_Task2']
    params = mat2python(filename, flags)
    Task1 = Griewank(M=params[2], opt=params[0])
    Task2 = Rastrigin(M=params[3], opt=params[1])
    tasks = [Task(50, Task1.fnc, -100, 100),          # D = 50 维度，函数，下界，上界
             Task(50, Task2.fnc, -50, 50)]
    return tasks

def CI_MS(filename):
    # Complete Intersection and Medium Similarity (CI+MS)
    flags = ['GO_Task1', 'GO_Task2', 'Rotation_Task1', 'Rotation_Task2']
    params = mat2python(filename, flags)
    Task1 = Ackley(M=params[2], opt=params[0])
    Task2 = Rastrigin(M=params[3], opt=params[1])
    tasks = [Task(50, Task1.fnc, -50, 50),
             Task(50, Task2.fnc, -50, 50)]
    return tasks

def CI_LS(filename):
    #  Complete Intersection and Low Similarity
    flags = ['GO_Task1', None, 'Rotation_Task1',None]
    params = mat2python(filename, flags)
    Task1 = Ackley(M=params[2], opt=params[0])
    Task2 = Schwefel()
    tasks = [Task(50, Task1.fnc, -50, 50),
             Task(50, Task2.fnc, -500, 500)]
    return tasks

def PI_HS(filename):
    #  Partial Intersection and High Similarity (PI+HS)
    flags = ['GO_Task1', 'GO_Task2', 'Rotation_Task1', None]
    params = mat2python(filename, flags)
    Task1 = Rastrigin(M=params[2], opt=params[0])
    Task2 = Sphere(opt= params[1])
    tasks = [Task(50, Task1.fnc, -50, 50),
             Task(50, Task2.fnc, -100, 100)]
    return tasks

def PI_MS(filename):
    # Partial Intersection and Medium Similarity (PI+MS)
    flags = ['GO_Task1',None, 'Rotation_Task1', None]
    params = mat2python(filename, flags)
    Task1 = Ackley(M=params[2], opt=params[0])
    Task2 = Rosenbrock()
    tasks = [Task(50, Task1.fnc, -50, 50),
             Task(50, Task2.fnc, -50, 50)]
    return tasks

def PI_LS(filename):
    # Partial Intersection and Low Similarity (PI+LS)
    flags = ['GO_Task1', 'GO_Task2', 'Rotation_Task1', 'Rotation_Task2']
    params = mat2python(filename, flags)
    Task1 = Ackley(M=params[2], opt=params[0])
    Task2 = Weierstrass(M=params[3], opt=params[1])
    tasks = [Task(50, Task1.fnc, -50, 50),
             Task(25, Task2.fnc, -0.5, 0.5)]
    return tasks

def NI_HS(filename):
    # No Intersection and High Similarity
    flags = [None, 'GO_Task2', None, 'Rotation_Task2']
    params = mat2python(filename, flags)
    Task1 = Rosenbrock()
    Task2 = Rastrigin(M=params[3], opt=params[1])
    tasks = [Task(50, Task1.fnc, -50, 50),
             Task(50, Task2.fnc, -50, 50)]
    return tasks

def NI_MS(filename):
    # No Intersection and Medium Similarity (NI+MS)
    flags = ['GO_Task1', 'GO_Task2', 'Rotation_Task1', 'Rotation_Task2']
    params = mat2python(filename, flags)
    Task1 = Griewank(M=params[2], opt=params[0])
    Task2 = Weierstrass(M=params[3], opt=params[1])
    tasks = [Task(50, Task1.fnc, -100, 100),
             Task(50, Task2.fnc, -0.5, 0.5)]
    return tasks

def NI_LS(filename):
    # No Intersection and Low Similarity (NI+LS)
    flags = ['GO_Task1',None, 'Rotation_Task1',None]
    params = mat2python(filename, flags)
    Task1 = Rastrigin(M=params[2], opt=params[0])
    Task2 = Schwefel()
    tasks = [Task(50, Task1.fnc, -50, 50),
             Task(50, Task2.fnc, -500, 500)]
    return tasks


_BENCHMARKS = {
    "CI_HS": (CI_HS, "CI_H.mat"),
    "CI_MS": (CI_MS, "CI_M.mat"),
    "CI_LS": (CI_LS, "CI_L.mat"),
    "PI_HS": (PI_HS, "PI_H.mat"),
    "PI_MS": (PI_MS, "PI_M.mat"),
    "PI_LS": (PI_LS, "PI_L.mat"),
    "NI_HS": (NI_HS, "NI_H.mat"),
    "NI_MS": (NI_MS, "NI_M.mat"),
    "NI_LS": (NI_LS, "NI_L.mat"),
}
PROBLEMS = tuple(_BENCHMARKS)


def load_tasks(problem, data_dir):
    """Load a paper benchmark pair from a directory of benchmark matrices."""
    try:
        factory, filename = _BENCHMARKS[problem]
    except KeyError:
        raise ValueError(f"Unknown benchmark: {problem}") from None
    if data_dir is None:
        raise ValueError(f"{problem} requires a benchmark data directory")
    matrix = Path(data_dir) / filename
    if not matrix.is_file():
        raise FileNotFoundError(f"Benchmark file not found: {matrix}")
    return factory(matrix)


def demo_tasks():
    """Return a small pair of synthetic tasks for an installation check."""
    return [
        Task(10, Sphere(opt=np.full(10, shift)).fnc, -5, 5)
        for shift in (0.0, 1.5)
    ]
