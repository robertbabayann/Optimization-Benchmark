"""
Test Function Definitions & Configuration

Provides a standardized suite of benchmark functions for optimization testing.
Includes scalable (N-dimensional) and fixed 2D functions with precomputed
minima, domains, adaptive thresholds, and zone configurations for smart initialization.

Key Features:
- PyTorch-native function implementations (autograd compatible)
- Dynamic dimension scaling via SCALABLE_FUNCS / FIXED_2D_FUNCS
- Adaptive thresholds based on optimal value magnitude
- ZONE_2D metadata for exclusion/initialization region generation

Supported Functions:
Scalable: Rosenbrock, Rastrigin, Ackley, Sphere, Plateau, XinSheYang,
          Salomon, Schwefel, Weierstrass, Pinter, Alpine, Griewank
Fixed 2D: Beale, Himmelblau, Goldstein_price, Levy, Schaffer,
          Holdertable, Carrom, Trefethen
"""

import math
from typing import Tuple
import numpy as np
import torch

DTYPE = torch.float32
DEVICE = torch.device("cpu")

TEST_DIMENSIONS = [10, 50]

def get_threshold(opt_val):
    if opt_val != 0.0:
        return max(1e-4, 1e-3 * abs(opt_val))
    return 1e-2

def _maybe_domain(bounds: Tuple[Tuple[float, float], Tuple[float, float]], dim: int):
    if dim == 2: return list(bounds)
    return [bounds[0]] * dim

def get_rosenbrock(dim, x0=None):
    func = lambda x: torch.sum(100 * (x[1:] - x[:-1] ** 2) ** 2 + (x[:-1] - 1) ** 2)
    x0 = torch.tensor(x0 if x0 is not None else [-1.75, 2.75] if dim == 2 else [-1.75] * dim, dtype=DTYPE, device=DEVICE)
    return {"func": func, "x0": x0, "minimum": np.ones(dim), "optimal_value": 0.0, "domain": _maybe_domain(((-2.0, 2.0), (-1.0, 3.0)), dim), "levels": 90 if dim == 2 else None, "dimensions": dim, "threshold": get_threshold(0.0)}

def get_rastrigin(dim, x0=None):
    func = lambda x: 10 * x.size(0) + torch.sum(x ** 2 - 10 * torch.cos(2 * math.pi * x))
    x0 = torch.tensor(x0 if x0 is not None else [-3] * dim, dtype=DTYPE, device=DEVICE)
    return {"func": func, "x0": x0, "minimum": np.zeros(dim), "optimal_value": 0.0, "domain": _maybe_domain(((-4.5, 4.5), (-4.5, 4.5)), dim), "levels": 20 if dim == 2 else None, "dimensions": dim, "threshold": get_threshold(0.0)}

def get_ackley(dim, x0=None):
    func = lambda x: (-20 * torch.exp(-0.2 * torch.sqrt(torch.sum(x ** 2) / x.size(0))) - torch.exp(torch.sum(torch.cos(2 * math.pi * x)) / x.size(0)) + 20 + math.e)
    x0 = torch.tensor(x0 if x0 is not None else [-4] * dim, dtype=DTYPE, device=DEVICE)
    return {"func": func, "x0": x0, "minimum": np.zeros(dim), "optimal_value": 0.0, "domain": _maybe_domain(((-5.0, 5.0), (-5.0, 5.0)), dim), "levels": 90 if dim == 2 else None, "dimensions": dim, "threshold": get_threshold(0.0)}

def get_sphere(dim, x0=None):
    func = lambda x: torch.sum(x ** 2)
    x0 = torch.tensor(x0 if x0 is not None else [-4] * dim, dtype=DTYPE, device=DEVICE)
    return {"func": func, "x0": x0, "minimum": np.zeros(dim), "optimal_value": 0.0, "domain": _maybe_domain(((-5.0, 5.0), (-5.0, 5.0)), dim), "levels": 90 if dim == 2 else None, "dimensions": dim, "threshold": get_threshold(0.0)}

def get_plateau(dim, x0=None):
    func = lambda x: torch.sum(torch.floor(x) ** 2)
    x0 = torch.tensor(x0 if x0 is not None else [-4.5] * dim, dtype=DTYPE, device=DEVICE)
    return {"func": func, "x0": x0, "minimum": np.zeros(dim), "optimal_value": 0.0, "domain": _maybe_domain(((-5.0, 5.0), (-5.0, 5.0)), dim), "levels": 180 if dim == 2 else None, "dimensions": dim, "threshold": get_threshold(0.0)}

def get_xin_she_yang(dim, x0=None):
    func = lambda x: torch.sum(torch.abs(x)) / torch.exp(torch.sum(torch.sin(x ** 2)))
    x0 = torch.tensor(x0 if x0 is not None else [-5] * dim, dtype=DTYPE, device=DEVICE)
    return {"func": func, "x0": x0, "minimum": np.zeros(dim), "optimal_value": 0.0, "domain": _maybe_domain(((-2 * math.pi, 2 * math.pi), (-2 * math.pi, 2 * math.pi)), dim), "levels": 90 if dim == 2 else None, "dimensions": dim, "threshold": get_threshold(0.0)}

def get_salomon(dim, x0=None):
    func = lambda x: 1 - torch.cos(2 * math.pi * torch.sqrt(torch.sum(x ** 2))) + 0.1 * torch.sqrt(torch.sum(x ** 2))
    x0 = torch.tensor(x0 if x0 is not None else [-12] * dim, dtype=DTYPE, device=DEVICE)
    return {"func": func, "x0": x0, "minimum": np.zeros(dim), "optimal_value": 0.0, "domain": _maybe_domain(((-15.0, 15.0), (-15.0, 15.0)), dim), "levels": 90 if dim == 2 else None, "dimensions": dim, "threshold": get_threshold(0.0)}

def get_schwefel(dim, x0=None):
    def func(x):
        return 418.9829 * dim - torch.sum(x * torch.sin(torch.sqrt(torch.abs(x))))
    x0 = torch.tensor(x0 if x0 is not None else [-300] * dim, dtype=DTYPE, device=DEVICE)
    return {"func": func, "x0": x0, "minimum": np.array([420.9687] * dim), "optimal_value": 0.0, "domain": _maybe_domain(((-500.0, 500.0), (-500.0, 500.0)), dim), "levels": 90 if dim == 2 else None, "dimensions": dim, "threshold": get_threshold(0.0)}

def get_weierstrass(dim, x0=None):
    def func(x):
        a, b = 0.5, 3.0
        m = torch.arange(21, dtype=DTYPE, device=DEVICE)
        inner_sums = []
        for xi in x: inner_sums.append(torch.sum((a ** m) * torch.cos(2 * math.pi * (b ** m) * (xi + 0.5))))
        term1 = torch.sum(torch.stack(inner_sums))
        term2 = len(x) * torch.sum((a ** m) * torch.cos(math.pi * (b ** m)))
        return term1 - term2
    x0 = torch.tensor(x0 if x0 is not None else [-4] * dim, dtype=DTYPE, device=DEVICE)
    return {"func": func, "x0": x0, "minimum": np.zeros(dim), "optimal_value": 0.0, "domain": _maybe_domain(((-5.0, 5.0), (-5.0, 5.0)), dim), "levels": 90 if dim == 2 else None, "dimensions": dim, "threshold": get_threshold(0.0)}

def get_pinter(dim, x0=None):
    def func(x):
        n = x.size(0); i = torch.arange(1, n + 1, dtype=DTYPE, device=x.device)
        xp, xn = torch.roll(x, 1, 0), torch.roll(x, -1, 0)
        t1 = i * x**2
        t2 = 20 * i * torch.sin(xp * torch.sin(x) - x + torch.sin(xn))**2
        t3 = i * torch.log10(1 + i * (xp**2 - 2*x + 3*xn + torch.cos(x) + 1)**2)
        return torch.sum(t1 + t2 + t3)
    x0 = torch.tensor(x0 if x0 is not None else [-8.0] * dim, dtype=DTYPE, device=DEVICE)
    return {"func": func, "x0": x0, "minimum": np.zeros(dim), "optimal_value": 0.0, "domain": _maybe_domain(((-10.0, 10.0), (-10.0, 10.0)), dim), "levels": 90 if dim == 2 else None, "dimensions": dim, "threshold": get_threshold(0.0)}

def get_alpine(dim, x0=None):
    func = lambda x: torch.sum(torch.abs(x * torch.sin(x) + 0.1 * x))
    x0 = torch.tensor(x0 if x0 is not None else [-7.5] * dim, dtype=DTYPE, device=DEVICE)
    return {"func": func, "x0": x0, "minimum": np.zeros(dim), "optimal_value": 0.0, "domain": _maybe_domain(((-10.0, 10.0), (-10.0, 10.0)), dim), "levels": 90 if dim == 2 else None, "dimensions": dim, "threshold": get_threshold(0.0)}

def get_beale(dim, x0=None):
    if dim != 2: raise ValueError("2D only")
    func = lambda x: ((1.5 - x[0] + x[0] * x[1]) ** 2 + (2.25 - x[0] + x[0] * x[1] ** 2) ** 2 + (2.625 - x[0] + x[0] * x[1] ** 3) ** 2)
    x0 = torch.tensor(x0 if x0 is not None else [-3.0, 1.5], dtype=DTYPE, device=DEVICE)
    return {"func": func, "x0": x0, "minimum": np.array([3.0, 0.5]), "optimal_value": 0.0, "domain": [(-4.5, 4.5), (-4.5, 4.5)], "levels": 90, "dimensions": 2, "threshold": get_threshold(0.0)}

def get_himmelblau(dim, x0=None):
    if dim != 2: raise ValueError("2D only")
    func = lambda x: (x[0] ** 2 + x[1] - 11) ** 2 + (x[0] + x[1] ** 2 - 7) ** 2
    x0 = torch.tensor(x0 if x0 is not None else [-3.0, -3.0], dtype=DTYPE, device=DEVICE)
    return {"func": func, "x0": x0, "minimum": [np.array([3.0, 2.0]), np.array([-2.805118, 3.131312]), np.array([-3.779310, -3.283186]), np.array([3.584428, -1.848126])], "optimal_value": 0.0, "domain": [(-6.0, 6.0), (-6.0, 6.0)], "levels": 90, "dimensions": 2, "threshold": get_threshold(0.0)}

def get_goldstein_price(dim, x0=None):
    if dim != 2: raise ValueError("2D only")
    func = lambda x: ((1 + (x[0] + x[1] + 1) ** 2 * (19 - 14 * x[0] + 3 * x[0] ** 2 - 14 * x[1] + 6 * x[0] * x[1] + 3 * x[1] ** 2)) * (30 + (2 * x[0] - 3 * x[1]) ** 2 * (18 - 32 * x[0] + 12 * x[0] ** 2 + 48 * x[1] - 36 * x[0] * x[1] + 27 * x[1] ** 2)))
    x0 = torch.tensor(x0 if x0 is not None else [-2.0, -3.0], dtype=DTYPE, device=DEVICE)
    return {"func": func, "x0": x0, "minimum": [np.array([0.0, -1.0])], "optimal_value": 3.0, "domain": [(-4.0, 4.0), (-4.0, 4.0)], "levels": 90, "dimensions": 2, "threshold": get_threshold(3.0)}

def get_levy(dim, x0=None):
    if dim != 2: raise ValueError("2D only")
    func = lambda x: ((x[0] - 1) ** 2 * (torch.sin(3 * math.pi * x[1]) ** 2 + 1) + (x[1] - 1) ** 2 * (torch.sin(2 * math.pi * x[1]) ** 2 + 1) + torch.sin(3 * math.pi * x[0]) ** 2)
    x0 = torch.tensor(x0 if x0 is not None else [-1.3, 3.5], dtype=DTYPE, device=DEVICE)
    return {"func": func, "x0": x0, "minimum": np.array([1.0, 1.0]), "optimal_value": 0.0, "domain": [(-2.5, 3.5), (-3.3, 4.3)], "levels": 90, "dimensions": 2, "threshold": get_threshold(0.0)}

def get_schaffer(dim, x0=None):
    if dim != 2: raise ValueError("2D only")
    func = lambda x: (0.5 + (torch.cos(torch.sin(torch.abs(x[0] ** 2 - x[1] ** 2))) ** 2 - 0.5) / (1 + 0.001 * (x[0] ** 2 + x[1] ** 2)) ** 2)
    x0 = torch.tensor(x0 if x0 is not None else [-7.0, 4.5], dtype=DTYPE, device=DEVICE)
    return {"func": func, "x0": x0, "minimum": [np.array([0.0, 1.25313]), np.array([0.0, -1.25313])], "optimal_value": 0.292579, "domain": [(-10.0, 10.0), (-10.0, 10.0)], "levels": 90, "dimensions": 2, "threshold": get_threshold(0.292579)}

def get_holdertable(dim, x0=None):
    if dim != 2: raise ValueError("2D only")
    func = lambda x: -torch.abs(torch.sin(x[0]) * torch.cos(x[1]) * torch.exp(torch.abs(1 - torch.sqrt(x[0] ** 2 + x[1] ** 2) / math.pi)))
    x0 = torch.tensor(x0 if x0 is not None else [0.01, 0.01], dtype=DTYPE, device=DEVICE)
    return {"func": func, "x0": x0, "minimum": [np.array([8.05502, 9.66459]), np.array([-8.05502, 9.66459]), np.array([8.05502, -9.66459]), np.array([-8.05502, -9.66459])], "optimal_value": -19.2085, "domain": [(-10.0, 10.0), (-10.0, 10.0)], "levels": 90, "dimensions": 2, "threshold": get_threshold(-19.2085)}

def get_carrom(dim, x0=None):
    if dim != 2: raise ValueError("2D only")
    func = lambda x: -1.0 / 30.0 * torch.exp(2 * torch.abs(1 - torch.sqrt(x[0] ** 2 + x[1] ** 2) / math.pi)) * torch.cos(x[0]) ** 2 * torch.cos(x[1]) ** 2
    x0 = torch.tensor(x0 if x0 is not None else [0.01, 0.01], dtype=DTYPE, device=DEVICE)
    val = 9.646157
    return {"func": func, "x0": x0, "minimum": [np.array([val, val]), np.array([val, -val]), np.array([-val, val]), np.array([-val, -val])], "optimal_value": -24.1568, "domain": [(-10.0, 10.0), (-10.0, 10.0)], "levels": 90, "dimensions": 2, "threshold": get_threshold(-24.1568)}

def get_trefethen(dim, x0=None):
    if dim != 2: raise ValueError("2D only")
    func = lambda x: (0.25 * x[0] ** 2 + 0.25 * x[1] ** 2 + torch.exp(torch.sin(50 * x[0])) - torch.sin(10 * x[0] + 10 * x[1]) + torch.sin(60 * torch.exp(x[1])) + torch.sin(70 * torch.sin(x[0])) + torch.sin(torch.sin(80 * x[1])))
    x0 = torch.tensor(x0 if x0 is not None else [7.5, 7.5], dtype=DTYPE, device=DEVICE)
    return {"func": func, "x0": x0, "minimum": np.array([-0.02440307923, 0.2106124261]), "optimal_value": -3.306868647, "domain": [(-10.0, 10.0), (-10.0, 10.0)], "levels": 90, "dimensions": 2, "threshold": get_threshold(-3.306868647)}

def get_griewank(dim, x0=None):
    func = lambda x: 1 + torch.sum(x ** 2) / 4000 - torch.prod(torch.cos(x / torch.sqrt(torch.arange(1, x.size(0) + 1, dtype=DTYPE, device=x.device))))
    x0 = torch.tensor(x0 if x0 is not None else [-75] * dim, dtype=DTYPE, device=DEVICE)
    return {"func": func, "x0": x0, "minimum": np.zeros(dim), "optimal_value": 0.0, "domain": _maybe_domain(((-100.0, 100.0), (-100.0, 100.0)), dim), "levels": 90 if dim == 2 else None, "dimensions": dim, "threshold": get_threshold(0.0)}

SCALABLE_FUNCS = {"Rosenbrock": get_rosenbrock, "Rastrigin": get_rastrigin, "Ackley": get_ackley, "Sphere": get_sphere, "Plateau": get_plateau, "XinSheYang": get_xin_she_yang, "Salomon": get_salomon, "Schwefel": get_schwefel, "Weierstrass": get_weierstrass, "Pinter": get_pinter, "Alpine": get_alpine, "Griewank": get_griewank}
FIXED_2D_FUNCS = {"Beale": get_beale, "Himmelblau": get_himmelblau, "Goldstein_price": get_goldstein_price, "Levy": get_levy, "Schaffer": get_schaffer, "Holdertable": get_holdertable, "Carrom": get_carrom, "Trefethen": get_trefethen}

TEST_FUNCS = {}
FUNCTION_ORDER = []

ORDER_SCALABLE = ["Ackley", "Rastrigin", "Rosenbrock", "Sphere", "Plateau",
                  "XinSheYang", "Salomon", "Schwefel", "Weierstrass", "Pinter", "Alpine", "Griewank"]
ORDER_FIXED_2D = ["Beale", "Himmelblau", "Goldstein_price", "Levy",
                  "Schaffer", "Holdertable", "Carrom", "Trefethen"]

ALL_DIMENSIONS = [2] + TEST_DIMENSIONS

for dim in ALL_DIMENSIONS:
    if dim == 2:
        for name in ORDER_SCALABLE:
            if name in SCALABLE_FUNCS:
                TEST_FUNCS[name] = SCALABLE_FUNCS[name](2)
                FUNCTION_ORDER.append(name)

        for name in ORDER_FIXED_2D:
            if name in FIXED_2D_FUNCS:
                TEST_FUNCS[name] = FIXED_2D_FUNCS[name](2)
                FUNCTION_ORDER.append(name)
    else:
        for name in ORDER_SCALABLE:
            if name in SCALABLE_FUNCS:
                key = f"{name}{dim}D"
                TEST_FUNCS[key] = SCALABLE_FUNCS[name](dim)
                FUNCTION_ORDER.append(key)

ZONES_2D = {
    "Ackley": {"type": "red", "zones": [{"center": [0, 0], "radius": 4}]},
    "Alpine": {"type": "green", "zones": [{"bounds": [(-10, -5), (5, 10)], "weight": 0.25}, {"bounds": [(5, 10), (5, 10)], "weight": 0.25}, {"bounds": [(-10, -5), (-10, -5)], "weight": 0.25}, {"bounds": [(5, 10), (-10, -5)], "weight": 0.25}]},
    "Beale": {"type": "green", "zones": [{"bounds": [(-4.5, -2), (3, 4.5)], "weight": 0.5}, {"bounds": [(-4.5, -2), (-4.5, -3)], "weight": 0.5}]},
    "Weierstrass": {"type": "red", "zones": [{"center": [0, 0], "radius": 1.8, "shape": "square"}]},
    "Goldstein_price": {"type": "green", "zones": [{"bounds": [(-4, 4), (3, 4)], "weight": 0.4}, {"bounds": [(3, 4), (-4, -3)], "weight": 0.3}, {"bounds": [(-4, -3.5), (-4, -1.5)], "weight": 0.3}]},
    "Griewank": {"type": "red", "zones": [{"center": [0, 0], "radius": 80}]},
    "Carrom": {"type": "green", "zones": [{"bounds": [(-2.5, 2.5), (-2.5, 2.5)], "weight": 1.0}]},
    "XinSheYang": {"type": "green", "zones": [{"bounds": [(-2 * math.pi, -4), (4, 2 * math.pi)], "weight": 0.25}, {"bounds": [(4, 2 * math.pi), (4, 2 * math.pi)], "weight": 0.25}, {"bounds": [(-2 * math.pi, -4), (-2 * math.pi, -4)], "weight": 0.25}, {"bounds": [(4, 2 * math.pi), (-2 * math.pi, -4)], "weight": 0.25}]},
    "Pinter": {"type": "green", "zones": [{"bounds": [(-10, 10), (7.5, 10)], "weight": 0.5}, {"bounds": [(-10, 10), (-10, -7.5)], "weight": 0.5}]},
    "Plateau": {"type": "green", "zones": [{"bounds": [(-5, 5), (4, 5)], "weight": 0.25}, {"bounds": [(-5, 5), (-5, -4)], "weight": 0.25}, {"bounds": [(-5, -4), (-4, 4)], "weight": 0.25}, {"bounds": [(4, 5), (-4, 4)], "weight": 0.25}]},
    "Rastrigin": {"type": "red", "zones": [{"center": [0, 0], "radius": 3}]},
    "Rosenbrock": {"type": "green", "zones": [{"bounds": [(-2, -1), (2.5, 3)], "weight": 1.0}]},
    "Salomon": {"type": "red", "zones": [{"center": [0, 0], "radius": 15}]},
    "Trefethen": {"type": "red", "zones": [{"center": [-0.02440307923, 0.2106124261], "radius": 8}]},
    "Himmelblau": {"type": "green", "zones": [{"center": [0, 0], "radius": 1, "shape": "circle"}]},
    "Holdertable": {"type": "green", "zones": [{"bounds": [(-2, 2), (-2, 2)], "weight": 1.0}]},
    "Schwefel": {"type": "green", "zones": [{"bounds": [(-500, -200), (-500, -200)], "weight": 1.0}]},
    "Sphere": {"type": "red", "zones": [{"center": [0, 0], "radius": 4}]},
    "Levy": {"type": "green", "zones": [{"bounds": [(-2.5, -1.5), (3.5, 4.3)], "weight": 0.25}, {"bounds": [(3, 3.5), (3.5, 4.3)], "weight": 0.25}, {"bounds": [(-2.5, -0.5), (-3.3, -2.5)], "weight": 0.25}, {"bounds": [(2.5, 3.5), (-3.3, -2.5)], "weight": 0.25}]},
    "Schaffer": {"type": "green", "zones": [{"bounds": [(7.5, 10), (7.5, 10)], "weight": 0.125}, {"bounds": [(-10, -7.5), (7.5, 10)], "weight": 0.125}, {"bounds": [(7.5, 10), (-10, -7.5)], "weight": 0.125}, {"bounds": [(-10, -7.5), (-10, -7.5)], "weight": 0.125}, {"bounds": [(-2, 2), (9, 10)], "weight": 0.125}, {"bounds": [(-2, 2), (-10, -9)], "weight": 0.125}, {"bounds": [(-10, -9), (-2, 2)], "weight": 0.125}, {"bounds": [(9, 10), (-2, 2)], "weight": 0.125}]}
}