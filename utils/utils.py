"""
Core Utilities for Optimization Benchmark

Provides foundational helper functions for seeding, I/O, custom optimizer
loading, distance calculation, bound construction, and initialization
generation. Used across solvers, analyzers, and plotters.

Key Features:
- Deterministic seeding (random, numpy, torch)
- Robust JSON loading/saving with nested directory creation
- Dynamic custom optimizer discovery via inspect & importlib
- Smart start point/population generation with zone-aware exclusion
- Coordinate distance calculation (supports multiple minima)
"""

import os
import sys
import random
import json
import math
import importlib.util
import inspect
import numpy as np
import torch

DTYPE = torch.float32
DEVICE = torch.device("cpu")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def save_json(data, func_name, opt_name, dim, root, subfolder):
    path = os.path.join(root, subfolder, f"{dim}D", func_name, "metrics")
    os.makedirs(path, exist_ok=True)
    with open(os.path.join(path, f"{opt_name}.json"), 'w') as f:
        json.dump(data, f, indent=2)


def load_results_from_json(results_dir):
    summary_full = []
    if not os.path.exists(results_dir):
        return summary_full
    for root, dirs, files in os.walk(results_dir):
        for file in files:
            if file.endswith('.json'):
                try:
                    with open(os.path.join(root, file), 'r') as f:
                        data = json.load(f)
                    func = data['function']
                    opt = data['optimizer']
                    dim = data['dimensions']
                    if 'metrics' in data and 'final_run_metrics' in data['metrics']:
                        losses = data['metrics']['final_run_metrics']['restart_losses']
                        tuning = data['metrics']['tuning_metrics']
                        param = tuning.get('best_lr', tuning.get('best_pop_size', 0))
                    else:
                        losses = data['restart_losses']
                        param = data.get('learning_rate', data.get('population_size', 0))
                    summary_full.append((func, opt, dim, losses, param))
                except Exception:
                    continue
    return summary_full


def load_custom_optimizers(folder_path, type_check):
    custom_opts = []
    if not os.path.exists(folder_path):
        return custom_opts
    for file in os.listdir(folder_path):
        if file.endswith(".py") and not file.startswith("__"):
            path = os.path.join(folder_path, file)
            spec = importlib.util.spec_from_file_location(file[:-3], path)
            mod = importlib.util.module_from_spec(spec)
            sys.modules[file[:-3]] = mod
            spec.loader.exec_module(mod)
            for name, obj in inspect.getmembers(mod):
                if type_check == "mealpy":
                    if inspect.isclass(obj) and hasattr(obj, "solve"):
                        custom_opts.append((name, obj))
                else:
                    if inspect.isclass(obj) and obj is not type_check and issubclass(obj, type_check):
                        custom_opts.append((name, obj, {}))
    return custom_opts


def coord_dist(point, minimums):
    point = np.array(point)
    minimums = np.array(minimums)
    if minimums.ndim == 2:
        return float(np.sqrt(np.min(np.sum((point - minimums) ** 2, axis=1))))
    else:
        return float(np.sqrt(np.sum((point - minimums) ** 2)))


def build_bounds(dom, dim):
    if dom is None:
        return [-10.0] * dim, [10.0] * dim
    if len(dom) == dim:
        return [d[0] for d in dom], [d[1] for d in dom]
    return [dom[0][0]] * dim, [dom[0][1]] * dim


def get_redzone_radius(dim, func_name, test_funcs):
    if not func_name or func_name not in test_funcs:
        return 1.0

    d = test_funcs[func_name]['domain']

    if len(d) == dim:
        side_lengths = [b[1] - b[0] for b in d]
    else:
        side_lengths = [d[0][1] - d[0][0]] * dim

    avg_side = sum(side_lengths) / len(side_lengths)

    return 0.15 * avg_side


def generate_start_point(func_name, dim, test_funcs, zones_2d):
    test_config = test_funcs[func_name]
    domain = test_config['domain']
    max_attempts = 10000

    if dim == 2 and func_name in zones_2d:
        zone_config = zones_2d[func_name]

        if zone_config["type"] == "green":
            zones = zone_config["zones"]
            weights = np.array([zone.get("weight", 1.0) for zone in zones])
            weights /= np.sum(weights)
            selected_zone = zones[np.random.choice(len(zones), p=weights)]

            if "bounds" in selected_zone:
                x_b, y_b = selected_zone["bounds"]
                return torch.tensor([np.random.uniform(*x_b), np.random.uniform(*y_b)],
                                    dtype=DTYPE, device=DEVICE)
            elif "center" in selected_zone:
                c, r = selected_zone["center"], selected_zone["radius"]
                angle = np.random.uniform(0, 2 * math.pi)
                dist = r * np.sqrt(np.random.uniform(0, 1))
                return torch.tensor([c[0] + dist * np.cos(angle), c[1] + dist * np.sin(angle)],
                                    dtype=DTYPE, device=DEVICE)
        else:
            for _ in range(max_attempts):
                p = np.array([np.random.uniform(*domain[0]), np.random.uniform(*domain[1])])
                valid = True
                for zone in zone_config["zones"]:
                    c, r = np.array(zone["center"]), zone["radius"]
                    if zone.get("shape") == "square":
                        if abs(p[0] - c[0]) <= r and abs(p[1] - c[1]) <= r:
                            valid = False
                            break
                    else:
                        if np.linalg.norm(p - c) <= r:
                            valid = False
                            break
                if valid:
                    return torch.tensor(p, dtype=DTYPE, device=DEVICE)

            print(f"Warning: Could not find valid red-zone point for {func_name}, using fallback")
            if len(domain) == 2:
                return torch.tensor([(domain[0][0] + domain[0][1]) / 2,
                                     (domain[1][0] + domain[1][1]) / 2],
                                    dtype=DTYPE, device=DEVICE)
    else:
        min_pts = test_config['minimum']
        centers = min_pts if isinstance(min_pts, list) else [min_pts]
        centers = [np.pad(np.array(c), (0, max(0, dim - len(c))), 'constant') for c in centers]
        exc_rad = get_redzone_radius(dim, func_name, test_funcs)

        for _ in range(max_attempts):
            if len(domain) == dim:
                p = np.array([np.random.uniform(*d) for d in domain])
            else:
                p = np.array([np.random.uniform(*domain[0]) for _ in range(dim)])

            if all(np.linalg.norm(p - c) > exc_rad for c in centers):
                return torch.tensor(p, dtype=DTYPE, device=DEVICE)

        print(f"Warning: Could not find valid point for {func_name}, using domain center")
        if len(domain) == dim:
            return torch.tensor([(d[0] + d[1]) / 2 for d in domain], dtype=DTYPE, device=DEVICE)
        else:
            return torch.tensor([(domain[0][0] + domain[0][1]) / 2 for _ in range(dim)],
                                dtype=DTYPE, device=DEVICE)


def generate_start_population(func_name, dim, pop_size, test_funcs, zones_2d):
    return np.array([generate_start_point(func_name, dim, test_funcs, zones_2d).cpu().numpy()
                     for _ in range(pop_size)])