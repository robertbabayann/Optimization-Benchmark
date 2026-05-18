"""
Optimization Benchmark - Main run program

Interactive CLI orchestrator for running gradient-based and metaheuristic
optimization benchmarks. Manages configuration, dispatches solver runs,
triggers analysis, and rebuilds visualizations.

Key Features:
- Interactive mode selection (Run, Analyze, Rebuild Plots)
- Dynamic function & dimension preparation
- Custom optimizer loading from external directories
- Timestamped result directories for experiment tracking

Usage:
    $ python main.py
    Follow the interactive prompts to configure and launch benchmarks.

Dependencies:
- torch, pytorch_optimizer, mealpy, optuna, numpy, pandas
- Custom modules: solvers/, benchmarks/, utils/
"""

import os
import datetime
from torch.optim import Optimizer as TorchOptimizer
from solvers.grad_solver import run_grad_benchmark
from solvers.meta_solver import run_meta_benchmark
from utils.utils import load_custom_optimizers
from utils.analyze import analyze_all_results
from utils.visualize import rebuild_all_plots


class Config:
    def __init__(self):
        self.functions = ['all']
        self.algorithms = ['all']
        self.target_dims = ['all']
        self.results_dir = 'results'
        self.num_steps_final = 5000
        self.num_steps_find = 1000
        self.n_restarts = 100
        self.seed = 52
        self.n_tuning_seeds = 5
        self.device = 'cpu'
        self.grad_noise = 0.0
        self.pop_tuning_grid = [10, 20, 30, 40, 50, 80, 100]
        self.plot_individual = True


def get_timestamp_dir(base_root="results"):
    os.makedirs(base_root, exist_ok=True)
    ts = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    return os.path.join(base_root, f"bench_{ts}")


def select_existing_dir(base_root="results"):
    if not os.path.exists(base_root):
        print(f"Directory '{base_root}' does not exist.")
        return None
    dirs = [d for d in os.listdir(base_root) if os.path.isdir(os.path.join(base_root, d))]
    dirs.sort(reverse=True)
    if not dirs:
        print(f"No previous benchmark results found in '{base_root}'.")
        return None
    print("\nSelect a benchmark run:")
    for i, d in enumerate(dirs):
        print(f"{i + 1}. {d}")
    while True:
        try:
            choice = input("Select number: ").strip()
            idx = int(choice) - 1
            if 0 <= idx < len(dirs):
                return os.path.join(base_root, dirs[idx])
            print("Invalid number.")
        except ValueError:
            print("Enter a number.")


def prepare_test_functions(requested_funcs, requested_dims):
    from benchmarks.test_functions import SCALABLE_FUNCS, FIXED_2D_FUNCS, TEST_FUNCS, TEST_DIMENSIONS
    final_list = []
    if requested_funcs == ['all']:
        scalable_names = list(SCALABLE_FUNCS.keys())
        fixed_names = list(FIXED_2D_FUNCS.keys())
    else:
        scalable_names = [f for f in requested_funcs if f in SCALABLE_FUNCS]
        fixed_names = [f for f in requested_funcs if f in FIXED_2D_FUNCS]
    if requested_dims == ['all']:
        target_dims = [2] + TEST_DIMENSIONS
    else:
        target_dims = sorted([int(d) for d in requested_dims])
    print(f"\nPreparing tests for dimensions: {target_dims}...")
    for dim in target_dims:
        if dim == 2:
            for name in scalable_names:
                if name not in TEST_FUNCS:
                    TEST_FUNCS[name] = SCALABLE_FUNCS[name](2)
                final_list.append(name)
            for name in fixed_names:
                if name not in TEST_FUNCS:
                    TEST_FUNCS[name] = FIXED_2D_FUNCS[name](2)
                final_list.append(name)
        else:
            for name in scalable_names:
                key = f"{name}{dim}D"
                if key not in TEST_FUNCS:
                    try:
                        TEST_FUNCS[key] = SCALABLE_FUNCS[name](dim)
                    except Exception as e:
                        print(f"Warning: Could not generate {key}: {e}")
                        continue
                final_list.append(key)
    return final_list


def interactive_mode():
    print("\nOptimization Benchmark:")
    print("1. Run Benchmark")
    print("2. Analyze Results")
    print("3. Rebuild Plots")
    l1_choice = input("Select: ").strip()

    cfg = Config()

    if l1_choice in ["2", "3"]:
        target_dir = select_existing_dir()
        if not target_dir: return
        cfg = Config()
        cfg.results_dir = target_dir
        if l1_choice == "2":
            analyze_all_results(cfg.results_dir)
        else:
            rebuild_all_plots(cfg.results_dir)
        return

    if l1_choice != "1": return

    print("\nBenchmark Type:")
    print("1. Gradient-based")
    print("2. Metaheuristics")
    print("3. Both")
    l2_choice = input("Select: ").strip()

    custom_grad_opts = []
    custom_meta_opts = []
    compare_mode = False

    print("\nRun Strategy:")
    print("1. New Test")
    print("2. Load and complete existing Test")
    l3_choice = input("Select: ").strip()

    if l3_choice == "1":
        cfg.results_dir = get_timestamp_dir()
        print(f"\nCreated new results directory: {cfg.results_dir}")
        compare_mode = False
    elif l3_choice == "2":
        existing_dir = select_existing_dir()
        if not existing_dir: return
        cfg.results_dir = existing_dir
        compare_mode = True
        print(f"\nUsing existing results from: {cfg.results_dir}")

    if l2_choice in ["1", "3"]:
        custom_grad_opts = load_custom_optimizers("custom_optims/grad_optimizers", TorchOptimizer)
        if custom_grad_opts: print(f"Loaded {len(custom_grad_opts)} custom gradient optimizers.")
    if l2_choice in ["2", "3"]:
        custom_meta_opts = load_custom_optimizers("custom_optims/meta_optimizers", "mealpy")
        if custom_meta_opts: print(f"Loaded {len(custom_meta_opts)} custom meta optimizers.")

    print("\nConfiguration:")
    print("1. Basic")
    print("2. Advanced")
    l4_choice = input("Select: ").strip()

    if l4_choice in ["1", "2"]:
        f_in = input("Functions (comma separated or 'all') [def. all]: ").strip()
        if f_in and f_in != 'all':
            cfg.functions = [x.strip() for x in f_in.split(',')]
        else:
            cfg.functions = ['all']
        d_in = input("Dimensions (comma separated, e.g. '2, 10, 50' or 'all') [def. all]: ").strip()
        if d_in and d_in != 'all':
            cfg.target_dims = [x.strip() for x in d_in.split(',')]
        else:
            cfg.target_dims = ['all']
        msg = "Algorithms (comma separated or 'all') [def. all]: "
        a_in = input(msg).strip()
        if a_in and a_in != 'all': cfg.algorithms = [x.strip() for x in a_in.split(',')]
        cfg.functions = prepare_test_functions(cfg.functions, cfg.target_dims)
        print(f"Tests to run ({len(cfg.functions)}): {cfg.functions}")

    if l4_choice == "2":
        res = input(f"Restarts [def. {cfg.n_restarts}]: ").strip()
        if res: cfg.n_restarts = int(res)
        steps = input(f"Steps/Evals [def. {cfg.num_steps_final}]: ").strip()
        if steps: cfg.num_steps_final = int(steps); cfg.num_steps_find = int(steps)
        seed = input(f"Seed [def. {cfg.seed}]: ").strip()
        if seed: cfg.seed = int(seed)
        if l2_choice == "1":
            gn = input(f"Grad Noise [def. {cfg.grad_noise}]: ").strip()
            if gn: cfg.grad_noise = float(gn)

    print("\nPlotting:")
    l5_choice = input("Build individual plots? (y/n): ").strip()
    cfg.plot_individual = (l5_choice == "y")

    if l2_choice in ["1", "3"]:
        print("\nStarting Gradient Benchmark:")
        run_grad_benchmark(cfg, custom_grad_opts, compare_mode)
    if l2_choice in ["2", "3"]:
        print("\nStarting Meta Benchmark:")
        run_meta_benchmark(cfg, custom_meta_opts, compare_mode)

    print(f"\nAll tasks finished. Results saved in: {cfg.results_dir}")


if __name__ == "__main__":
    interactive_mode()