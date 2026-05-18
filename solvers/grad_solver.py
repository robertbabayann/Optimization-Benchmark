"""
Gradient-Based Optimizer Benchmark Runner

Handles the tuning and execution of gradient-based optimization algorithms
on classical test functions. Supports adaptive LR tuning via Optuna,
closure-based step execution, learning rate scheduling, and robust error handling.

Key Components:
- optimize_grad(): Core loop with gradient noise, closure & scheduler
- find_best_lr(): Optuna-based learning rate search
- run_grad_benchmark(): Task orchestration, result logging & plotting

Features:
- Automatic nn.Module wrapping for AdamMini
- ScheduleFree & Prodigy compatibility (scheduler exclusion)
- Strict budget control & JSON result serialization
"""

import time
import zlib
import os
import numpy as np
import torch
import torch.nn as nn
import optuna
from pytorch_optimizer import (SGD, RMSprop, Adam, NAdam, Yogi,
                               Ranger21, AdamW, AdaBelief, DiffGrad, Lamb,
                               Adan, Lion, Prodigy, MARS, Amos, AdamMini,
                               AdEMAMix, ADOPT, ScheduleFreeAdamW)
from tqdm import tqdm
from benchmarks.test_functions import TEST_FUNCS, ZONES_2D, FUNCTION_ORDER
from utils.utils import set_seed, save_json, coord_dist, load_results_from_json, generate_start_point
from utils.visualize import plot_sensitivity, plot_convergence, plot_contour, plot_violin, plot_success_rate, \
    plot_success_matrix

optuna.logging.set_verbosity(optuna.logging.WARNING)

DEVICE = torch.device("cpu")

OPTIMIZERS = [
    ("SGD", SGD, {}),
    ("NAG", SGD, {'momentum': 0.9, 'nesterov': True}),
    ("RMSprop", RMSprop, {}),
    ("Adam", Adam, {}),
    ("NAdam", NAdam, {}),
    ("Yogi", Yogi, {}),
    ("Ranger21", Ranger21, {}),
    ("AdamW", AdamW, {}),
    ("AdaBelief", AdaBelief, {}),
    ("DiffGrad", DiffGrad, {}),
    ("Lamb", Lamb, {}),
    ("Adan", Adan, {}),
    ("Lion", Lion, {}),
    ("Prodigy", Prodigy, {}),
    ("MARS", MARS, {}),
    ("Amos", Amos, {}),
    ("AdamMini", AdamMini, {}),
    ("AdEMAMix", AdEMAMix, {}),
    ("ADOPT", ADOPT, {}),
    ("ScheduleFreeAdamW", ScheduleFreeAdamW, {}),
]
ALGORITHM_ORDER = [opt[0] for opt in OPTIMIZERS]


class OptimizationWrapper(nn.Module):
    def __init__(self, x_init):
        super().__init__()
        self.x = nn.Parameter(x_init.clone().detach())

    def forward(self):
        return self.x


def optimize_grad(func_config, x_init, optimizer_class, lr, num_steps, noise=0.0, **opt_kwargs):
    func = func_config['func']
    opt_val = func_config['optimal_value']
    x = x_init.to(DEVICE).clone().detach().requires_grad_(True)
    threshold = func_config.get('threshold', 0.0)

    is_adam_mini = optimizer_class is AdamMini
    is_ranger21 = optimizer_class is Ranger21
    is_schedule_free = optimizer_class is ScheduleFreeAdamW
    is_prodigy = optimizer_class is Prodigy

    init_kwargs = {**opt_kwargs}
    if is_ranger21:
        init_kwargs["num_iterations"] = num_steps

    if is_adam_mini:
        import torch.nn as nn
        class SimpleModel(nn.Module):
            def __init__(self, param): super().__init__(); self.param = nn.Parameter(param)
            def forward(self): return self.param
        model = SimpleModel(x)
        optimizer = optimizer_class(model, lr=lr, **init_kwargs)
        x = model.param
    else:
        optimizer = optimizer_class([x], lr=lr, **init_kwargs)

    use_scheduler = not (is_schedule_free or is_prodigy)
    if use_scheduler:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=20)

    def closure():
        optimizer.zero_grad()
        loss = func(x)
        loss.backward()
        if noise > 0:
            with torch.no_grad():
                x.grad.add_(torch.randn_like(x) * noise)
        return loss

    with torch.no_grad():
        gap = abs(func(x).item() - opt_val)
    traj, gaps = [x.detach().cpu().numpy().copy()], [gap]
    start = time.perf_counter()

    for step in range(num_steps):
        try:
            if is_schedule_free: optimizer.train()
            optimizer.step(closure)
            if is_schedule_free: optimizer.eval()

            traj.append(x.detach().cpu().numpy().copy())
            with torch.no_grad():
                current_gap = abs(func(x).item() - opt_val)
            gaps.append(current_gap)

            if current_gap < threshold: break
            if use_scheduler: scheduler.step(current_gap)

        except (torch._C._LinAlgError, RuntimeError) as e:
            if "linalg" in str(e) or "singular" in str(e) or "converge" in str(e) or "does not require grad" in str(e):
                traj.append(x.detach().cpu().numpy().copy())
                with torch.no_grad(): gaps.append(abs(func(x).item() - opt_val))
                break
            else: raise

    return np.array(traj), np.array(gaps), time.perf_counter() - start


def find_best_lr(test_name, dim, optimizer_class, num_steps, n_seeds, seed, opt_kwargs=None):
    if opt_kwargs is None:
        opt_kwargs = {}
    func_config = TEST_FUNCS[test_name]

    tuning_seeds = [seed + 100 + i for i in range(n_seeds)]
    starts = [generate_start_point(test_name, dim, TEST_FUNCS, ZONES_2D).to(DEVICE) for _ in tuning_seeds]

    history = {}

    def objective(trial):
        lr = trial.suggest_float("lr", 1e-6, 10.0, log=True)
        gaps_for_lr = []
        for i, x0 in enumerate(starts):
            set_seed(tuning_seeds[i])
            try:
                _, gaps, _ = optimize_grad(func_config, x0, optimizer_class, lr, num_steps, **opt_kwargs)
                final = gaps[-1]
                gaps_for_lr.append(final if np.isfinite(final) else 1e20)
            except (torch._C._LinAlgError, RuntimeError, ValueError):
                gaps_for_lr.append(1e20)
        avg_loss = float(np.median(gaps_for_lr))
        history[f"{lr:.2e}"] = avg_loss
        return avg_loss

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=30, show_progress_bar=False)
    return study.best_params["lr"], history


def run_grad_benchmark(config, custom_opts=None, compare_mode=False):
    funcs = FUNCTION_ORDER if config.functions == ['all'] else config.functions
    std_opts_all = OPTIMIZERS if config.algorithms == ['all'] else [o for o in OPTIMIZERS if o[0] in config.algorithms]

    subfolder = "grad_results"
    full_res_path = os.path.join(config.results_dir, subfolder)
    loaded_summary = load_results_from_json(full_res_path)
    opts_to_run = []

    if custom_opts:
        opts_to_run.extend(custom_opts)

    if compare_mode:
        missing_tasks = []
        for fname in funcs:
            dim = TEST_FUNCS[fname]["dimensions"]
            for opt in std_opts_all:
                if not any(f_s == fname and o_s == opt[0] and d_s == dim for f_s, o_s, d_s, _, _ in loaded_summary):
                    missing_tasks.append(f"{fname} ({dim}D) - {opt[0]}")
        if missing_tasks:
            print("\nSome standard results are missing for comparison:")
            for t in missing_tasks[:5]:
                print(f" - {t}")
            if len(missing_tasks) > 5:
                print(f" ... and {len(missing_tasks) - 5} more.")
            choice = input("Run missing tests now? (y/n): ").strip().lower()
            if choice == 'y':
                opts_to_run.extend(std_opts_all)
            else:
                print("Skipping missing standard tests. Comparison might be incomplete.")
    else:
        opts_to_run.extend(std_opts_all)

    unique_opts = []
    seen = set()
    for o in opts_to_run:
        if o[0] not in seen:
            unique_opts.append(o)
            seen.add(o[0])
    opts_to_run = unique_opts

    full_order = ALGORITHM_ORDER + [o[0] for o in (custom_opts or [])]

    if not opts_to_run:
        print("Nothing new to run. Generating plots...")
    else:
        total = len(funcs) * len(opts_to_run) * (1 + config.n_restarts)
        with tqdm(total=total, desc="Gradient Benchmark") as pbar:
            for fname in funcs:
                test = TEST_FUNCS[fname]
                dim = test["dimensions"]
                set_seed(config.seed + zlib.adler32(fname.encode()) % 10000)
                rand_x0s = [generate_start_point(fname, dim, TEST_FUNCS, ZONES_2D).to(DEVICE) for _ in
                            range(config.n_restarts)]

                for opt_name, opt_cls, opt_kw in opts_to_run:
                    is_done = any(
                        f_s == fname and o_s == opt_name and d_s == dim for f_s, o_s, d_s, _, _ in loaded_summary)
                    if is_done:
                        pbar.update(1 + config.n_restarts)
                        continue

                    try:
                        lr_ref, hist = find_best_lr(fname, dim, opt_cls, config.num_steps_find, config.n_tuning_seeds,
                                                    config.seed, opt_kw)

                        if config.plot_individual:
                            plot_sensitivity(hist, fname, opt_name, dim, config.results_dir, subfolder, "Learning Rate")

                        traj_ref, gaps_ref, t_ref = optimize_grad(test, test["x0"].to(DEVICE), opt_cls, lr_ref,
                                                                  config.num_steps_final, config.grad_noise, **opt_kw)
                        pbar.update(1)
                        pbar.set_postfix(func=fname, opt=opt_name, gap=f"{gaps_ref[-1]:.2e}")

                        if config.plot_individual:
                            plot_convergence(gaps_ref, fname, opt_name, lr_ref, dim, config.results_dir, subfolder)

                        best_gaps, total_time = [], 0
                        for i in range(config.n_restarts):
                            try:
                                _, g, t = optimize_grad(test, rand_x0s[i], opt_cls, lr_ref, config.num_steps_final,
                                                        config.grad_noise, **opt_kw)
                                best_gaps.append(g[-1])
                                total_time += t
                            except (torch._C._LinAlgError, RuntimeError, ValueError):
                                best_gaps.append(1e20)
                            pbar.update(1)

                        if dim == 2 and config.plot_individual:
                            plot_contour(fname, traj_ref, opt_name, lr_ref, dim, config.results_dir, subfolder)

                        s_runs = np.sum(np.array(best_gaps) < test['threshold'])
                        trajectory_to_save = traj_ref.tolist() if dim == 2 else []

                        data = {
                            "function": fname, "optimizer": opt_name, "dimensions": dim,
                            "metrics": {
                                "tuning_metrics": {"best_lr": float(lr_ref), "history": hist},
                                "final_run_metrics": {
                                    "time_avg": total_time / config.n_restarts if config.n_restarts > 0 else 0.0,
                                    "best_gap": float(gaps_ref[-1]),
                                    "dist_opt": float(coord_dist(traj_ref[-1], test["minimum"])),
                                    "restart_losses": best_gaps,
                                    "convergence": gaps_ref.tolist()},
                                "success_metrics": {"threshold": test['threshold'], "successful": int(s_runs),
                                                    "total": int(len(best_gaps))}
                            }
                        }
                        if dim == 2:
                            data["metrics"]["final_run_metrics"]["trajectory"] = trajectory_to_save

                        save_json(data, fname, opt_name, dim, config.results_dir, subfolder)
                        plot_success_matrix(loaded_summary, f"{dim}D", config.results_dir, subfolder, full_order)
                        loaded_summary = [x for x in loaded_summary if
                                          not (x[0] == fname and x[1] == opt_name and x[2] == dim)]
                        loaded_summary.append((fname, opt_name, dim, best_gaps, lr_ref))
                    except Exception as e:
                        print(f"\nError with {fname} - {opt_name}: {e}")
                        pbar.update(1 + config.n_restarts)

    funcs_processed = set([(x[0], x[2]) for x in loaded_summary if x[0] in funcs])
    for fname, dim in funcs_processed:
        plot_violin(loaded_summary, fname, config.n_restarts, dim, config.results_dir, subfolder, full_order)
        plot_success_rate(loaded_summary, fname, config.n_restarts, dim, config.results_dir, subfolder, full_order)

    dims_processed = set([x[2] for x in loaded_summary])
    for dim in dims_processed:
        plot_success_matrix(loaded_summary, f"{dim}D", config.results_dir, subfolder, full_order)