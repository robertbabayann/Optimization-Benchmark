"""
Metaheuristic Optimizer Benchmark Runner

Manages the tuning and execution of population-based optimization algorithms
via the mealpy framework. Controls evaluation budgets, population sizing,
and termination conditions.

Key Components:
- optimize_meta(): Core execution loop with evaluation counting
- find_best_pop(): Grid-based population size tuning
- run_meta_benchmark(): Task orchestration, result logging & plotting

Features:
- Strict evaluation budget control (num_eval // pop_size)
- Automatic canonical pop_size for CMA-ES
- mealpy v3 Agent-to-numpy conversion for downstream compatibility
- Robust fallback for trajectory & population data extraction
"""

import time
import zlib
import os
import numpy as np
import torch
import traceback
from tqdm import tqdm
from mealpy.swarm_based import PSO, GWO, WOA, HHO, SSA, HGS
from mealpy.evolutionary_based import GA, DE, ES
from mealpy.human_based import TLO, BSO
from mealpy.math_based import AOA, GBO
from mealpy.physics_based import SA, WDO, CDO, ESO
from mealpy.bio_based import IWO, VCS
from mealpy.system_based import GCO, AEO
from mealpy import FloatVar, Termination
from benchmarks.test_functions import TEST_FUNCS, ZONES_2D, FUNCTION_ORDER
from utils.utils import (set_seed, save_json, coord_dist, build_bounds, load_results_from_json,
                         generate_start_population)
from utils.visualize import plot_sensitivity, plot_convergence, plot_contour, plot_violin, plot_success_rate, \
    plot_success_matrix

import warnings

warnings.filterwarnings("ignore", category=RuntimeWarning, module="mealpy")

DTYPE = torch.float32
DEVICE = torch.device("cpu")

OPTIMIZERS = [
    ("SA", SA.OriginalSA), ("GA", GA.BaseGA), ("PSO", PSO.OriginalPSO),
    ("DE", DE.OriginalDE), ("IWO", IWO.OriginalIWO), ("TLO", TLO.OriginalTLO),
    ("BSO", BSO.OriginalBSO), ("WDO", WDO.OriginalWDO), ("GWO", GWO.OriginalGWO),
    ("WOA", WOA.OriginalWOA), ("HHO", HHO.OriginalHHO), ("AEO", AEO.OriginalAEO),
    ("SSA", SSA.OriginalSSA), ("GBO", GBO.OriginalGBO), ("AOA", AOA.OriginalAOA),
    ("VCS", VCS.OriginalVCS), ("GCO", GCO.OriginalGCO), ("HGS", HGS.OriginalHGS),
    ("CDO", CDO.OriginalCDO), ("ESO", ESO.OriginalESO), ("CMA-ES", ES.CMA_ES), ("ES", ES.OriginalES)
]
ALGORITHM_ORDER = [opt[0] for opt in OPTIMIZERS]


def optimize_meta(func_config, alg_cls, pop_size, num_eval, lb, ub, dim, func_name):
    func = func_config['func']
    opt_val = func_config['optimal_value']

    is_sa = alg_cls is SA.OriginalSA
    is_cma_es = alg_cls is ES.CMA_ES

    if is_sa:
        pop_size = 2
        epochs = num_eval // pop_size
    else:
        if is_cma_es:
            pop_size = 4 + int(3 * np.log(max(dim, 2)))
        epochs = max(1, num_eval // pop_size)

    eval_count = 0
    def obj(sol):
        nonlocal eval_count
        eval_count += 1
        return float(func(torch.tensor(sol, dtype=DTYPE, device=DEVICE)))

    problem = {
        "obj_func": obj,
        "bounds": FloatVar(lb=lb, ub=ub),
        "minmax": "min",
        "save_population": True,
        "log_to": None
    }

    termination = Termination(max_epoch=epochs)

    starts = generate_start_population(func_name, dim, pop_size, TEST_FUNCS, ZONES_2D)
    start = time.perf_counter()

    model = alg_cls(epoch=epochs, pop_size=pop_size)
    model.solve(problem, starting_solutions=starts, termination=termination)

    elapsed = time.perf_counter() - start
    raw = np.array(model.history.list_global_best_fit)
    raw = np.where(np.isnan(raw), np.inf, raw)

    if len(raw) == 0:
        raw = np.array([float('inf')])

    gaps = np.abs(raw - opt_val)

    def to_numpy(agent_or_array):
        if hasattr(agent_or_array, 'solution'):
            return np.asarray(agent_or_array.solution)
        return np.asarray(agent_or_array)

    best_pos = [to_numpy(a) for a in model.history.list_global_best]
    pops = [np.array([to_numpy(a) for a in pop]) for pop in model.history.list_population]

    return best_pos, gaps, pops, starts, elapsed, eval_count


def find_best_pop(func_config, alg_cls, num_eval, lb, ub, dim, n_seeds, seed, pop_grid, func_name):
    best_loss, best_pop, history = float("inf"), pop_grid[0], {}
    seeds = [seed + 200 + i for i in range(n_seeds)]

    is_sa = alg_cls is SA.OriginalSA

    for ps in pop_grid:
        try:
            if not is_sa and num_eval // ps < 1:
                continue
            losses = []
            for s in seeds:
                set_seed(s)
                _, l, _, _, _, _ = optimize_meta(func_config, alg_cls, ps, num_eval, lb, ub, dim, func_name)
                final_window = l[-min(10, len(l)):]
                losses.append(np.mean(final_window) if len(final_window) > 0 else np.min(l))
            avg = float(np.mean(losses))
            history[str(ps)] = avg
            if avg < best_loss:
                best_loss = avg
                best_pop = ps
        except:
            history[str(ps)] = float('inf')

    return best_pop, history


def run_meta_benchmark(config, custom_opts=None, compare_mode=False):
    funcs = FUNCTION_ORDER if config.functions == ['all'] else config.functions
    std_opts_all = OPTIMIZERS if config.algorithms == ['all'] else [o for o in OPTIMIZERS if o[0] in config.algorithms]

    subfolder = "meta_results"
    full_res_path = os.path.join(config.results_dir, subfolder)

    loaded_summary = load_results_from_json(full_res_path)
    opts_to_run = []

    if custom_opts:
        opts_to_run.extend(custom_opts)

    if compare_mode:
        missing_tasks = []
        for fname in funcs:
            dim = TEST_FUNCS[fname]["dimensions"]
            for opt_name, _ in std_opts_all:
                if not any(f_s == fname and o_s == opt_name and d_s == dim for f_s, o_s, d_s, _, _ in loaded_summary):
                    missing_tasks.append(f"{fname} ({dim}D) - {opt_name}")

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
                print("Skipping missing standard tests.")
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
        with tqdm(total=total, desc="Meta Benchmark") as pbar:
            for fname in funcs:
                test = TEST_FUNCS[fname]
                dim = test["dimensions"]
                test['name'] = fname
                lb, ub = build_bounds(test['domain'], dim)
                set_seed(config.seed + zlib.adler32(fname.encode()) % 10000)

                for opt_name, opt_cls in opts_to_run:
                    try:
                        if any(f_s == fname and o_s == opt_name and d_s == dim for f_s, o_s, d_s, _, _ in
                               loaded_summary):
                            pbar.update(1 + config.n_restarts)
                            continue

                        pop_ref, hist = find_best_pop(test, opt_cls, config.num_steps_find, lb, ub, dim,
                                                      config.n_tuning_seeds, config.seed, config.pop_tuning_grid, fname)

                        if config.plot_individual:
                            plot_sensitivity(hist, fname, opt_name, dim, config.results_dir, subfolder,
                                             "Population Size")

                        best_pos, losses_ref, pops, starts, t_ref, eval_cnt = optimize_meta(
                            test, opt_cls, pop_ref, config.num_steps_final, lb, ub, dim, fname)

                        pbar.update(1)
                        pbar.set_postfix(func=fname, opt=opt_name, gap=f"{np.min(losses_ref):.2e}", evals=f"{eval_cnt}")

                        if dim == 2 and config.plot_individual:
                            plot_contour(fname, best_pos, opt_name, pop_ref, dim, config.results_dir, subfolder, pops,
                                         starts)

                        if config.plot_individual:
                            plot_convergence(losses_ref, fname, opt_name, pop_ref, dim, config.results_dir, subfolder)

                        best_gaps, total_time = [], 0
                        for i in range(config.n_restarts):
                            _, l, _, _, elapsed, _ = optimize_meta(test, opt_cls, pop_ref, config.num_steps_final, lb,
                                                                   ub, dim, fname)
                            best_gaps.append(float(np.min(l)))
                            total_time += elapsed
                            pbar.update(1)

                        s_runs = np.sum(np.array(best_gaps) < test['threshold'])
                        traj = [np.asarray(a).tolist() for a in best_pos]
                        trajectory_to_save = traj if dim == 2 else []

                        data = {
                            "function": fname, "optimizer": opt_name, "dimensions": dim,
                            "metrics": {
                                "tuning_metrics": {"best_pop_size": int(pop_ref), "history": hist},
                                "final_run_metrics": {
                                    "time_avg": total_time / config.n_restarts,
                                    "best_gap": float(np.min(losses_ref)),
                                    "dist_opt": float(coord_dist(traj[-1], test["minimum"])),
                                    "restart_losses": best_gaps,
                                    "convergence": losses_ref.tolist(),
                                    "best_trajectory": trajectory_to_save,
                                    "actual_evals": int(eval_cnt)
                                },
                                "success_metrics": {"threshold": test['threshold'], "successful": int(s_runs),
                                                    "total": int(len(best_gaps))}
                            }
                        }
                        save_json(data, fname, opt_name, dim, config.results_dir, subfolder)

                        plot_success_matrix(loaded_summary, f"{dim}D", config.results_dir, subfolder, full_order)

                        loaded_summary = [x for x in loaded_summary if
                                          not (x[0] == fname and x[1] == opt_name and x[2] == dim)]
                        loaded_summary.append((fname, opt_name, dim, best_gaps, pop_ref))

                    except Exception as e:
                        traceback.print_exc()
                        pbar.update(1 + config.n_restarts)

    funcs_processed = set([(x[0], x[2]) for x in loaded_summary if x[0] in funcs])
    for fname, dim in funcs_processed:
        plot_violin(loaded_summary, fname, config.n_restarts, dim, config.results_dir, subfolder, full_order)
        plot_success_rate(loaded_summary, fname, config.n_restarts, dim, config.results_dir, subfolder, full_order)

    dims_processed = set([x[2] for x in loaded_summary])
    for dim in dims_processed:
        plot_success_matrix(loaded_summary, f"{dim}D", config.results_dir, subfolder, full_order)