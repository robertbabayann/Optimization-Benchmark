"""
Benchmark Visualization & Plotting Engine

Generates publication-ready plots for optimization benchmark results.
Supports sensitivity analysis, convergence curves, contour trajectories,
violin distributions, success rates, and matrix heatmaps.

Key Features:
- Smart figure saving with fallback DPI/resolution handling
- Zone overlay rendering for 2D function initialization regions
- Category-aware success matrix generation
- Automatic rebuild from JSON result directories

Supported Plots:
- Sensitivity (LR/pop_size vs performance)
- Contour (trajectory, starts, population, minima)
- Convergence (semilog gap over steps)
- Violin (distribution analysis across restarts)
- Success Rate & Matrix (threshold-based performance heatmap)
"""

import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from benchmarks.test_functions import TEST_FUNCS, ZONES_2D, FUNCTION_ORDER, SCALABLE_FUNCS
from utils.utils import load_results_from_json

DTYPE = torch.float32

def save_fig(fig, func_name, plot_type, opt_name, dim, root, subfolder):
    is_summary = plot_type in ["violin", "success_rate"]

    if is_summary:
        path = os.path.join(root, subfolder, f"{dim}D", func_name)
        file_name = f"{plot_type}.png"
    else:
        path = os.path.join(root, subfolder, f"{dim}D", func_name, plot_type)
        file_name = f"{opt_name}.png"

    os.makedirs(path, exist_ok=True)
    full_path = os.path.join(path, file_name)

    try:
        fig.savefig(full_path, dpi=200, bbox_inches='tight')
    except ValueError:
        try:
            fig.savefig(full_path, dpi=200, bbox_inches=None)
        except Exception:
            fig.savefig(full_path, dpi=100, bbox_inches=None)
    finally:
        plt.close(fig)

def draw_zones_on_ax(ax, func_name):
    if func_name not in ZONES_2D: return
    zc = ZONES_2D[func_name]
    color, alpha = ('green', 0.7) if zc["type"] == "green" else ('red', 0.3)
    for z in zc["zones"]:
        if "bounds" in z:
            x_bounds, y_bounds = z["bounds"]

            ax.add_patch(
                plt.Rectangle((x_bounds[0], y_bounds[0]), x_bounds[1] - x_bounds[0], y_bounds[1] - y_bounds[0],
                              alpha=alpha, color=color, linewidth=3, zorder=2))
        elif "center" in z:
            c, r = z["center"], z["radius"]
            if z.get("shape") == "square":
                ax.add_patch(
                    plt.Rectangle((c[0] - r, c[1] - r), 2 * r, 2 * r, alpha=alpha, color=color, linewidth=3, zorder=2))
            else:
                ax.add_patch(plt.Circle(c, r, alpha=alpha, color=color, linewidth=3, zorder=2))

def plot_sensitivity(history, test_name, opt_name, dim, root, subfolder, xlabel):
    items = sorted([(float(k), v) for k, v in history.items()], key=lambda x: x[0])
    vals, gaps = [], []
    for v, g in items:
        vals.append(v);
        gaps.append(np.nan if g > 1e10 else max(g, 1e-16))
    fig = plt.figure(figsize=(8, 5))
    if not gaps or all(np.isnan(gaps)): plt.close(fig); return
    plt.plot(vals, gaps, marker='o', lw=2, markersize=8)
    plt.yscale('log');
    plt.xlabel(xlabel);
    plt.ylabel("Avg Objective Gap")
    plt.title(f"Sensitivity: {test_name} - {opt_name}")
    plt.grid(True, which="both", alpha=0.2)
    if xlabel == "Learning Rate": plt.xscale('log')
    valid = [i for i, g in enumerate(gaps) if not np.isnan(g)]
    if valid:
        best = min(valid, key=lambda i: gaps[i])
        plt.plot(vals[best], gaps[best], 'r*', markersize=15)
    save_fig(fig, test_name, "plot_sensitivity", opt_name, dim, root, subfolder)

def plot_contour(test_name, trajectories, opt_name, param, dim, root, subfolder, populations=None, starts=None):
    test = TEST_FUNCS[test_name];
    func = test['func'];
    dom = test['domain']
    xs = np.linspace(dom[0][0], dom[0][1], 250);
    ys = np.linspace(dom[1][0], dom[1][1], 250)
    X, Y = np.meshgrid(xs, ys)
    pts = torch.tensor(np.stack([X.ravel(), Y.ravel()], axis=1), dtype=DTYPE, device="cpu")
    with torch.no_grad():
        try:
            Z = func(pts).numpy().reshape(X.shape)
        except:
            Z = np.array([func(p).item() for p in pts]).reshape(X.shape)
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.contour(X, Y, Z, test['levels'], cmap='jet')
    draw_zones_on_ax(ax, test_name)
    if populations:
        all_pos = np.array([a.solution[:2] if hasattr(a, "solution") else a[:2] for p in populations for a in p])
        ax.scatter(all_pos[:, 0], all_pos[:, 1], c='black', s=10, alpha=0.6)
    if starts is not None:
        ax.scatter(starts[:, 0], starts[:, 1], c='green', s=50, alpha=0.8, edgecolors='darkgreen', zorder=3)

    raw_traj = trajectories
    if isinstance(raw_traj, list) and len(raw_traj) > 0 and hasattr(raw_traj[0], "solution"):
        traj = np.array([t.solution for t in raw_traj])
    else:
        traj = np.array(raw_traj)
        if traj.ndim == 3: traj = traj[0]

    if starts is not None:
        start_pt = starts[0]
        if hasattr(traj, "ndim") and traj.ndim > 1 and traj.shape[1] == len(start_pt):
            traj = np.vstack([start_pt, traj])

    ax.plot(traj[:, 0], traj[:, 1], 'r-x', linewidth=1.5)
    ax.plot(*traj[0], 'bo', zorder=4);
    ax.plot(*traj[-1], 'rD', zorder=4)
    mins = test['minimum'] if isinstance(test['minimum'], list) else [test['minimum']]
    for m in mins: ax.plot(*m, 'go', markersize=8)
    ax.set_xlim(dom[0]);
    ax.set_ylim(dom[1])
    ax.set_title(f"{test_name}: {opt_name}, param={param:.6g}")
    save_fig(fig, test_name, "plot_contour", opt_name, dim, root, subfolder)

def plot_convergence(losses, test_name, opt_name, param, dim, root, subfolder):
    fig = plt.figure(figsize=(8, 5))
    losses = np.array(losses)
    losses = np.clip(losses, 1e-16, 1e30)
    losses = losses[np.isfinite(losses) & (losses > 0)]

    if len(losses) == 0: plt.close(fig); return
    plt.semilogy(losses, lw=2)
    bi = np.argmin(losses)
    plt.scatter(bi, losses[bi], s=60, marker="o", edgecolors="k", zorder=3)
    plt.axhline(losses[bi], ls="--", lw=1, color="gray", alpha=.6)

    txt_y = max(losses[bi], plt.ylim()[0] * 1.1) if plt.ylim()[0] > 0 else losses[bi]
    plt.text(len(losses) * 0.9, txt_y, f"{losses[bi]:.2e}", va='center', ha='left', backgroundcolor='white')

    plt.ylabel("Objective Gap");
    plt.title(f"{test_name} – {opt_name} (param={param:.3g})")
    save_fig(fig, test_name, "plot_convergence", opt_name, dim, root, subfolder)

def plot_success_rate(summary, test_name, n_restarts, dim, root, subfolder, order):
    thresh = TEST_FUNCS[test_name]['threshold']
    rates, names = [], []
    current_opts = list(set([opt for f, opt, d, ls, _ in summary if f == test_name and d == dim]))
    plot_order = [o for o in order if o in current_opts] + [o for o in current_opts if o not in order]
    for opt_name in plot_order:
        found = next((ls for f, o, d, ls, _ in summary if f == test_name and d == dim and o == opt_name), [])
        if len(found) > 0: rates.append(np.sum(np.array(found) < thresh)); names.append(opt_name)
    if not rates: return
    plt.figure(figsize=(13, 5));
    plt.bar(names, rates, color='skyblue')
    plt.ylabel("Successful runs");
    plt.title(f"Success Rate ({test_name}, {dim}D)")
    plt.xticks(rotation=45);
    plt.yticks(np.arange(0, max(rates, default=n_restarts) + 2, max(1, max(rates, default=n_restarts) // 10)))
    save_fig(plt.gcf(), test_name, "success_rate", "summary", dim, root, subfolder)

def plot_violin(summary, test_name, n_restarts, dim, root, subfolder, order):
    data = [{"optimizer": opt, "loss": l} for f, opt, d, ls, _ in summary if f == test_name and d == dim for l in ls]
    if not data:
        return

    current_opts = list(set([d['optimizer'] for d in data]))
    plot_order = [o for o in order if o in current_opts] + [o for o in current_opts if o not in order]
    df = pd.DataFrame(data)

    df['loss'] = df['loss'].replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=['loss'])

    if len(df) == 0 or df['loss'].max() <= 0:
        return

    use_log = True
    if df['loss'].min() <= 0:
        min_positive = df[df['loss'] > 0]['loss'].min() if (df['loss'] > 0).any() else 1e-10
        df['loss'] = df['loss'].clip(lower=min_positive / 10)

    fig, ax = plt.subplots(figsize=(16, 6))

    violin_data = []
    valid_order = []
    for opt in plot_order:
        opt_data = df[df['optimizer'] == opt]['loss'].values
        if len(opt_data) > 0:
            violin_data.append(opt_data)
            valid_order.append(opt)

    if not violin_data:
        plt.close(fig)
        return

    parts = ax.violinplot(
        violin_data,
        positions=range(len(valid_order)),
        widths=0.7,
        showmeans=True,
        showmedians=True,
        showextrema=True
    )

    for pc in parts['bodies']:
        pc.set_facecolor('lightblue')
        pc.set_alpha(0.7)
        pc.set_edgecolor('black')
        pc.set_linewidth(1.5)

    parts['cmeans'].set_color('red')
    parts['cmeans'].set_linewidth(2)
    parts['cmedians'].set_color('green')
    parts['cmedians'].set_linewidth(2)
    parts['cbars'].set_color('black')
    parts['cmaxes'].set_color('black')
    parts['cmins'].set_color('black')

    for i, opt in enumerate(valid_order):
        opt_data = df[df['optimizer'] == opt]['loss'].values
        q1, q3 = np.percentile(opt_data, [25, 75])
        ax.plot([i, i], [q1, q3], 'k-', linewidth=3)
        ax.scatter([i], [np.median(opt_data)], color='green', s=100, zorder=3, marker='D', edgecolors='black')
        ax.scatter([i], [np.mean(opt_data)], color='red', s=100, zorder=3, marker='o', edgecolors='black')

    ax.set_xticks(range(len(valid_order)))
    ax.set_xticklabels(valid_order, rotation=45, ha='right', fontsize=11)
    ax.set_ylabel('Objective Gap', fontsize=12, fontweight='bold')
    ax.set_title(f'{test_name} ({dim}D) - Distribution Analysis', fontsize=14, fontweight='bold')

    if use_log:
        try:
            ax.set_yscale('log')
        except:
            pass

    ax.grid(True, alpha=0.3, linestyle='--')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    save_fig(fig, test_name, "violin", "summary", dim, root, subfolder)

def shorten_optimizer_name(name):
    name_map = {
        'ScheduleFreeAdamW': 'SFAdamW',
    }
    return name_map.get(name, name)

def plot_success_matrix(summary, dim_str, root, subfolder, order):
    dim = int(dim_str.replace('D', ''))

    funcs_in_results = sorted(list(set([f for f, _, d, _, _ in summary if d == dim])))

    funcs_sorted = [f for f in FUNCTION_ORDER if f in funcs_in_results]
    funcs_sorted.extend([f for f in funcs_in_results if f not in funcs_sorted])

    current_opts = list(set([opt for f, opt, d, ls, _ in summary if d == dim]))
    plot_order = [o for o in order if o in current_opts] + [o for o in current_opts if o not in order]

    if not funcs_sorted or not plot_order:
        return

    mat = np.zeros((len(funcs_sorted), len(plot_order)))
    for i, f_name in enumerate(funcs_sorted):

        if f_name not in TEST_FUNCS:
            print(f"Warning: {f_name} config missing, attempting to restore...")

            for base_name, generator in SCALABLE_FUNCS.items():
                if f_name.startswith(base_name):
                    try:
                        TEST_FUNCS[f_name] = generator(dim)
                        print(f"  ✓ Restored {f_name}")
                        break
                    except Exception as e:
                        print(f"  ✗ Failed to restore {f_name}: {e}")

            if f_name not in TEST_FUNCS:
                print(f"  ✗ Skipping {f_name} - cannot determine threshold")
                continue

        thresh = TEST_FUNCS[f_name]['threshold']
        for j, o_name in enumerate(plot_order):
            found = next((ls for f, o, d, ls, _ in summary if f == f_name and o == o_name and d == dim), [])
            mat[i, j] = (np.sum(np.array(found) < thresh) / len(found) * 100) if len(found) else 0

    fig, ax = plt.subplots(figsize=(max(14, len(plot_order) * 0.6), max(10, len(funcs_sorted) * 0.5)))

    im = ax.imshow(mat, cmap='RdYlGn', aspect='auto', vmin=0, vmax=100, interpolation='nearest')

    display_names = [shorten_optimizer_name(name) for name in plot_order]

    ax.set_xticks(range(len(plot_order)))
    ax.set_xticklabels(display_names, rotation=45, ha='right', fontsize=11, fontweight='bold')
    ax.set_yticks(range(len(funcs_sorted)))
    ax.set_yticklabels(funcs_sorted, fontsize=11, fontweight='bold')

    for i in range(len(funcs_sorted)):
        for j in range(len(plot_order)):
            val = mat[i, j]
            text_color = 'white' if val < 30 or val > 70 else 'black'
            ax.text(j, i, f'{val:.0f}%', ha="center", va="center",
                    fontsize=9, fontweight='bold', color=text_color)

    ax.spines['top'].set_linewidth(2)
    ax.spines['right'].set_linewidth(2)
    ax.spines['bottom'].set_linewidth(2)
    ax.spines['left'].set_linewidth(2)

    plt.tight_layout()
    os.makedirs(os.path.join(root, subfolder, dim_str), exist_ok=True)
    plt.savefig(os.path.join(root, subfolder, dim_str, "success_matrix.png"), dpi=300, bbox_inches='tight')
    plt.close()

def rebuild_all_plots(results_dir):
    print("Rebuilding all summary plots...")

    from solvers.grad_solver import ALGORITHM_ORDER as GRAD_ORDER
    from solvers.meta_solver import ALGORITHM_ORDER as META_ORDER

    for subfolder in ["grad_results", "meta_results"]:
        full_path = os.path.join(results_dir, subfolder)
        if not os.path.exists(full_path):
            continue

        summary = load_results_from_json(full_path)
        if not summary:
            continue

        if subfolder == "grad_results":
            order = GRAD_ORDER
        else:
            order = META_ORDER

        print(f"\nProcessing {subfolder}...")
        for fname, _, dim, _, _ in summary:
            if fname not in TEST_FUNCS:

                for base_name, generator in SCALABLE_FUNCS.items():
                    if fname.startswith(base_name):
                        try:
                            TEST_FUNCS[fname] = generator(dim)
                            print(f"  ✓ Restored config for: {fname}")
                            break
                        except Exception as e:
                            print(f"  ✗ Failed to restore {fname}: {e}")

        current_opts = list(set([o for _, o, _, _, _ in summary]))
        all_opts = [o for o in order if o in current_opts] + [o for o in current_opts if o not in order]

        dims = set([d for _, _, d, _, _ in summary])
        funcs = set([(f, d) for f, _, d, _, _ in summary])

        print(f"  Functions: {len(funcs)}")
        print(f"  Dimensions: {sorted(dims)}")
        print(f"  Optimizers: {len(all_opts)}")

        for fname, dim in funcs:
            plot_violin(summary, fname, 100, dim, results_dir, subfolder, all_opts)
            plot_success_rate(summary, fname, 100, dim, results_dir, subfolder, all_opts)

        for dim in dims:
            plot_success_matrix(summary, f"{dim}D", results_dir, subfolder, all_opts)

    print("\n✓ Rebuild complete.")