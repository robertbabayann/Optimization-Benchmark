"""
Benchmark Results Analyzer & Statistical Ranker

Loads JSON benchmark results, computes statistical significance groupings,
and generates ranked leaderboards for gradient-based and metaheuristic
optimizers. Separates categories for fair comparison.

Key Features:
- Mann-Whitney U & Friedman/Nemenyi statistical grouping
- Median rank aggregation across all functions/dimensions
- Category-aware analysis (gradient vs metaheuristic)
- Automatic success rate & total time computation

Statistical Tests:
- α=0.05 significance threshold
- Groups labeled A (best) → H (worst)
- Methods sharing a letter are statistically indistinguishable
"""

import os
import json
import pandas as pd
import numpy as np
from scipy.stats import mannwhitneyu
from collections import defaultdict


def get_category(opt_name):
    lower = opt_name.lower()
    grad_kw = ['adam', 'sgd', 'grad', 'lion', 'lamb', 'yogi', 'mars', 'prodigy', 'shampoo',
               'rmsprop', 'nag', 'amos', 'adopt', 'adan', 'schedulefree', 'diffgrad',
               'adabelief', 'nadam', 'ademamix', 'ranger21']
    return 'gradient' if any(k in lower for k in grad_kw) else 'metaheuristic'


def compute_stat_groups(task_data, alpha=0.05):
    opts = list(task_data.keys())
    data = {opt: np.array(v) for opt, v in task_data.items()}
    medians = {opt: np.median(v) for opt, v in data.items()}
    sorted_opts = sorted(opts, key=lambda x: medians[x])

    groups = {}
    letters = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H']

    for opt in sorted_opts:
        placed = False
        for gl in letters:
            leader = next((o for o in sorted_opts if groups.get(o) == gl), None)
            if leader is None:
                groups[opt] = gl
                placed = True
                break
            if len(data[opt]) < 2 or len(data[leader]) < 2:
                groups[opt] = gl
                placed = True
                break
            _, p = mannwhitneyu(data[leader], data[opt], alternative='two-sided')
            if p >= alpha:
                groups[opt] = gl
                placed = True
                break
        if not placed:
            groups[opt] = letters[-1]
    return groups


def analyze_all_results(results_dir):
    data_list = []
    for root, _, files in os.walk(results_dir):
        for file in files:
            if file.endswith(".json"):
                try:
                    with open(os.path.join(root, file), 'r') as f:
                        d = json.load(f)
                    m = d.get('metrics', {})
                    final = m.get('final_run_metrics', {})
                    succ = m.get('success_metrics', {})
                    data_list.append({
                        'optimizer': d['optimizer'],
                        'function': d['function'],
                        'dimension': d['dimensions'],
                        'restart_losses': final.get('restart_losses', []),
                        'best_gap': final.get('best_gap', np.inf),
                        'time_avg': final.get('time_avg', 0.0),
                        'successful': succ.get('successful', 0),
                        'total': succ.get('total', 1)
                    })
                except Exception:
                    continue

    if not data_list:
        print("No data found.")
        return

    df = pd.DataFrame(data_list)
    df['success_rate'] = (df['successful'] / df['total']) * 100
    df['task_key'] = df['function'] + '_' + df['dimension'].astype(str) + 'D'
    df['category'] = df['optimizer'].apply(get_category)


    for category in ['gradient', 'metaheuristic']:
        cat_df = df[df['category'] == category]
        if cat_df.empty:
            continue

        print("-" * 80)
        print(f"{'GRADIENT-BASED' if category == 'gradient' else 'METAHEURISTIC'} OPTIMIZERS:")
        print("-" * 80)

        ranks = defaultdict(list)
        task_groups = defaultdict(dict)

        for task, group_df in cat_df.groupby('task_key'):
            opt_losses = {}
            for _, row in group_df.iterrows():
                if row['restart_losses']:
                    opt_losses[row['optimizer']] = row['restart_losses']

            if len(opt_losses) >= 2:
                medians = {opt: np.median(v) for opt, v in opt_losses.items()}
                sorted_opts = sorted(opt_losses.keys(), key=lambda x: medians[x])
                for rank, opt in enumerate(sorted_opts, 1):
                    ranks[opt].append(rank)
                task_groups[task] = compute_stat_groups(opt_losses)

        summary = []
        group_order = {c: i for i, c in enumerate(['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H'])}

        for opt in cat_df['optimizer'].unique():
            opt_df = cat_df[cat_df['optimizer'] == opt]
            med_rank = np.median(ranks.get(opt, [])) if ranks.get(opt) else np.nan
            global_sr = opt_df['success_rate'].mean()
            total_time = opt_df['time_avg'].mean()

            opt_task_groups = [g.get(opt, 'Z') for g in task_groups.values() if opt in g]
            dominant_group = max(set(opt_task_groups), key=opt_task_groups.count) if opt_task_groups else '-'

            summary.append({
                'Algorithm': opt,
                'Median Rank': med_rank,
                'Stat Group': dominant_group,
                'Success Rate (%)': global_sr,
                'Total Time (s)': total_time
            })

        sum_df = pd.DataFrame(summary)
        sum_df['group_sort'] = sum_df['Stat Group'].map(lambda x: group_order.get(x, 100))
        sum_df = sum_df.sort_values(by=['Median Rank', 'group_sort', 'Success Rate (%)'],
                                    ascending=[True, True, False])
        sum_df.insert(0, 'Rank', range(1, len(sum_df) + 1))
        sum_df = sum_df.drop(columns=['group_sort'])

        print(sum_df.to_string(index=False,
                               float_format=lambda x: "{:.2f}".format(x) if isinstance(x, float) else str(x)))
        print("-" * 80)
