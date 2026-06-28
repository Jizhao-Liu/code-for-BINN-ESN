#!/usr/bin/env python3
"""
Recompute ablation summaries from raw trial metrics only.

This script avoids log parsing and hard-coded values. It scans:
  results_ablation/<System>/<Model>/trial_<seed>/metrics.csv
and writes:
  results_ablation/<System>/<Model>/per_seed_metrics.csv
  results_ablation/<System>/<Model>/metrics_summary.csv
"""

import os
import numpy as np
import pandas as pd

RESULTS_DIR = 'results_ablation'
SYSTEMS = ['Lorenz', 'Chen', 'Lü']
MODELS = ['Full_BINN-ESN', 'Ablated_NoThreshold', 'Ablated_NoCoupling', 'Standard_ESN']
SEEDS = range(10)


def load_trial_metrics(system_name, model_name):
    rows = []
    for seed in SEEDS:
        mpath = os.path.join(
            RESULTS_DIR,
            system_name,
            model_name,
            f'trial_{seed}',
            'metrics.csv',
        )
        if not os.path.exists(mpath):
            continue
        try:
            df = pd.read_csv(mpath)
            if df.empty:
                continue
            mse = float(df['mse'].iloc[0])
            vpt = float(df['vpt'].iloc[0])
            if np.isfinite(mse) and np.isfinite(vpt):
                rows.append({'seed': seed, 'mse': mse, 'vpt': vpt})
        except Exception:
            continue
    return rows


def write_summary(system_name, model_name, rows):
    out_dir = os.path.join(RESULTS_DIR, system_name, model_name)
    os.makedirs(out_dir, exist_ok=True)

    per_seed = pd.DataFrame(rows)
    per_seed.to_csv(os.path.join(out_dir, 'per_seed_metrics.csv'), index=False)

    if per_seed.empty:
        summary = {
            'mse_mean': np.nan,
            'mse_median': np.nan,
            'mse_std': np.nan,
            'vpt_mean': np.nan,
            'vpt_median': np.nan,
            'vpt_std': np.nan,
            'n_seeds': 0,
        }
    else:
        summary = {
            'mse_mean': float(per_seed['mse'].mean()),
            'mse_median': float(per_seed['mse'].median()),
            'mse_std': float(per_seed['mse'].std(ddof=0)),
            'vpt_mean': float(per_seed['vpt'].mean()),
            'vpt_median': float(per_seed['vpt'].median()),
            'vpt_std': float(per_seed['vpt'].std(ddof=0)),
            'n_seeds': int(len(per_seed)),
        }

    pd.DataFrame([summary]).to_csv(os.path.join(out_dir, 'metrics_summary.csv'), index=False)


if __name__ == '__main__':
    print('=' * 72)
    print('Recomputing ablation summaries from raw trial metrics')
    print('=' * 72)

    for system_name in SYSTEMS:
        print(f'\n>>> {system_name}')
        for model_name in MODELS:
            rows = load_trial_metrics(system_name, model_name)
            write_summary(system_name, model_name, rows)
            print(f'  {model_name:20s}  n_seeds={len(rows):2d}')

    print('\nDone.')
