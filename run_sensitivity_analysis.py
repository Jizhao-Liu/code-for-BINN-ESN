#!/usr/bin/env python3
"""
Run hyperparameter sensitivity analysis for BINN-ESN.
"""

import numpy as np
import os
import json
import time
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

from matplotlib.font_manager import FontProperties

from common import (
    get_system_config, generate_data, calculate_vpt,
    Plugin_BINN_ESN, set_seed
)

RESULTS_DIR = 'results_sensitivity'
IMAGE_DIR = 'results_sensitivity'
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(IMAGE_DIR, exist_ok=True)

PARAM_SOURCE = 'params_optimized'
BENCHMARK_SYSTEM = 'Lorenz'
BENCHMARK_SEED = 0

param_file = os.path.join(PARAM_SOURCE, f'BINN_{BENCHMARK_SYSTEM}_seed{BENCHMARK_SEED}.json')
with open(param_file, 'r') as f:
    base_params = json.load(f)

print(f'>>> Baseline parameters (BINN-ESN on {BENCHMARK_SYSTEM}, seed={BENCHMARK_SEED}):')
for k, v in base_params.items():
    if k not in ['seed', 'search_time_seconds', 'train_time_seconds']:
        print(f"  {k}: {v}")

PARAM_RANGES = {
    'alpha_f': {'base': base_params.get('alpha_f', 0.3), 'min': 0.01, 'max': 0.99, 'n_points': 9, 'label': r'$\alpha_f$'},
    'alpha_l': {'base': base_params.get('alpha_l', 0.3), 'min': 0.01, 'max': 0.99, 'n_points': 9, 'label': r'$\alpha_l$'},
    'alpha_e': {'base': base_params.get('alpha_e', 0.3), 'min': 0.01, 'max': 0.99, 'n_points': 9, 'label': r'$\alpha_e$'},
    'beta':    {'base': base_params.get('beta', 3.0), 'min': 0.5, 'max': 10.0, 'n_points': 9, 'label': r'$\beta$'},
    'spectral_radius': {'base': base_params.get('spectral_radius', 0.9), 'min': 0.1, 'max': 1.2, 'n_points': 9, 'label': r'$\rho$'},
    'V_F':     {'base': base_params.get('V_F', 0.3), 'min': 0.001, 'max': 1.0, 'n_points': 9, 'label': r'$V_F$'},
}

N_STEPS = 2000


def get_tnr_font():
    """
Run hyperparameter sensitivity analysis for BINN-ESN.
"""
    preferred_paths = [
        '/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman.ttf',
        '/usr/share/fonts/truetype/msttcorefonts/times.ttf',
    ]
    for p in preferred_paths:
        if os.path.exists(p):
            return FontProperties(fname=p)
    return FontProperties(family='Times New Roman')


TNR_FONT = get_tnr_font()

# Global plotting style: enforce Times New Roman and larger typography.
plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['font.size'] = 18
plt.rcParams['axes.titlesize'] = 26
plt.rcParams['axes.labelsize'] = 22
plt.rcParams['xtick.labelsize'] = 18
plt.rcParams['ytick.labelsize'] = 18

def evaluate_binn_params(params, system_name='Lorenz', seed=0, n_steps=2000):
    """
Run hyperparameter sensitivity analysis for BINN-ESN.
"""
    set_seed(seed)
    sys_func = get_system_config()[system_name][0]
    data_raw, scaler = generate_data(sys_func, n_points=22000, seed=seed)
    data = data_raw[2000:]

    train_len = 18000
    init_len = 1000
    X_train = data[:train_len]
    Y_train = data[1:train_len+1]

    model = Plugin_BINN_ESN(in_size=3, out_size=3, params=params)
    model.train(X_train, Y_train, init_len=init_len, reg=float(params.get('reg', 1e-5)))

    X_test = data[train_len:train_len+n_steps]
    Y_test = data[train_len+1:train_len+n_steps+1]

    preds_scaled = model.predict(X_test, continuation=False)
    preds = scaler.inverse_transform(preds_scaled)
    truth = scaler.inverse_transform(Y_test)
    min_len = min(len(preds), len(truth))
    mse = np.mean((preds[:min_len] - truth[:min_len]) ** 2)

    warmup = X_train[-init_len:]
    start = X_train[-1]
    preds_freerun = model.predict_freerun(start, min_len, warmup_data=warmup)
    preds_freerun_unscaled = scaler.inverse_transform(preds_freerun)
    truth_freerun = scaler.inverse_transform(Y_test[:min_len])
    vpt = calculate_vpt(truth_freerun, preds_freerun_unscaled, threshold=0.5)

    return mse, vpt


def run_sensitivity_scan(param_name, param_range_config):
    """
Run hyperparameter sensitivity analysis for BINN-ESN.
"""
    base_value = param_range_config['base']
    min_val = param_range_config['min']
    max_val = param_range_config['max']
    n_points = param_range_config['n_points']

    if 'alpha' in param_name or param_name == 'V_F':
        test_values = np.logspace(np.log10(min_val), np.log10(max_val), n_points)
    else:
        test_values = np.linspace(min_val, max_val, n_points)

    results = []
    print(f'\n>>> Scanning parameter: {param_name}')
    print(f'    range: [{min_val:.4f}, {max_val:.4f}], points: {n_points}')

    for val in test_values:
        trial_params = base_params.copy()
        trial_params[param_name] = float(val)
        trial_params['seed'] = 0
        for key in trial_params:
            if key in ['res_size']:
                trial_params[key] = int(trial_params[key])
            elif key not in ['seed', 'search_time_seconds', 'train_time_seconds']:
                trial_params[key] = float(trial_params[key])

        try:
            mse, vpt = evaluate_binn_params(trial_params, system_name=BENCHMARK_SYSTEM, seed=0, n_steps=N_STEPS)
            results.append({
                'value': val,
                'mse': mse,
                'vpt': vpt
            })
            print(f"    {param_name}={val:.4f}: MSE={mse:.4e}, VPT={vpt}")
        except Exception as e:
            print(f'    [Warning] val={val:.4f} failed: {e}')
            results.append({'value': val, 'mse': np.nan, 'vpt': 0})

    return pd.DataFrame(results)


if __name__ == "__main__":
    all_results = {}
    total_start = time.time()

    for param_name, param_config in PARAM_RANGES.items():
        start = time.time()
        df_result = run_sensitivity_scan(param_name, param_config)
        all_results[param_name] = df_result
        df_result.to_csv(os.path.join(RESULTS_DIR, f'sensitivity_{param_name}.csv'), index=False)
        print(f'    elapsed: {time.time()-start:.1f}s')

    print(f'\ntotal elapsed: {(time.time()-total_start)/60:.1f} min')

    if 'alpha_e' in all_results:
        df_alpha_e = all_results['alpha_e']

        fig, axes = plt.subplots(1, 2, figsize=(16, 6))

        # MSE vs alpha_e
        ax = axes[0]
        ax.plot(df_alpha_e['value'], df_alpha_e['mse'], 'o-', color='#e41a1c', markersize=8, linewidth=2)
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_xlabel(r'$\alpha_e$ (Activity Decay Factor)', fontproperties=TNR_FONT, fontsize=24)
        ax.set_ylabel('MSE (Log Scale)', fontproperties=TNR_FONT, fontsize=24)
        ax.set_title('Short-Term Accuracy vs. ' + r'$\alpha_e$', fontproperties=TNR_FONT, fontsize=28)
        ax.grid(True, which='both', linestyle='--', alpha=0.5)
        for label in ax.get_xticklabels() + ax.get_yticklabels():
            label.set_fontproperties(TNR_FONT)
            label.set_fontsize(20)

        # VPT vs alpha_e
        ax = axes[1]
        ax.plot(df_alpha_e['value'], df_alpha_e['vpt'], 's-', color='#4daf4a', markersize=8, linewidth=2)
        ax.set_xscale('log')
        ax.set_xlabel(r'$\alpha_e$ (Activity Decay Factor)', fontproperties=TNR_FONT, fontsize=24)
        ax.set_ylabel('VPT (Steps)', fontproperties=TNR_FONT, fontsize=24)
        ax.set_title('Long-Term Stability vs. ' + r'$\alpha_e$', fontproperties=TNR_FONT, fontsize=28)
        ax.grid(True, which='both', linestyle='--', alpha=0.5)
        for label in ax.get_xticklabels() + ax.get_yticklabels():
            label.set_fontproperties(TNR_FONT)
            label.set_fontsize(20)

        plt.tight_layout()
        save_path = os.path.join(IMAGE_DIR, 'figure_sensitivity_alpha_e.png')
        plt.savefig(save_path, dpi=600, bbox_inches='tight')
        print(f'\n[Saved] {save_path}')

    n_cols = 3
    n_rows = 4
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(24, 20))

    param_names = list(all_results.keys())

    for idx, param_name in enumerate(param_names):
        df_result = all_results[param_name]
        param_label = PARAM_RANGES[param_name]['label']

        if idx < 3:
            col = idx
            mse_row, vpt_row = 0, 1
        else:
            col = idx - 3
            mse_row, vpt_row = 2, 3

        ax = axes[mse_row, col]
        ax.plot(df_result['value'], df_result['mse'], 'o-', color='#e41a1c', markersize=6, linewidth=1.5)
        if 'alpha' in param_name or param_name == 'V_F':
            ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_ylabel('MSE', fontproperties=TNR_FONT, fontsize=22)
        ax.set_xlabel(param_label, fontproperties=TNR_FONT, fontsize=22)
        ax.set_title(f'MSE: {param_name}', fontproperties=TNR_FONT, fontsize=24)
        ax.grid(True, which='both', linestyle='--', alpha=0.4)
        for label in ax.get_xticklabels() + ax.get_yticklabels():
            label.set_fontproperties(TNR_FONT)
            label.set_fontsize(19)

        ax = axes[vpt_row, col]
        ax.plot(df_result['value'], df_result['vpt'], 's-', color='#4daf4a', markersize=6, linewidth=1.5)
        if 'alpha' in param_name or param_name == 'V_F':
            ax.set_xscale('log')
        ax.set_ylabel('VPT', fontproperties=TNR_FONT, fontsize=22)
        ax.set_xlabel(param_label, fontproperties=TNR_FONT, fontsize=22)
        ax.set_title(f'VPT: {param_name}', fontproperties=TNR_FONT, fontsize=24)
        ax.grid(True, which='both', linestyle='--', alpha=0.4)
        for label in ax.get_xticklabels() + ax.get_yticklabels():
            label.set_fontproperties(TNR_FONT)
            label.set_fontsize(19)

    plt.tight_layout()
    save_path_all = os.path.join(IMAGE_DIR, 'figure_sensitivity_all_params.png')
    plt.savefig(save_path_all, dpi=600, bbox_inches='tight')
    print(f'[Saved] {save_path_all}')



