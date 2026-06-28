#!/usr/bin/env python3
"""
Error-distribution analysis with violin plots.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.font_manager import FontProperties
import pandas as pd
from scipy.stats import kurtosis

RESULTS_DIR = 'results_long_term'
OUTPUT_DIR = 'image'
os.makedirs(OUTPUT_DIR, exist_ok=True)

SYSTEMS_TO_TEST = ['Lorenz', 'Chen', 'Lü', 'MackeyGlass', 'ETTh1']
SEEDS_TO_LOAD = range(10)
PLOT_STEPS = 2000
ERROR_CLIP = 10.0

font_path = '/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman.ttf'
if os.path.exists(font_path):
    print(f"Font: Times New Roman")
    times_font = FontProperties(fname=font_path)
else:
    times_font = FontProperties()

STYLES = {
    'BINN': {'color': '#9467BD', 'label': 'BINN-ESN'},
    'ESN':  {'color': '#ff7f0e', 'label': 'ESN'},
    'LSTM': {'color': '#e41a1c', 'label': 'LSTM'},
    'TCN':  {'color': '#4daf4a', 'label': 'TCN'},
    'TF':   {'color': '#1f77b4', 'label': 'Transformer'},
}

PALETTE = {
    'BINN-ESN': '#9467BD',
    'ESN': '#ff7f0e',
    'LSTM': '#e41a1c',
    'TCN': '#4daf4a',
    'Transformer': '#1f77b4',
}


def plot_error_violin(sys_name):
    """Plot error distributions for one system."""
    print(f"\n>>> System: {sys_name}")

    data_for_plot = []
    stats_list = []

    for model_name in ['BINN', 'ESN', 'LSTM', 'TCN', 'TF']:
        errors = []
        for seed in SEEDS_TO_LOAD:
            file_path = os.path.join(RESULTS_DIR, f'traj_{model_name}_{sys_name}_seed{seed}.npz')
            if not os.path.exists(file_path):
                continue
            try:
                data = np.load(file_path)
                y_pred = data['pred'][:PLOT_STEPS]
                y_true = data['true'][:PLOT_STEPS]
                step_errors = np.linalg.norm(y_true - y_pred, axis=1)
                step_errors = np.clip(step_errors, 0, ERROR_CLIP)
                errors.extend(step_errors)
            except:
                pass

        if errors:
            for e in errors:
                data_for_plot.append({'Model': STYLES[model_name]['label'], 'Error': e})

            mean_err = np.mean(errors)
            median_err = np.median(errors)
            kurt_val = kurtosis(errors)
            p95 = np.percentile(errors, 95)

            stats_list.append({
                'Model': STYLES[model_name]['label'],
                'Mean': mean_err,
                'Median': median_err,
                'Kurtosis': kurt_val,
                'P95': p95
            })

    if not data_for_plot:
        print(f"    [SKIP] No data")
        return

    df = pd.DataFrame(data_for_plot)

    fig, ax = plt.subplots(figsize=(10, 6))

    sns.violinplot(data=df, x='Model', y='Error', ax=ax,
                   palette=PALETTE,
                   order=['BINN-ESN', 'ESN', 'LSTM', 'TCN', 'Transformer'],
                   inner='box', alpha=0.8)

    title_font = times_font.copy(); title_font.set_size(22); title_font.set_weight('bold')
    label_font = times_font.copy(); label_font.set_size(18)
    tick_font = times_font.copy(); tick_font.set_size(14)

    ax.set_title(f'Error Distribution: {sys_name}', fontproperties=title_font, y=1.02)
    ax.set_xlabel('', fontproperties=label_font)
    ax.set_ylabel('Euclidean Error', fontproperties=label_font, fontsize=18)
    ax.set_ylim(0, min(ERROR_CLIP, df['Error'].max() * 1.1))

    for label in (ax.get_xticklabels() + ax.get_yticklabels()):
        label.set_fontproperties(times_font)
        label.set_fontsize(14)

    ax.grid(True, axis='y', linestyle='--', alpha=0.5)

    plt.tight_layout()
    save_path = os.path.join(OUTPUT_DIR, f'Error_Dist_{sys_name}.png')
    plt.savefig(save_path, dpi=600, bbox_inches='tight')
    plt.show()

    if stats_list:
        df_stats = pd.DataFrame(stats_list)
        df_stats = df_stats.sort_values(by='Median')

        print(f'\n{sys_name} ranking by median error (lower is better):')
        print(df_stats.to_string(index=False))

        best = df_stats.iloc[0]['Model']
        print(f'\nBest model: {best}')
        print("-" * 50)


if __name__ == "__main__":
    print("=" * 70)
    print('  Error-distribution analysis (violin plot)')
    print("=" * 70)

    for sys_name in SYSTEMS_TO_TEST:
        plot_error_violin(sys_name)

    print("\n>>> Done!")
