#!/usr/bin/env python3
"""
Long-term NRMSE evolution plots.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
import pandas as pd

RESULTS_DIR = 'results_long_term'
OUTPUT_DIR = 'image'
os.makedirs(OUTPUT_DIR, exist_ok=True)

SYSTEMS_TO_TEST = ['Lorenz', 'Chen', 'Lü', 'MackeyGlass', 'ETTh1']
SEEDS_TO_LOAD = range(10)
THRESHOLD = 0.5
BIN_SIZE = 200
TOTAL_STEPS = 2000

plt.style.use('seaborn-v0_8-whitegrid')
font_path = '/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman.ttf'
if os.path.exists(font_path):
    times_font = FontProperties(fname=font_path)
else:
    times_font = FontProperties()

STYLES = {
    'BINN': {'color': '#9467BD', 'marker': 'o', 'linestyle': '-',  'label': 'BINN-ESN'},
    'ESN':  {'color': '#ff7f0e', 'marker': 's', 'linestyle': '--', 'label': 'ESN'},
    'LSTM': {'color': '#e41a1c', 'marker': '^', 'linestyle': '-.', 'label': 'LSTM'},
    'TCN':  {'color': '#4daf4a', 'marker': 'D', 'linestyle': ':',  'label': 'TCN'},
    'TF':   {'color': '#1f77b4', 'marker': 'v', 'linestyle': '-',  'label': 'Transformer'}
}

def plot_nrmse_analysis(sys_name):
    """Plot long-term NRMSE evolution for one system."""
    fig, axes = plt.subplots(1, 2, figsize=(20, 7))

    title_font = times_font.copy(); title_font.set_size(24); title_font.set_weight('bold')
    label_font = times_font.copy(); label_font.set_size(20)
    tick_font = times_font.copy(); tick_font.set_size(16)
    legend_font = times_font.copy(); legend_font.set_size(14)

    ax_evo = axes[0]
    ax_trend = axes[1]

    print(f"\n>>> Processing System: {sys_name}")

    for model_name in ['BINN', 'ESN', 'LSTM', 'TCN', 'TF']:
        all_runs_nrmse = []

        for seed in SEEDS_TO_LOAD:
            file_path = os.path.join(RESULTS_DIR, f'traj_{model_name}_{sys_name}_seed{seed}.npz')
            if not os.path.exists(file_path):
                continue

            try:
                data = np.load(file_path)
                y_pred = data['pred']
                y_true = data['true']

                eval_len = min(2000, len(y_true))
                y_pred = y_pred[:eval_len]
                y_true = y_true[:eval_len]

                row_norms = np.linalg.norm(y_true - y_pred, axis=1)
                std_val = np.std(data['true'])
                if std_val < 1e-9:
                    std_val = 1.0
                nrmse_curve = row_norms / std_val

                if len(nrmse_curve) < 2000:
                    pad_len = 2000 - len(nrmse_curve)
                    nrmse_curve = np.pad(nrmse_curve, (0, pad_len), 'edge')

                all_runs_nrmse.append(nrmse_curve)

            except Exception as e:
                print(f"    Error seed {seed}: {e}")

        if not all_runs_nrmse:
            continue

        mean_curve = np.mean(np.array(all_runs_nrmse), axis=0)
        global_mean_nrmse = np.mean(mean_curve)
        print(f"    {model_name}: Global Mean NRMSE = {global_mean_nrmse:.4f}")

        style = STYLES[model_name]
        steps = np.arange(len(mean_curve))
        label_str = f"{style['label']} (Mean={global_mean_nrmse:.2f})"

        ax_evo.plot(steps, mean_curve,
                    color=style['color'],
                    linewidth=2.5,
                    linestyle=style['linestyle'],
                    label=label_str,
                    zorder=5)

        cross_idx = np.where(mean_curve > THRESHOLD)[0]
        if len(cross_idx) > 0:
            vpt_step = cross_idx[0]
            if vpt_step < 2000:
                ax_evo.scatter(vpt_step, THRESHOLD,
                               color=style['color'],
                               s=150, zorder=10,
                               edgecolors='white', linewidth=1.5)

        binned_means = []
        x_ticks = np.arange(BIN_SIZE/2, TOTAL_STEPS, BIN_SIZE)
        for i in range(0, TOTAL_STEPS, BIN_SIZE):
            segment = mean_curve[i : i + BIN_SIZE]
            if len(segment) > 0:
                binned_means.append(np.mean(segment))
            else:
                binned_means.append(np.nan)

        ax_trend.plot(x_ticks, binned_means,
                       color=style['color'],
                       linestyle=style['linestyle'],
                       marker=style['marker'],
                       markersize=9,
                       linewidth=2.5,
                       label=label_str,
                       alpha=0.9)

    ax_evo.axhline(y=THRESHOLD, color='black', linestyle=':', linewidth=2.0, label='VPT Threshold (0.5)')
    ax_evo.set_xlabel('Prediction Steps ($t$)', fontproperties=label_font)
    ax_evo.set_ylabel('Mean NRMSE', fontproperties=label_font)
    ax_evo.set_title(f'(a) Error Evolution: {sys_name}', fontproperties=title_font, y=1.02)
    ax_evo.set_ylim(0, 3)
    ax_evo.set_xlim(0, 2000)
    ax_evo.grid(True, linestyle='--', alpha=0.5)
    ax_evo.legend(prop=legend_font, loc='upper left', frameon=False)
    for label in (ax_evo.get_xticklabels() + ax_evo.get_yticklabels()):
        label.set_fontproperties(tick_font)

    ax_trend.axhline(y=THRESHOLD, color='black', linestyle=':', linewidth=2.0, label='VPT Threshold (0.5)')
    ax_trend.set_xlabel('Prediction Steps ($t$)', fontproperties=label_font)
    ax_trend.set_ylabel(f'Binned Mean NRMSE (Bin={BIN_SIZE})', fontproperties=label_font)
    ax_trend.set_title(f'(b) Error Trend: {sys_name}', fontproperties=title_font, y=1.02)
    ax_trend.set_ylim(0, 2)
    ax_trend.set_xticks(np.arange(0, TOTAL_STEPS + 1, 500))
    ax_trend.grid(True, linestyle='--', alpha=0.5)
    ax_trend.legend(prop=legend_font, loc='upper left', frameon=False)
    for label in (ax_trend.get_xticklabels() + ax_trend.get_yticklabels()):
        label.set_fontproperties(tick_font)

    plt.subplots_adjust(wspace=0.2)

    save_path = os.path.join(OUTPUT_DIR, f'Combined_NRMSE_Analysis_{sys_name}.png')
    plt.savefig(save_path, dpi=600, bbox_inches='tight')
    plt.show()
    print(f"  [Saved] {save_path}")


if __name__ == "__main__":
    print("=" * 70)
    print('  NRMSE evolution analysis (five models)')
    print("=" * 70)

    all_stats = []

    for sys_name in SYSTEMS_TO_TEST:
        plot_nrmse_analysis(sys_name)

    print("\n>>> Done! Check image/ directory for outputs.")
