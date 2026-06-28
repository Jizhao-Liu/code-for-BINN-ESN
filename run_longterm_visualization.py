#!/usr/bin/env python3
"""
Long-term VPT comparison visualization.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
import matplotlib.colors as mcolors
from matplotlib.patches import Rectangle

RESULTS_DIR = 'results_long_term'
IMAGE_DIR = 'image'
os.makedirs(IMAGE_DIR, exist_ok=True)

plt.style.use('seaborn-v0_8-whitegrid')
font_path = '/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman.ttf'

if os.path.exists(font_path):
    print(f"Font: Times New Roman")
    times_font = FontProperties(fname=font_path)
    title_font = times_font.copy(); title_font.set_size(24)
    label_font = times_font.copy(); label_font.set_size(20)
    tick_font = times_font.copy(); tick_font.set_size(16)
    legend_font = times_font.copy(); legend_font.set_size(16)
else:
    print(f"[WARNING] Font not found, using default")
    times_font = FontProperties()
    title_font = label_font = tick_font = legend_font = None

DARK_COLORS = {
    'BINN': '#9467BD',
    'ESN': '#ff7f0e',
    'LSTM': '#e41a1c',
    'TCN': '#4daf4a',
    'TF': '#1f77b4',
}

MODEL_NAMES = {
    'BINN': 'BINN-ESN',
    'ESN': 'ESN',
    'LSTM': 'LSTM',
    'TCN': 'TCN',
    'TF': 'Transformer'
}


def plot_vpt_comparison():
    """Plot the VPT step comparison."""
    csv_path = os.path.join(RESULTS_DIR, 'metrics_long_term_full.csv')
    if not os.path.exists(csv_path):
        return

    print(f">>> Reading VPT from: {csv_path}")
    df = pd.read_csv(csv_path)
    summary = df.groupby(['System', 'Model'])['VPT_Steps'].agg(['mean', 'std']).reset_index()

    systems = ['Lorenz', 'Chen', 'Lü', 'MackeyGlass']
    models = ['BINN', 'ESN', 'LSTM', 'TCN', 'TF']

    fig, ax = plt.subplots(figsize=(14, 7))
    bar_width = 0.15
    x = np.arange(len(systems))

    for i, model in enumerate(models):
        means = []
        stds = []
        for sys in systems:
            row = summary[(summary['System'] == sys) & (summary['Model'] == model)]
            if len(row) > 0:
                means.append(row['mean'].values[0])
                stds.append(row['std'].values[0])
            else:
                means.append(0)
                stds.append(0)

        x_pos = x + i * bar_width
        ax.bar(x_pos, means, bar_width,
               yerr=stds, capsize=4,
               label=MODEL_NAMES[model],
               color=DARK_COLORS[model],
               alpha=0.7,
               edgecolor='black',
               linewidth=0.5,
               error_kw={'elinewidth': 1.5, 'ecolor': 'black'})

    ax.set_ylabel('Valid Prediction Time (VPT Steps)', fontproperties=label_font)
    ax.set_title('Long-Term Predictive Stability Comparison', fontproperties=title_font, y=1.02)
    ax.set_xticks(x + 2 * bar_width)
    ax.set_xticklabels(systems)

    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_fontproperties(tick_font)

    ax.legend(prop=legend_font, frameon=False, loc='upper right', ncol=3)
    ax.grid(axis='y', linestyle='--', alpha=0.5, linewidth=0.8)

    for spine in ax.spines.values():
        spine.set_linewidth(1.2)

    plt.tight_layout()
    save_path = os.path.join(IMAGE_DIR, 'LongTerm_VPT_Comparison_Styled.png')
    plt.savefig(save_path, dpi=600, bbox_inches='tight')
    print(f"   [Saved] {save_path}")
    plt.show()
    plt.close()


def plot_vpt_lt_comparison():
    """Plot the VPT/Lyapunov-time comparison."""
    csv_path = os.path.join(RESULTS_DIR, 'metrics_long_term_full.csv')
    if not os.path.exists(csv_path):
        return

    print(f">>> Reading VPT LT from: {csv_path}")
    df = pd.read_csv(csv_path)
    summary = df.groupby(['System', 'Model'])['VPT_LT'].agg(['mean', 'std']).reset_index()

    systems = ['Lorenz', 'Chen', 'Lü', 'MackeyGlass']
    models = ['BINN', 'ESN', 'LSTM', 'TCN', 'TF']

    fig, ax = plt.subplots(figsize=(14, 7))
    bar_width = 0.15
    x = np.arange(len(systems))

    for i, model in enumerate(models):
        means = []
        stds = []
        for sys in systems:
            row = summary[(summary['System'] == sys) & (summary['Model'] == model)]
            if len(row) > 0:
                val = float(row['mean'].values[0])
                std = float(row['std'].values[0])
                if pd.isna(val):
                    means.append(0)
                    stds.append(0)
                else:
                    means.append(val)
                    stds.append(std)
            else:
                means.append(0)
                stds.append(0)

        x_pos = x + i * bar_width
        ax.bar(x_pos, means, bar_width,
               yerr=stds, capsize=4,
               label=MODEL_NAMES[model],
               color=DARK_COLORS[model],
               alpha=0.7,
               edgecolor='black',
               linewidth=0.5,
               error_kw={'elinewidth': 1.5, 'ecolor': 'black'})

    ax.set_ylabel('Valid Prediction Time (Lyapunov Times)', fontproperties=label_font)
    ax.set_title('Long-Term Predictive Stability (Normalized by Lyapunov Time)', fontproperties=title_font, y=1.02)
    ax.set_xticks(x + 2 * bar_width)
    ax.set_xticklabels(systems)

    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_fontproperties(tick_font)

    ax.legend(prop=legend_font, frameon=False, loc='upper right', ncol=3)
    ax.grid(axis='y', linestyle='--', alpha=0.5, linewidth=0.8)

    for spine in ax.spines.values():
        spine.set_linewidth(1.2)

    plt.tight_layout()
    save_path = os.path.join(IMAGE_DIR, 'LongTerm_VPT_LT_Comparison.png')
    plt.savefig(save_path, dpi=600, bbox_inches='tight')
    print(f"   [Saved] {save_path}")
    plt.show()
    plt.close()


if __name__ == "__main__":
    print("=" * 60)
    print('  Long-term VPT visualization')
    print("=" * 60)
    plot_vpt_comparison()
    plot_vpt_lt_comparison()
    print("\n>>> Done! Check image/ directory for outputs.")
