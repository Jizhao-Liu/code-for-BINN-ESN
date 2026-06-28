#!/usr/bin/env python3
"""
ACF analysis for intrinsic temporal structure.
Long-term VPT comparison visualization.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
import statsmodels.api as sm

RESULTS_DIR = 'results_long_term'
OUTPUT_DIR = 'image'
os.makedirs(OUTPUT_DIR, exist_ok=True)

SYSTEMS_TO_TEST = ['Lorenz', 'Chen', 'Lü', 'MackeyGlass', 'ETTh1']
SEED_TO_PLOT = 0
LAG_STEPS = 2000

font_path = '/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman.ttf'
if os.path.exists(font_path):
    print(f"Font: Times New Roman")
    times_font = FontProperties(fname=font_path)
else:
    times_font = FontProperties()

STYLES = {
    'Ground Truth': {'color': 'black', 'ls': '-',  'lw': 2.5, 'label': 'Ground Truth'},
    'BINN': {'color': '#9467BD', 'ls': '--', 'lw': 2.0, 'label': 'BINN-ESN'},
    'ESN':  {'color': '#ff7f0e', 'ls': ':',  'lw': 2.0, 'label': 'ESN'},
    'LSTM': {'color': '#e41a1c', 'ls': '-.', 'lw': 2.0, 'label': 'LSTM'},
    'TCN':  {'color': '#4daf4a', 'ls': '-',  'lw': 2.0, 'label': 'TCN'},
    'TF':   {'color': '#1f77b4', 'ls': '-',  'lw': 2.0, 'label': 'Transformer'},
}


def calculate_acf(series, lags):
    return sm.tsa.acf(series, nlags=lags, fft=True)


def plot_acf_for_system(sys_name):
    """Plot ACF comparison for one system."""
    print(f"\n>>> Processing System: {sys_name}")

    fig, ax = plt.subplots(figsize=(12, 6))

    title_font = times_font.copy(); title_font.set_size(22); title_font.set_weight('bold')
    label_font = times_font.copy(); label_font.set_size(18)
    tick_font = times_font.copy(); tick_font.set_size(14)
    legend_font = times_font.copy(); legend_font.set_size(14)

    file_path = os.path.join(RESULTS_DIR, f'traj_BINN_{sys_name}_seed{SEED_TO_PLOT}.npz')
    if os.path.exists(file_path):
        data = np.load(file_path)
        true_series = data['true'][:, 0]
        acf_true = calculate_acf(true_series, LAG_STEPS)

        style = STYLES['Ground Truth']
        ax.plot(acf_true, color=style['color'], linestyle=style['ls'],
                linewidth=style['lw'], label=style['label'], alpha=0.7, zorder=10)

        zero_crossings = np.where(np.diff(np.sign(acf_true)))[0]
        if len(zero_crossings) > 0:
            first_zero = zero_crossings[0]
            ax.axvline(x=first_zero, color='gray', linestyle=':', alpha=0.5)
            ax.text(first_zero + 5, 0.8, f'ACF zero≈{first_zero}', fontsize=12, color='gray')

    # Models
    models = ['BINN', 'ESN', 'LSTM', 'TCN', 'TF']
    for model_name in models:
        m_path = os.path.join(RESULTS_DIR, f'traj_{model_name}_{sys_name}_seed{SEED_TO_PLOT}.npz')

        if not os.path.exists(m_path):
            continue

        data = np.load(m_path)
        pred_series = data['pred'][:, 0]

        if np.max(np.abs(pred_series)) > 1e5:
            print(f"    [SKIP] {model_name}: diverged")
            continue

        acf_pred = calculate_acf(pred_series, LAG_STEPS)
        style = STYLES[model_name]
        ax.plot(acf_pred, color=style['color'], linestyle=style['ls'],
                linewidth=style['lw'], label=style['label'])

    ax.set_title(f'Autocorrelation Function (ACF): {sys_name}', fontproperties=title_font, y=1.02)
    ax.set_xlabel('Lag Steps (τ)', fontproperties=label_font)
    ax.set_ylabel('Autocorrelation', fontproperties=label_font)

    ax.set_xlim(0, LAG_STEPS)
    ax.set_ylim(-1.1, 1.1)

    for label in (ax.get_xticklabels() + ax.get_yticklabels()):
        label.set_fontproperties(tick_font)

    ax.grid(True, linestyle='--', alpha=0.5)
    ax.legend(prop=legend_font, loc='upper right', frameon=False, ncol=3)

    save_path = os.path.join(OUTPUT_DIR, f'ACF_Comparison_{sys_name}.png')
    plt.savefig(save_path, dpi=600, bbox_inches='tight')
    plt.show()
    print(f"  [Saved] {save_path}")


if __name__ == "__main__":
    print("=" * 60)
    print("  ACF Analysis - System Inherent Time Scale")
    print("=" * 60)

    for sys_name in SYSTEMS_TO_TEST:
        plot_acf_for_system(sys_name)

    print("\n>>> Done!")
