#!/usr/bin/env python3
"""
Plot the lambda=5.0 ablation figure used in the reported results.

Input:
  results_ablation/lambda5_composite_table_lorenz.csv
  results_ablation/Lorenz/<model>/per_seed_metrics.csv

Outputs:
  results_ablation/lambda5_tradeoff_radar_combo_lorenz_tnr_big.png
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.join(SCRIPT_DIR, 'results_ablation')
TABLE_CSV = os.path.join(BASE_DIR, 'lambda5_composite_table_lorenz.csv')

# Unified model color palette used across all figures.
MODEL_COLORS = {
    'Full_BINN-ESN': '#1f77b4',
    'Ablated_NoCoupling': '#ff7f0e',
    'Standard_ESN': '#2ca02c',
    'Ablated_NoThreshold': '#d62728',
}

# Global font/size settings: Times New Roman + larger typography
plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['font.size'] = 23
plt.rcParams['axes.titlesize'] = 30
plt.rcParams['axes.labelsize'] = 27
plt.rcParams['xtick.labelsize'] = 24
plt.rcParams['ytick.labelsize'] = 24
plt.rcParams['legend.fontsize'] = 22
plt.rcParams['figure.titlesize'] = 32


def load_data():
    if not os.path.exists(TABLE_CSV):
        raise FileNotFoundError(f'Missing table: {TABLE_CSV}')

    summary = pd.read_csv(TABLE_CSV).sort_values('rank')
    return summary


def plot_tradeoff_radar_combo(summary):
    # Two-panel aligned layout for paper-friendly side-by-side presentation.
    fig = plt.figure(figsize=(16.8, 7.6))
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 1], wspace=0.26)

    # ----- Left panel: Trade-off scatter -----
    ax1 = fig.add_subplot(gs[0, 0])
    x = np.log10(summary['mse_mean'].values)
    y = summary['vpt_mean'].values
    point_colors = [MODEL_COLORS.get(m, '#666666') for m in summary['model'].values]

    x_span = max(1e-9, float(np.max(x) - np.min(x)))
    y_span = max(1e-9, float(np.max(y) - np.min(y)))
    x_min = float(np.min(x) - 0.10 * x_span)
    x_max = float(np.max(x) + 0.10 * x_span)
    y_min = float(np.min(y) - 0.15 * y_span)
    y_max = float(np.max(y) + 0.15 * y_span)
    ax1.set_xlim(x_min, x_max)
    ax1.set_ylim(y_min, y_max)

    ax1.scatter(x, y, c=point_colors, s=260, edgecolor='black', linewidth=1.0)

    label_anchor_map = {
        'Full_BINN-ESN': (-7.00, 662.0),
        'Ablated_NoCoupling': (-7.27, 500.0),
        'Standard_ESN': (-7.08, 460.0),
        'Ablated_NoThreshold': (-6.86, 430.0),
    }

    for _, r in summary.iterrows():
        xi = float(np.log10(r['mse_mean']))
        yi = float(r['vpt_mean'])
        tx, ty = label_anchor_map.get(r['model'], (xi + 0.03 * x_span, yi + 0.05 * y_span))
        ax1.annotate(
            f"{int(r['rank'])}. {r['model']}",
            xy=(xi, yi),
            xytext=(tx, ty),
            textcoords='data',
            fontsize=17,
            bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='gray', alpha=0.8),
            arrowprops=dict(arrowstyle='-', color='gray', lw=0.8, alpha=0.7, shrinkA=8, shrinkB=2),
            annotation_clip=True,
            clip_on=True,
        )

    ax1.set_xlabel('log10(MSE mean)')
    ax1.set_ylabel('VPT mean')
    ax1.set_title('Trade-off Map: Accuracy vs Stability (lambda=5.0)', y=1.03, pad=12)

    # ----- Right panel: Radar profile -----
    ax2 = fig.add_subplot(gs[0, 1], projection='polar')

    vals = summary.copy()
    vals['acc_norm'] = 1 - (
        (vals['mse_mean'] - vals['mse_mean'].min()) /
        (vals['mse_mean'].max() - vals['mse_mean'].min() + 1e-12)
    )
    vals['vpt_norm'] = (
        (vals['vpt_mean'] - vals['vpt_mean'].min()) /
        (vals['vpt_mean'].max() - vals['vpt_mean'].min() + 1e-12)
    )
    vals['score_norm'] = 1 - (
        (vals['composite_score'] - vals['composite_score'].min()) /
        (vals['composite_score'].max() - vals['composite_score'].min() + 1e-12)
    )

    metrics = ['acc_norm', 'vpt_norm', 'score_norm']
    labels = ['Accuracy (inv-MSE)', 'Stability (VPT)', 'Composite']
    angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False)
    angles = np.concatenate([angles, [angles[0]]])

    ax2.set_theta_offset(np.deg2rad(18))
    ax2.set_theta_direction(-1)

    style_map = {
        'Full_BINN-ESN': {'color': MODEL_COLORS['Full_BINN-ESN'], 'ls': '-', 'marker': 'o'},
        'Ablated_NoCoupling': {'color': MODEL_COLORS['Ablated_NoCoupling'], 'ls': '--', 'marker': 's'},
        'Standard_ESN': {'color': MODEL_COLORS['Standard_ESN'], 'ls': '-.', 'marker': '^'},
        'Ablated_NoThreshold': {'color': MODEL_COLORS['Ablated_NoThreshold'], 'ls': ':', 'marker': 'D'},
    }
    draw_order = ['Full_BINN-ESN', 'Ablated_NoCoupling', 'Standard_ESN', 'Ablated_NoThreshold']
    vals_indexed = {row['model']: row for _, row in vals.iterrows()}
    seen_profiles = {}

    for i, model_name in enumerate(draw_order):
        if model_name not in vals_indexed:
            continue
        row = vals_indexed[model_name]
        raw = np.array([row[m] for m in metrics], dtype=float)
        key = tuple(np.round(raw, 4))
        count = seen_profiles.get(key, 0)
        seen_profiles[key] = count + 1

        jitter = 0.008 * count
        display_floor = 0.05
        data = np.clip(raw + jitter, display_floor, 1.0)
        data_closed = np.array(list(data) + [data[0]])

        st = style_map.get(model_name, {'color': None, 'ls': '-', 'marker': 'o'})
        ax2.plot(
            angles,
            data_closed,
            linewidth=2.5,
            linestyle=st['ls'],
            color=st['color'],
            marker=st['marker'],
            markersize=8,
            markerfacecolor='white',
            markeredgewidth=1.3,
            label=model_name,
            zorder=3 + i,
        )
        ax2.fill(angles, data_closed, alpha=0.06, color=st['color'], zorder=1 + i)

    ax2.set_xticks(angles[:-1])
    tick_texts = ax2.set_xticklabels(labels, fontsize=27)
    ax2.tick_params(axis='x', pad=34)
    for t in tick_texts:
        t.set_clip_on(False)
    ax2.set_yticklabels([])
    ax2.set_title('Model Profile Radar (normalized)', pad=22)
    ax2.legend(
        loc='lower right',
        bbox_to_anchor=(0.98, 0.05),
        fontsize=17,
        frameon=True,
        framealpha=0.88,
        facecolor='white',
        edgecolor='gray',
    )

    fig.subplots_adjust(left=0.05, right=0.98, top=0.91, bottom=0.09)
    out_path = os.path.join(BASE_DIR, 'lambda5_tradeoff_radar_combo_lorenz_tnr_big.png')
    fig.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    return out_path


def main():
    summary = load_data()
    output = plot_tradeoff_radar_combo(summary)
    print(f'Generated file: {output}')


if __name__ == '__main__':
    main()
