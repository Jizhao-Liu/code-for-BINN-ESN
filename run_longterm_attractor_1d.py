#!/usr/bin/env python3
"""
Generate long-term attractor and one-dimensional time-series figures.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.font_manager import FontProperties
import matplotlib.ticker as ticker

RESULTS_DIR = 'results_long_term'
IMAGE_DIR = 'image'
os.makedirs(IMAGE_DIR, exist_ok=True)

SEED = 0
PLOT_LEN = 1000

font_path = '/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman.ttf'
if os.path.exists(font_path):
    print(f"Font: Times New Roman")
    times_font = FontProperties(fname=font_path)
else:
    print(f"[WARNING] Font not found")
    times_font = FontProperties()

MODELS_TO_PLOT = {
    'BINN': {'color': '#9467BD', 'linestyle': '-',  'lw': 1.5, 'label': 'BINN-ESN',  'zorder': 11, 'alpha': 0.9},
    'ESN':  {'color': '#ff7f0e', 'linestyle': '--', 'lw': 1.5, 'label': 'ESN',        'zorder': 10, 'alpha': 0.9},
    'LSTM': {'color': '#e41a1c', 'linestyle': '-.', 'lw': 1.5, 'label': 'LSTM',       'zorder': 9,  'alpha': 0.9},
    'TCN':  {'color': '#4daf4a', 'linestyle': ':',  'lw': 1.5, 'label': 'TCN',        'zorder': 8,  'alpha': 0.9},
    'TF':   {'color': '#1f77b4', 'linestyle': '-',  'lw': 1.5, 'label': 'Transformer','zorder': 7,  'alpha': 0.9},
}


def plot_attractors_3d():
    """
Generate long-term attractor and one-dimensional time-series figures.
"""
    SYSTEMS = ['Lorenz', 'Chen', 'Lü']

    fig = plt.figure(figsize=(22, 7))
    subplot_labels = ['(a)', '(b)', '(c)']

    for i, sys_name in enumerate(SYSTEMS):
        ax = fig.add_subplot(1, 3, i + 1, projection='3d')
        print(f" -> Rendering 3D {sys_name} attractor...")

        file_path_base = os.path.join(RESULTS_DIR, f'traj_BINN_{sys_name}_seed{SEED}.npz')

        if not os.path.exists(file_path_base):
            print(f"    [SKIP] File not found: {file_path_base}")
            continue

        data_base = np.load(file_path_base)
        true_traj = data_base['true']
        plot_len = 2000

        ax.plot(true_traj[:plot_len, 0], true_traj[:plot_len, 1], true_traj[:plot_len, 2],
                color='black', lw=1.2, alpha=0.8, label='Ground Truth', zorder=1)

        for model_name, style in sorted(MODELS_TO_PLOT.items(), key=lambda x: x[1]['zorder']):
            m_path = os.path.join(RESULTS_DIR, f'traj_{model_name}_{sys_name}_seed{SEED}.npz')

            if os.path.exists(m_path):
                pred_traj = np.load(m_path)['pred']
                ax.plot(pred_traj[:plot_len, 0], pred_traj[:plot_len, 1], pred_traj[:plot_len, 2],
                        color=style['color'], lw=style['lw'], linestyle=style['linestyle'],
                        label=style['label'], alpha=style['alpha'], zorder=style['zorder'])

        title_font = times_font.copy(); title_font.set_size(26)
        label_font = times_font.copy(); label_font.set_size(22)
        tick_font = times_font.copy(); tick_font.set_size(18)

        ax.set_title(f'{subplot_labels[i]} {sys_name}', fontproperties=title_font, pad=7, y=1.02)
        ax.set_xlabel('X', fontproperties=label_font, labelpad=10)
        ax.set_ylabel('Y', fontproperties=label_font, labelpad=10)
        ax.set_zlabel('Z', fontproperties=label_font, labelpad=10)

        ax.xaxis.pane.fill = False
        ax.yaxis.pane.fill = False
        ax.zaxis.pane.fill = False
        ax.grid(True, linestyle='--', alpha=0.5)

        for label in (ax.get_xticklabels() + ax.get_yticklabels() + ax.get_zticklabels()):
            label.set_fontproperties(tick_font)

        ax.xaxis.set_major_locator(ticker.MaxNLocator(3))
        ax.yaxis.set_major_locator(ticker.MaxNLocator(3))
        ax.zaxis.set_major_locator(ticker.MaxNLocator(3))

        ax.view_init(elev=25, azim=-45)

    handles, labels = fig.axes[0].get_legend_handles_labels()
    by_label = dict(zip(labels, handles))

    order = ['Ground Truth', 'BINN-ESN', 'ESN', 'LSTM', 'TCN', 'Transformer']
    ordered_handles = [by_label[l] for l in order if l in by_label]
    ordered_labels = [l for l in order if l in by_label]

    legend_font = times_font.copy(); legend_font.set_size(20)
    fig.legend(ordered_handles, ordered_labels,
               loc='lower center', bbox_to_anchor=(0.5, -0.02),
               ncol=6, prop=legend_font, frameon=False)

    plt.subplots_adjust(left=0.02, right=0.98, top=0.92, bottom=0.12, wspace=0.15)

    save_path = os.path.join(IMAGE_DIR, 'Figure_Attractor_3D.png')
    plt.savefig(save_path, dpi=600, bbox_inches='tight')
    plt.show()
    print(f"\n[Saved] {save_path}")


def plot_attractors_by_dimension():
    """
Generate long-term attractor and one-dimensional time-series figures.
"""
    SYSTEMS_3D = ['Lorenz', 'Chen', 'Lü']
    DIM_LABELS = ['X', 'Y', 'Z']

    for sys_name in SYSTEMS_3D:
        print(f"\n -> Rendering dimension-wise {sys_name} attractor...")

        file_path_base = os.path.join(RESULTS_DIR, f'traj_BINN_{sys_name}_seed{SEED}.npz')
        if not os.path.exists(file_path_base):
            print(f"    [SKIP] File not found")
            continue

        data_base = np.load(file_path_base)
        true_traj = data_base['true'][:PLOT_LEN]

        fig, axes = plt.subplots(3, 1, figsize=(16, 12))

        title_font = times_font.copy(); title_font.set_size(24); title_font.set_weight('bold')
        label_font = times_font.copy(); label_font.set_size(20)
        tick_font = times_font.copy(); tick_font.set_size(16)
        legend_font = times_font.copy(); legend_font.set_size(18)

        steps = np.arange(PLOT_LEN)

        for dim_idx, (ax, dim_label) in enumerate(zip(axes, DIM_LABELS)):
            ax.plot(steps, true_traj[:, dim_idx],
                    color='black', lw=1.5, alpha=0.9,
                    label='Ground Truth', zorder=10)

            for model_name, style in sorted(MODELS_TO_PLOT.items(), key=lambda x: x[1]['zorder']):
                m_path = os.path.join(RESULTS_DIR, f'traj_{model_name}_{sys_name}_seed{SEED}.npz')

                if os.path.exists(m_path):
                    pred_traj = np.load(m_path)['pred'][:PLOT_LEN, dim_idx]
                    ax.plot(steps, pred_traj,
                            color=style['color'], lw=style['lw'],
                            linestyle=style['linestyle'],
                            label=style['label'],
                            alpha=style['alpha'], zorder=style['zorder'])

            ax.set_ylabel(f'{dim_label}-Axis', fontproperties=label_font)
            ax.set_xlim(0, PLOT_LEN)
            ax.grid(True, linestyle='--', alpha=0.5)

            for label in (ax.get_xticklabels() + ax.get_yticklabels()):
                label.set_fontproperties(tick_font)

            ax.text(0.02, 0.95, f'({dim_label})', transform=ax.transAxes,
                   fontproperties=title_font, fontsize=20,
                   verticalalignment='top')

            if dim_idx == 0:
                ax.legend(loc='upper right', prop=legend_font, frameon=False, ncol=6)

        axes[-1].set_xlabel('Time Steps', fontproperties=label_font)
        fig.suptitle(f'{sys_name} Attractor - Dimension-wise Comparison',
                    fontproperties=title_font, y=0.995)

        plt.tight_layout()
        save_path = os.path.join(IMAGE_DIR, f'Figure_Attractor_Dim_{sys_name}.png')
        plt.savefig(save_path, dpi=600, bbox_inches='tight')
        plt.show()
        print(f"  [Saved] {save_path}")


def plot_attractors_1d():
    """
Generate long-term attractor and one-dimensional time-series figures.
"""
    SYSTEMS_1D = ['MackeyGlass', 'ETTh1']
    PLOT_LEN_1D = 1000

    fig, axes = plt.subplots(2, 1, figsize=(18, 10))

    title_font = times_font.copy(); title_font.set_size(26)
    label_font = times_font.copy(); label_font.set_size(22)
    tick_font = times_font.copy(); tick_font.set_size(18)
    legend_font = times_font.copy(); legend_font.set_size(18)

    subplot_labels = ['(a)', '(b)']

    for idx, sys_name in enumerate(SYSTEMS_1D):
        ax = axes[idx]
        print(f" -> Rendering 1D {sys_name}...")

        gt_path = os.path.join(RESULTS_DIR, f'traj_BINN_{sys_name}_seed{SEED}.npz')
        if not os.path.exists(gt_path):
            print(f"    [SKIP] File not found")
            continue

        gt_data = np.load(gt_path)
        true_traj = gt_data['true'][:PLOT_LEN_1D, 0]
        steps = np.arange(PLOT_LEN_1D)

        ax.plot(steps, true_traj, color='black', lw=1.5, alpha=0.9,
                label='Ground Truth', zorder=10)

        for model_name, style in sorted(MODELS_TO_PLOT.items(), key=lambda x: x[1]['zorder']):
            m_path = os.path.join(RESULTS_DIR, f'traj_{model_name}_{sys_name}_seed{SEED}.npz')
            if not os.path.exists(m_path):
                continue

            pred = np.load(m_path)['pred'][:PLOT_LEN_1D, 0]
            ax.plot(steps, pred,
                   color=style['color'],
                   linestyle=style['linestyle'],
                   lw=style['lw'], alpha=style['alpha'],
                   label=style['label'],
                   zorder=style['zorder'])

        ax.set_title(f'{subplot_labels[idx]} {sys_name} - Long-Term Prediction',
                    fontproperties=title_font, y=1.02)
        ax.set_xlabel('Time Steps', fontproperties=label_font)
        ax.set_ylabel('Value', fontproperties=label_font)
        ax.legend(prop=legend_font, loc='upper right', frameon=False, ncol=6)
        ax.grid(True, linestyle='--', alpha=0.5)

        for label in (ax.get_xticklabels() + ax.get_yticklabels()):
            label.set_fontproperties(tick_font)

    plt.tight_layout()
    save_path = os.path.join(IMAGE_DIR, 'Figure_LongTerm_1D_TimeSeries.png')
    plt.savefig(save_path, dpi=600, bbox_inches='tight')
    plt.show()
    print(f"\n[Saved] {save_path}")


if __name__ == "__main__":
    print("=" * 60)
    print("  Attractor Reconstruction Plots")
    print('  - 3D Attractor (combined view)')
    print("  - Dimension-wise (X, Y, Z) (dimension-wise)")
    print("  - 1D Time Series (MackeyGlass, ETTh1)")
    print("=" * 60)

    plot_attractors_3d()

    plot_attractors_by_dimension()

    plot_attractors_1d()

    print("\n>>> Done!")


