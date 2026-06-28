#!/usr/bin/env python3
"""
Generate 3D attractor reconstruction figures.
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

font_path = '/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman.ttf'
if os.path.exists(font_path):
    print(f"Font: Times New Roman")
    times_font = FontProperties(fname=font_path)
else:
    print(f"[WARNING] Font not found")
    times_font = FontProperties()

MODELS_TO_PLOT = {
    'BINN': {'color': '#9467BD', 'linestyle': '-',  'lw': 1.8, 'label': 'BINN-ESN',  'zorder': 11, 'alpha': 0.9},
    'ESN':  {'color': '#ff7f0e', 'linestyle': '--', 'lw': 1.8, 'label': 'ESN',        'zorder': 10, 'alpha': 0.9},
    'LSTM': {'color': '#e41a1c', 'linestyle': '-.', 'lw': 1.8, 'label': 'LSTM',       'zorder': 9,  'alpha': 0.9},
    'TCN':  {'color': '#4daf4a', 'linestyle': ':',  'lw': 1.8, 'label': 'TCN',        'zorder': 8,  'alpha': 0.9},
    'TF':   {'color': '#1f77b4', 'linestyle': '-',  'lw': 1.8, 'label': 'Transformer','zorder': 7,  'alpha': 0.9},
}


def plot_attractors():
    """
Generate 3D attractor reconstruction figures.
"""
    SYSTEMS = ['Lorenz', 'Chen', 'Lü']

    fig = plt.figure(figsize=(22, 7))
    subplot_labels = ['(a)', '(b)', '(c)']

    for i, sys_name in enumerate(SYSTEMS):
        ax = fig.add_subplot(1, 3, i + 1, projection='3d')
        print(f" -> Rendering {sys_name}...")

        file_path_base = os.path.join(RESULTS_DIR, f'traj_BINN_{sys_name}_seed{SEED}.npz')

        if not os.path.exists(file_path_base):
            print(f"    [SKIP] File not found: {file_path_base}")
            continue

        data_base = np.load(file_path_base)
        true_traj = data_base['true']
        plot_len = min(2500, len(true_traj))

        ax.plot(true_traj[:plot_len, 0], true_traj[:plot_len, 1], true_traj[:plot_len, 2],
                color='black', lw=1.2, alpha=0.8, label='Ground Truth', zorder=1)

        for model_name, style in sorted(MODELS_TO_PLOT.items(), key=lambda x: x[1]['zorder']):
            m_path = os.path.join(RESULTS_DIR, f'traj_{model_name}_{sys_name}_seed{SEED}.npz')

            if os.path.exists(m_path):
                pred_traj = np.load(m_path)['pred']
                ax.plot(pred_traj[:plot_len, 0], pred_traj[:plot_len, 1], pred_traj[:plot_len, 2],
                        color=style['color'], lw=style['lw'], linestyle=style['linestyle'],
                        label=style['label'], alpha=style['alpha'], zorder=style['zorder'])

        title_font = times_font.copy(); title_font.set_size(30)
        label_font = times_font.copy(); label_font.set_size(28)
        tick_font = times_font.copy(); tick_font.set_size(26)

        ax.set_title(f'{subplot_labels[i]} {sys_name} Attractor', fontproperties=title_font, pad=7, y=1.02)
        ax.set_xlabel('X', fontproperties=label_font, labelpad=15)
        ax.set_ylabel('Y', fontproperties=label_font, labelpad=15)
        ax.set_zlabel('Z', fontproperties=label_font, labelpad=15)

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

    legend_font = times_font.copy(); legend_font.set_size(26)
    fig.legend(ordered_handles, ordered_labels,
               loc='lower center', bbox_to_anchor=(0.5, 0.0),
               ncol=6, prop=legend_font, frameon=False)

    plt.subplots_adjust(left=0.02, right=1.0, top=0.95, bottom=0.15, wspace=0.00)

    save_path = os.path.join(IMAGE_DIR, 'Figure_Final_Attractor_Reconstruction_Compact.png')
    plt.savefig(save_path, dpi=600, bbox_inches='tight')
    plt.show()
    print(f"\n[Saved] {save_path}")


if __name__ == "__main__":
    print("=" * 60)
    print("  Long-Term Attractor Reconstruction")
    print("=" * 60)
    plot_attractors()

