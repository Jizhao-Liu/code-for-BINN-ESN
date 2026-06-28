#!/usr/bin/env python3
"""
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

RESULTS_DIR = 'results_long_term'
OUTPUT_DIR = 'image'
os.makedirs(OUTPUT_DIR, exist_ok=True)

SYSTEMS_TO_TEST = ['Lorenz', 'Chen', 'Lü', 'MackeyGlass', 'ETTh1']
SEED_TO_PLOT = 0
PLOT_STEPS = 2000

font_path = '/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman.ttf'
if os.path.exists(font_path):
    print(f"Font: Times New Roman")
    times_font = FontProperties(fname=font_path)
else:
    times_font = FontProperties()

MODEL_COLORS = {
    'BINN': '#9467BD',
    'ESN': '#ff7f0e',
    'LSTM': '#e41a1c',
    'TCN': '#4daf4a',
    'TF': '#1f77b4',
}


def compute_recurrence_matrix(traj, percentage=15):
    n = len(traj)
    dist_matrix = np.abs(traj[:, np.newaxis] - traj[np.newaxis, :])

    sorted_dists = np.sort(dist_matrix.flatten())
    threshold_idx = int(len(sorted_dists) * percentage / 100)
    threshold = sorted_dists[threshold_idx]

    rp = (dist_matrix <= threshold).astype(float)
    return rp


def plot_recurrence_for_system(sys_name):
    print(f"\n>>> Processing System: {sys_name}")

    models_to_plot = ['BINN', 'ESN', 'LSTM', 'TCN', 'TF']
    n_models = len(models_to_plot)

    fig, axes = plt.subplots(1, n_models + 1, figsize=(4 * (n_models + 1), 5))

    title_font = times_font.copy(); title_font.set_size(22); title_font.set_weight('bold')

    # Ground Truth
    file_path = os.path.join(RESULTS_DIR, f'traj_BINN_{sys_name}_seed{SEED_TO_PLOT}.npz')
    if os.path.exists(file_path):
        data = np.load(file_path)
        true_traj = data['true'][:PLOT_STEPS, 0]

        rp_matrix = compute_recurrence_matrix(true_traj, percentage=15)

        ax = axes[0]
        ax.imshow(rp_matrix, cmap='binary', origin='lower')
        ax.set_title('Ground Truth', fontproperties=title_font)
        ax.set_xticks([]); ax.set_yticks([])
    else:
        axes[0].text(0.5, 0.5, 'No Data', ha='center')

    for i, model_name in enumerate(models_to_plot):
        ax = axes[i + 1]

        m_path = os.path.join(RESULTS_DIR, f'traj_{model_name}_{sys_name}_seed{SEED_TO_PLOT}.npz')

        if os.path.exists(m_path):
            data = np.load(m_path)
            pred_traj = data['pred'][:PLOT_STEPS, 0]

            rp_matrix = compute_recurrence_matrix(pred_traj, percentage=15)

            ax.imshow(rp_matrix, cmap='binary', origin='lower')

            display_name = 'BINN-ESN' if model_name == 'BINN' else model_name
            if model_name == 'TF':
                display_name = 'Transformer'
            ax.set_title(display_name, fontproperties=title_font)
            ax.set_xticks([]); ax.set_yticks([])
        else:
            ax.text(0.5, 0.5, 'No Data', ha='center')

    plt.suptitle(f'Reccurrence Plots ({sys_name})', fontproperties=title_font, y=1.02, fontsize=26)
    plt.tight_layout()

    save_path = os.path.join(OUTPUT_DIR, f'Recurrence_Plot_{sys_name}.png')
    plt.savefig(save_path, dpi=600, bbox_inches='tight')
    plt.show()
    print(f"  [Saved] {save_path}")


if __name__ == "__main__":
    print("=" * 60)
    print("  Recurrence Plot Visualization (5 Models)")
    print("=" * 60)

    for sys_name in SYSTEMS_TO_TEST:
        plot_recurrence_for_system(sys_name)

    print("\n>>> Done!")