#!/usr/bin/env python3
"""
Generate short-term trajectory and error-distribution figures.
"""

import numpy as np
import matplotlib.pyplot as plt
import warnings
import seaborn as sns
import os
from matplotlib.font_manager import FontProperties
from matplotlib.ticker import MaxNLocator
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

plt.style.use('seaborn-v0_8-whitegrid')
warnings.filterwarnings('ignore', category=FutureWarning)

font_path = '/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman.ttf'
times_new_roman_font = FontProperties(fname=font_path) if os.path.exists(font_path) else FontProperties()
print(f"Font: {'Times New Roman' if os.path.exists(font_path) else 'Default'}")

colors = {
    'BINN': '#9467BD',
    'ESN': '#ff7f0e',
    'LSTM': '#e41a1c',
    'TCN': '#4daf4a',
    'TF': '#1f77b4',
}
linestyles = {'BINN': '--', 'ESN': ':', 'LSTM': '-', 'TCN': '-.', 'TF': '-'}
zorders = {'BINN': 5, 'ESN': 3, 'LSTM': 4, 'TCN': 2, 'TF': 1}

if __name__ == '__main__':
    print("\n--- Generating short-term visualizations ---")

    output_dir = 'image'
    input_dir = 'results_short_term'
    os.makedirs(output_dir, exist_ok=True)

    SYSTEMS = ['Lorenz', 'Chen', 'Lü']
    model_display_names = {
        'BINN': 'BINN-ESN',
        'ESN': 'ESN',
        'LSTM': 'LSTM',
        'TCN': 'TCN',
        'TF': 'Transformer'
    }

    tick_size = 32
    label_size = 36
    title_size = 40
    legend_size = 34
    inset_title_size = 18

    for system_name in SYSTEMS:
        print(f"\nProcessing: {system_name}...")
        results_for_plot = {}

        for model_key in model_display_names.keys():
            filepath = os.path.join(input_dir, f"traj_{model_key}_{system_name}_seed0.npz")
            try:
                data = np.load(filepath)
                results_for_plot[model_key] = {
                    'predictions': data['pred'],
                    'ground_truth': data['true']
                }
                print(f"  Loaded {model_key}: pred={data['pred'].shape}, true={data['true'].shape}")
            except FileNotFoundError:
                print(f"  [SKIP] {model_key}: file not found")
            except Exception as e:
                print(f"  [ERROR] {model_key}: {e}")

        if len(results_for_plot) < len(model_display_names):
            print(f"  [WARN] Missing models for {system_name}, found {len(results_for_plot)}/{len(model_display_names)}")
            if len(results_for_plot) == 0:
                continue

        # ============================================================
        # ============================================================
        fig, axes = plt.subplots(1, 3, figsize=(28, 9))
        fig.suptitle(f'Single-Step Prediction on {system_name} System', fontproperties=times_new_roman_font, fontsize=42, y=1.02)

        plot_len = 200
        time_steps = np.arange(plot_len)
        ground_truth = results_for_plot['BINN']['ground_truth']
        n_dims = ground_truth.shape[1]

        if n_dims == 1:
            axis_labels = ['Value']
        elif n_dims == 2:
            axis_labels = ['X', 'Y']
        else:
            axis_labels = ['X', 'Y', 'Z']

        for i, axis_label in enumerate(axis_labels):
            ax = axes[i]

            preds_binn = results_for_plot['BINN']['predictions']
            error = np.abs(preds_binn[:plot_len, i] - ground_truth[:plot_len, i])
            window_size = 40
            max_err_idx = np.argmax(error)
            zoom_start_auto = max(0, max_err_idx - window_size // 2)
            zoom_end_auto = min(plot_len, max_err_idx + window_size // 2)

            # Ground Truth
            ax.plot(time_steps, ground_truth[:plot_len, i], '-', label='Ground Truth', color='black', lw=2, zorder=10)

            for model_key in model_display_names.keys():
                if model_key not in results_for_plot:
                    continue
                preds = results_for_plot[model_key]['predictions']
                if len(preds) < plot_len:
                    continue
                ax.plot(time_steps, preds[:plot_len, i],
                       label=model_display_names[model_key],
                       color=colors[model_key],
                       linestyle=linestyles[model_key],
                       lw=1.8, alpha=0.85, zorder=zorders[model_key])

            ax.set_xlabel(f'{axis_label}', fontproperties=times_new_roman_font, fontsize=label_size)
            ax.set_ylabel(f'{axis_label}-axis', fontproperties=times_new_roman_font, fontsize=label_size)
            ax.grid(True, which='major', linestyle='--', linewidth=0.5, alpha=0.6)
            for label in (ax.get_xticklabels() + ax.get_yticklabels()):
                label.set_fontproperties(times_new_roman_font)
                label.set_fontsize(tick_size)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5, prune='both'))

            ax_inset = inset_axes(ax, width="38%", height="38%", loc='lower right',
                                  bbox_to_anchor=(-0.02, 0.02, 1, 1), bbox_transform=ax.transAxes)
            zoom_time = np.arange(zoom_start_auto, zoom_end_auto)
            ax_inset.plot(zoom_time, ground_truth[zoom_start_auto:zoom_end_auto, i], '-', label='GT', color='black', lw=1.5, zorder=10)

            for model_key in model_display_names.keys():
                if model_key not in results_for_plot:
                    continue
                preds = results_for_plot[model_key]['predictions']
                if len(preds) < zoom_end_auto:
                    continue
                ax_inset.plot(zoom_time, preds[zoom_start_auto:zoom_end_auto, i],
                             label=model_display_names[model_key],
                             color=colors[model_key],
                             linestyle=linestyles[model_key],
                             lw=1.2, alpha=0.85, zorder=zorders[model_key])

            ax_inset.set_xlim(zoom_start_auto, zoom_end_auto)
            ax_inset.set_title(f't={zoom_start_auto}-{zoom_end_auto}', fontproperties=times_new_roman_font, fontsize=inset_title_size, pad=2)
            ax_inset.grid(True, which='major', linestyle='--', linewidth=0.4, alpha=0.5)
            for label in (ax_inset.get_xticklabels() + ax_inset.get_yticklabels()):
                label.set_fontproperties(times_new_roman_font)
                label.set_fontsize(inset_title_size - 2)

            ax.axvspan(zoom_start_auto, zoom_end_auto, alpha=0.06, color='blue')

        legend_font = times_new_roman_font.copy()
        legend_font.set_size(legend_size)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, prop=legend_font,
                  loc='lower center', ncol=6, frameon=False,
                  bbox_to_anchor=(0.5, -0.06))

        plt.tight_layout(rect=[0, 0.03, 1, 0.98])
        save_path = os.path.join(output_dir, f"single_step_trajectory_{system_name}.png")
        plt.savefig(save_path, dpi=600, bbox_inches='tight')
        print(f"  [SAVED] {save_path}")
        plt.show()
        plt.close()

        # ============================================================
        # ============================================================
        fig, axes = plt.subplots(1, 3, figsize=(28, 8))
        fig.suptitle(f'Error Distribution on {system_name} System', fontproperties=times_new_roman_font, fontsize=42, y=1.02)
        legend_font = times_new_roman_font.copy()
        legend_font.set_size(legend_size)

        for i, axis_label in enumerate(axis_labels):
            ax = axes[i]
            for model_key in model_display_names.keys():
                if model_key not in results_for_plot:
                    continue
                pr = results_for_plot[model_key]['predictions']
                gt = results_for_plot[model_key]['ground_truth']
                min_len = min(len(pr), len(gt))
                error = pr[:min_len, i] - gt[:min_len, i]
                sns.kdeplot(error, ax=ax, label=model_display_names[model_key],
                           fill=True, alpha=0.3, color=colors[model_key], linewidth=2)

            ax.set_title(f'{axis_label}-axis', fontproperties=times_new_roman_font, fontsize=title_size)
            ax.set_xlabel('Prediction Error', fontproperties=times_new_roman_font, fontsize=label_size)
            for label in (ax.get_xticklabels() + ax.get_yticklabels()):
                label.set_fontproperties(times_new_roman_font)
                label.set_fontsize(tick_size)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
            ax.grid(True, which='major', linestyle='--', linewidth=0.5, alpha=0.5)

            if i == 0:
                ax.set_ylabel('Density', fontproperties=times_new_roman_font, fontsize=label_size)
                ax.legend(prop=legend_font, loc='upper right', frameon=False)
            if i == 1:
                ax.legend(prop=legend_font, loc='upper right', frameon=False)

        plt.tight_layout(rect=[0, 0, 1, 0.95])
        save_path2 = os.path.join(output_dir, f"single_step_error_dist_{system_name}.png")
        plt.savefig(save_path2, dpi=600, bbox_inches='tight')
        print(f"  [SAVED] {save_path2}")
        plt.show()
        plt.close()

    print("\n>>> Done! Check image/ directory for outputs.")

