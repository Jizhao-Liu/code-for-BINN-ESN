#!/usr/bin/env python3
"""
Activation State Distribution Analysis.

Compare reservoir activation distributions for BINN-ESN and ESN.
"""

import numpy as np
import matplotlib.pyplot as plt
import warnings
import seaborn as sns
import os
import json
from tqdm import tqdm
from matplotlib.font_manager import FontProperties

warnings.filterwarnings('ignore', category=FutureWarning)

font_path = '/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman.ttf'
if os.path.exists(font_path):
    print(f"Font: Times New Roman")
    times_new_roman_font = FontProperties(fname=font_path)
else:
    print(f"[WARNING] Font not found, using default")
    times_new_roman_font = FontProperties()

from common import get_system_config, generate_data, Plugin_BINN_ESN, Standard_ESN, set_seed

plt.style.use('seaborn-v0_8-whitegrid')


def run_activation_analysis():
    SYSTEM_TO_ANALYZE = 'Lorenz'
    REPRESENTATIVE_SEED = 0

    print(f"\n--- Activation Analysis for {SYSTEM_TO_ANALYZE.upper()} System ---")

    PARAM_DIR = 'params_optimized'
    MODELS_DIR = 'saved_models'
    output_dir = 'image'
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    SYSTEMS = get_system_config()
    sys_func, n_pts = SYSTEMS[SYSTEM_TO_ANALYZE]

    set_seed(REPRESENTATIVE_SEED)
    data_raw, scaler = generate_data(sys_func, n_pts, REPRESENTATIVE_SEED)
    data = data_raw[2000:]
    inputs = data[:-1]
    test_inputs_scaled = inputs[18000:20000]

    binn_param_file = os.path.join(PARAM_DIR, f'BINN_{SYSTEM_TO_ANALYZE}_seed{REPRESENTATIVE_SEED}.json')
    esn_param_file = os.path.join(PARAM_DIR, f'ESN_{SYSTEM_TO_ANALYZE}_seed{REPRESENTATIVE_SEED}.json')

    try:
        with open(binn_param_file, 'r') as f:
            binn_params = json.load(f)
        with open(esn_param_file, 'r') as f:
            esn_params = json.load(f)
    except FileNotFoundError as e:
        print(f"[ERROR] Parameter file not found: {e}")
        return

    binn_model = Plugin_BINN_ESN(in_size=3, out_size=3, params=binn_params)
    esn_model = Standard_ESN(in_size=3, out_size=3, params=esn_params)

    binn_model_file = os.path.join(MODELS_DIR, f'BINN_{SYSTEM_TO_ANALYZE}_seed{REPRESENTATIVE_SEED}.npz')
    esn_model_file = os.path.join(MODELS_DIR, f'ESN_{SYSTEM_TO_ANALYZE}_seed{REPRESENTATIVE_SEED}.npz')

    try:
        binn_model.load_model(binn_model_file)
        esn_model.load_model(esn_model_file)
    except FileNotFoundError as e:
        print(f"[ERROR] Model weights not found: {e}")
        print("Run ShortTerm.ipynb first to regenerate saved_models/ before this analysis.")
        return

    print("Collecting BINN-ESN states...")
    binn_model.reset()
    binn_states_history = []
    for t in tqdm(range(len(test_inputs_scaled)), desc="BINN-ESN", leave=False):
        u_with_bias = np.hstack([1, test_inputs_scaled[t]]).reshape(-1, 1)
        binn_model.step(u_with_bias)
        binn_states_history.append(binn_model.Y.copy().flatten())
    binn_states_flat = np.array(binn_states_history).flatten()

    print("Collecting ESN states...")
    esn_model.reset()
    esn_states_history = []
    for t in tqdm(range(len(test_inputs_scaled)), desc="ESN", leave=False):
        u_with_bias = np.hstack([1, test_inputs_scaled[t]]).reshape(-1, 1)
        esn_model.step(u_with_bias)
        esn_states_history.append(esn_model.Y.copy().flatten())
    esn_states_flat = np.array(esn_states_history).flatten()

    print("Plotting...")
    plt.figure(figsize=(12, 8))
    ax = plt.gca()

    sns.kdeplot(binn_states_flat, ax=ax, label='BINN-ESN', color='#e41a1c',
                fill=True, alpha=0.3, linewidth=2.5, clip=(-0.1, 1.1))
    sns.kdeplot(esn_states_flat, ax=ax, label='ESN', color='#4daf4a',
                fill=True, alpha=0.3, linewidth=2.5, clip=(-1.1, 1.1))

    ax.set_xlabel('Neuron Activation Value', fontproperties=times_new_roman_font, size=24)
    ax.set_ylabel('Probability Density', fontproperties=times_new_roman_font, size=24)

    legend_properties = times_new_roman_font.copy()
    legend_properties.set_size(22)
    ax.legend(loc='upper left', prop=legend_properties, frameon=False)

    for label in (ax.get_xticklabels() + ax.get_yticklabels()):
        label.set_fontproperties(times_new_roman_font)
        label.set_fontsize(24)

    ax.grid(True, which='both', linestyle='--', linewidth=0.7)
    plt.xlim(-1.2, 1.2)

    filename = f"activation_distribution_{SYSTEM_TO_ANALYZE}.png"
    filepath = os.path.join(output_dir, filename)

    plt.savefig(filepath, dpi=600, bbox_inches='tight')
    plt.show()
    print(f"\n[INFO] Saved to '{filepath}'")


if __name__ == '__main__':
    run_activation_analysis()
