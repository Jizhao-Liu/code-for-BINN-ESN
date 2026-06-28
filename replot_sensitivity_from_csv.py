#!/usr/bin/env python3
"""
Replot sensitivity-analysis figures from existing CSV files.

  - results_sensitivity/figure_sensitivity_alpha_e.png
  - results_sensitivity/figure_sensitivity_all_params.png
"""

import argparse
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.font_manager import FontProperties


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

PARAM_META = {
    'alpha_f': {'label': r'$\alpha_f$', 'log_x': True},
    'alpha_l': {'label': r'$\alpha_l$', 'log_x': True},
    'alpha_e': {'label': r'$\alpha_e$', 'log_x': True},
    'beta': {'label': r'$\beta$', 'log_x': False},
    'spectral_radius': {'label': r'$\rho$', 'log_x': False},
    'V_F': {'label': r'$V_F$', 'log_x': True},
}


def get_tnr_font() -> FontProperties:
    """Return Times New Roman font property with fallback."""
    preferred_paths = [
        '/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman.ttf',
        '/usr/share/fonts/truetype/msttcorefonts/times.ttf',
    ]
    for p in preferred_paths:
        if os.path.exists(p):
            return FontProperties(fname=p)
    return FontProperties(family='Times New Roman')


def apply_plot_style() -> None:
    """Apply global style for publication-ready readability."""
    plt.rcParams['font.family'] = 'Times New Roman'
    plt.rcParams['font.size'] = 22
    plt.rcParams['axes.titlesize'] = 32
    plt.rcParams['axes.labelsize'] = 28
    plt.rcParams['xtick.labelsize'] = 22
    plt.rcParams['ytick.labelsize'] = 22


def load_csv_or_fail(csv_path: str) -> pd.DataFrame:
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f'CSV not found: {csv_path}')
    df = pd.read_csv(csv_path)
    required_cols = {'value', 'mse', 'vpt'}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f'CSV is missing columns {sorted(missing)}: {csv_path}')
    return df


def plot_alpha_e(df_alpha_e: pd.DataFrame, out_path: str, tnr_font: FontProperties, dpi: int) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(18, 7))

    ax = axes[0]
    ax.plot(df_alpha_e['value'], df_alpha_e['mse'], 'o-', color='#e41a1c', markersize=8, linewidth=2)
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel(r'$\alpha_e$ (Activity Decay Factor)', fontproperties=tnr_font, fontsize=30)
    ax.set_ylabel('MSE (Log Scale)', fontproperties=tnr_font, fontsize=30)
    ax.set_title('Short-Term Accuracy vs. ' + r'$\alpha_e$', fontproperties=tnr_font, fontsize=34)
    ax.grid(True, which='both', linestyle='--', alpha=0.5)
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_fontproperties(tnr_font)
        label.set_fontsize(24)

    ax = axes[1]
    ax.plot(df_alpha_e['value'], df_alpha_e['vpt'], 's-', color='#4daf4a', markersize=8, linewidth=2)
    ax.set_xscale('log')
    ax.set_xlabel(r'$\alpha_e$ (Activity Decay Factor)', fontproperties=tnr_font, fontsize=30)
    ax.set_ylabel('VPT (Steps)', fontproperties=tnr_font, fontsize=30)
    ax.set_title('Long-Term Stability vs. ' + r'$\alpha_e$', fontproperties=tnr_font, fontsize=34)
    ax.grid(True, which='both', linestyle='--', alpha=0.5)
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_fontproperties(tnr_font)
        label.set_fontsize(24)

    plt.tight_layout()
    plt.savefig(out_path, dpi=dpi, bbox_inches='tight')
    plt.close(fig)


def plot_all_params(all_results: dict, out_path: str, tnr_font: FontProperties, dpi: int) -> None:
    n_cols = 3
    n_rows = 4
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(26, 22))

    param_names = ['alpha_f', 'alpha_l', 'alpha_e', 'beta', 'spectral_radius', 'V_F']

    for idx, param_name in enumerate(param_names):
        df_result = all_results[param_name]
        meta = PARAM_META[param_name]

        if idx < 3:
            col = idx
            mse_row, vpt_row = 0, 1
        else:
            col = idx - 3
            mse_row, vpt_row = 2, 3

        ax = axes[mse_row, col]
        ax.plot(df_result['value'], df_result['mse'], 'o-', color='#e41a1c', markersize=6, linewidth=1.5)
        if meta['log_x']:
            ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_ylabel('MSE', fontproperties=tnr_font, fontsize=28)
        ax.set_xlabel(meta['label'], fontproperties=tnr_font, fontsize=28)
        ax.set_title(f'MSE: {param_name}', fontproperties=tnr_font, fontsize=30)
        ax.grid(True, which='both', linestyle='--', alpha=0.4)
        for label in ax.get_xticklabels() + ax.get_yticklabels():
            label.set_fontproperties(tnr_font)
            label.set_fontsize(23)

        ax = axes[vpt_row, col]
        ax.plot(df_result['value'], df_result['vpt'], 's-', color='#4daf4a', markersize=6, linewidth=1.5)
        if meta['log_x']:
            ax.set_xscale('log')
        ax.set_ylabel('VPT', fontproperties=tnr_font, fontsize=28)
        ax.set_xlabel(meta['label'], fontproperties=tnr_font, fontsize=28)
        ax.set_title(f'VPT: {param_name}', fontproperties=tnr_font, fontsize=30)
        ax.grid(True, which='both', linestyle='--', alpha=0.4)
        for label in ax.get_xticklabels() + ax.get_yticklabels():
            label.set_fontproperties(tnr_font)
            label.set_fontsize(23)

    plt.tight_layout()
    plt.savefig(out_path, dpi=dpi, bbox_inches='tight')
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description='Replot sensitivity figures from existing CSV files')
    parser.add_argument(
        '--results-dir',
        default=os.path.join(SCRIPT_DIR, 'results_sensitivity'),
        help='Directory containing sensitivity CSV files',
    )
    parser.add_argument(
        '--dpi',
        type=int,
        default=600,
        help='Directory containing sensitivity CSV files',
    )
    args = parser.parse_args()

    results_dir = os.path.abspath(args.results_dir)
    os.makedirs(results_dir, exist_ok=True)

    apply_plot_style()
    tnr_font = get_tnr_font()

    all_results = {}
    for param_name in ['alpha_f', 'alpha_l', 'alpha_e', 'beta', 'spectral_radius', 'V_F']:
        csv_path = os.path.join(results_dir, f'sensitivity_{param_name}.csv')
        all_results[param_name] = load_csv_or_fail(csv_path)

    alpha_e_out = os.path.join(results_dir, 'figure_sensitivity_alpha_e.png')
    plot_alpha_e(all_results['alpha_e'], alpha_e_out, tnr_font, args.dpi)
    print(f'[Saved] {alpha_e_out}')

    all_params_out = os.path.join(results_dir, 'figure_sensitivity_all_params.png')
    plot_all_params(all_results, all_params_out, tnr_font, args.dpi)
    print(f'[Saved] {all_params_out}')



if __name__ == '__main__':
    main()
