#!/usr/bin/env python3
"""
Analyze model memory allocation.
"""

import numpy as np
import os
import json
import torch
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import warnings
from matplotlib.font_manager import FontProperties
warnings.filterwarnings('ignore')

from common import Plugin_BINN_ESN, Standard_ESN, TCNModel, TransformerTimeSeries

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
IMAGE_DIR = os.path.join(SCRIPT_DIR, 'results_memory')
os.makedirs(IMAGE_DIR, exist_ok=True)

PARAM_DIR = os.path.join(SCRIPT_DIR, 'params_optimized')
system_name = 'Lorenz'
seed = 0

def format_bytes(bytes_val):
    """
Analyze model memory allocation.
"""
    for unit in ['B', 'KB', 'MB', 'GB']:
        if bytes_val < 1024:
            return f"{bytes_val:.2f} {unit}"
        bytes_val /= 1024
    return f"{bytes_val:.2f} TB"

results = []
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

print("=" * 70)
print("=" * 70)

with open(os.path.join(PARAM_DIR, f'BINN_{system_name}_seed{seed}.json'), 'r') as f:
    binn_params = json.load(f)
with open(os.path.join(PARAM_DIR, f'ESN_{system_name}_seed{seed}.json'), 'r') as f:
    esn_params = json.load(f)
with open(os.path.join(PARAM_DIR, f'LSTM_{system_name}_seed{seed}.json'), 'r') as f:
    lstm_params = json.load(f)
with open(os.path.join(PARAM_DIR, f'TCN_{system_name}_seed{seed}.json'), 'r') as f:
    tcn_params = json.load(f)
with open(os.path.join(PARAM_DIR, f'TF_{system_name}_seed{seed}.json'), 'r') as f:
    tf_params = json.load(f)

dummy_X = np.random.randn(15000, 3)
dummy_Y = np.random.randn(15000, 3)

# ========== BINN-ESN ==========
binn_model = Plugin_BINN_ESN(in_size=3, out_size=3, params=binn_params)
binn_model.train(dummy_X, dummy_Y, init_len=1000, reg=1e-5)

def count_numpy_model_params(model):
    """
Analyze model memory allocation.
"""
    total_params = 0
    total_bytes = 0
    for attr_name in dir(model):
        if attr_name.startswith('_'):
            continue
        try:
            attr = getattr(model, attr_name)
            if isinstance(attr, np.ndarray):
                total_params += attr.size
                total_bytes += attr.nbytes
        except:
            pass
    return total_params, total_bytes

binn_params_count, binn_bytes = count_numpy_model_params(binn_model)
print(f"\n[BINN-ESN] Params: {binn_params_count:,}, Memory: {format_bytes(binn_bytes)}")
results.append({'Model': 'BINN-ESN', 'Params': binn_params_count, 'Memory_Bytes': binn_bytes})

# ========== Standard ESN ==========
esn_model = Standard_ESN(in_size=3, out_size=3, params=esn_params)
esn_model.train(dummy_X, dummy_Y, init_len=1000, reg=1e-5)
esn_params_count, esn_bytes = count_numpy_model_params(esn_model)
print(f"[Standard ESN] Params: {esn_params_count:,}, Memory: {format_bytes(esn_bytes)}")
results.append({'Model': 'ESN', 'Params': esn_params_count, 'Memory_Bytes': esn_bytes})

# ========== LSTM ==========
lstm_model = torch.nn.LSTM(
    input_size=3, hidden_size=int(lstm_params.get('hidden_size', 64)),
    num_layers=int(lstm_params.get('num_layers', 1)), batch_first=True,
    dropout=lstm_params.get('dropout', 0) if int(lstm_params.get('num_layers', 1)) > 1 else 0
).to(device)
dummy_input = torch.randn(32, 100, 3).to(device)
with torch.no_grad(): _ = lstm_model(dummy_input)
lstm_bytes = sum(p.element_size() * p.nelement() for p in lstm_model.parameters())
lstm_params_count = sum(p.nelement() for p in lstm_model.parameters())
print(f"[LSTM] Params: {lstm_params_count:,}, Memory: {format_bytes(lstm_bytes)}")
results.append({'Model': 'LSTM', 'Params': lstm_params_count, 'Memory_Bytes': lstm_bytes})

# ========== TCN ==========
channels = [int(tcn_params.get('num_channels_base', 32))] * 4
tcn_model = TCNModel(input_size=3, output_size=3, num_channels=channels,
                     kernel_size=int(tcn_params.get('kernel_size', 3)),
                     dropout=float(tcn_params.get('dropout', 0.2))).to(device)
with torch.no_grad(): _ = tcn_model(dummy_input)
tcn_bytes = sum(p.element_size() * p.nelement() for p in tcn_model.parameters())
tcn_params_count = sum(p.nelement() for p in tcn_model.parameters())
print(f"[TCN] Params: {tcn_params_count:,}, Memory: {format_bytes(tcn_bytes)}")
results.append({'Model': 'TCN', 'Params': tcn_params_count, 'Memory_Bytes': tcn_bytes})

# ========== Transformer ==========
tf_model = TransformerTimeSeries(input_dim=3, output_dim=3,
    feature_size=int(tf_params.get('feature_size', 32)),
    num_layers=int(tf_params.get('num_layers', 2)),
    dropout=float(tf_params.get('dropout', 0.1))).to(device)
with torch.no_grad(): _ = tf_model(dummy_input)
tf_bytes = sum(p.element_size() * p.nelement() for p in tf_model.parameters())
tf_params_count = sum(p.nelement() for p in tf_model.parameters())
print(f"[Transformer] Params: {tf_params_count:,}, Memory: {format_bytes(tf_bytes)}")
results.append({'Model': 'Transformer', 'Params': tf_params_count, 'Memory_Bytes': tf_bytes})

df_results = pd.DataFrame(results)
df_results['Memory_MB'] = df_results['Memory_Bytes'] / (1024**2)
df_results['Memory_Ratio_vs_BINN'] = df_results['Memory_Bytes'] / binn_bytes
df_results = df_results.sort_values('Memory_Bytes')

print("\n" + "=" * 70)
print(df_results[['Model', 'Params', 'Memory_MB', 'Memory_Ratio_vs_BINN']].to_string(index=False))


def get_tnr_font():
    """
Analyze model memory allocation.
"""
    preferred_paths = [
        '/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman.ttf',
        '/usr/share/fonts/truetype/msttcorefonts/times.ttf',
    ]
    for p in preferred_paths:
        if os.path.exists(p):
            return FontProperties(fname=p)
    return FontProperties(family='Times New Roman')


tnr_font = get_tnr_font()
plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['font.size'] = 22
plt.rcParams['axes.titlesize'] = 30
plt.rcParams['axes.labelsize'] = 26
plt.rcParams['xtick.labelsize'] = 22
plt.rcParams['ytick.labelsize'] = 22
plt.rcParams['legend.fontsize'] = 20

fig, axes = plt.subplots(1, 2, figsize=(20, 9))
colors = ['#e41a1c', '#4daf4a', '#1f77b4', '#ff7f0e', '#9467BD']

ax = axes[0]
bars = ax.bar(range(len(df_results)), df_results['Params']/1e6, color=colors, alpha=0.7, edgecolor='black')
ax.set_xticks(range(len(df_results)))
ax.set_xticklabels(df_results['Model'], fontproperties=tnr_font, rotation=20, ha='right')
ax.set_xlabel('Model', fontproperties=tnr_font, fontsize=28)
ax.set_ylabel('Parameters (Millions)', fontproperties=tnr_font, fontsize=30)
ax.set_title('Model Parameter Count', fontproperties=tnr_font, fontsize=32)
ax.grid(axis='y', linestyle='--', alpha=0.5)
for label in ax.get_xticklabels() + ax.get_yticklabels():
    label.set_fontproperties(tnr_font)
    label.set_fontsize(24)
for bar, val in zip(bars, df_results['Params']):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height(), f'{val/1e6:.2f}M', ha='center', va='bottom', fontproperties=tnr_font, fontsize=20)

ax = axes[1]
bars = ax.bar(range(len(df_results)), df_results['Memory_MB'], color=colors, alpha=0.7, edgecolor='black')
ax.set_xticks(range(len(df_results)))
ax.set_xticklabels(df_results['Model'], fontproperties=tnr_font, rotation=20, ha='right')
ax.set_xlabel('Model', fontproperties=tnr_font, fontsize=28)
ax.set_ylabel('Memory (MB)', fontproperties=tnr_font, fontsize=30)
ax.set_title('Runtime Memory Footprint', fontproperties=tnr_font, fontsize=32)
ax.grid(axis='y', linestyle='--', alpha=0.5)
for label in ax.get_xticklabels() + ax.get_yticklabels():
    label.set_fontproperties(tnr_font)
    label.set_fontsize(24)
for bar, row in zip(bars, df_results.itertuples()):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height(), f'{row.Memory_MB:.1f}MB', ha='center', va='bottom', fontproperties=tnr_font, fontsize=20)

plt.tight_layout()
plt.savefig(os.path.join(IMAGE_DIR, 'figure_memory_comparison.png'), dpi=600, bbox_inches='tight')

df_results['Memory_Formatted'] = df_results['Memory_Bytes'].apply(format_bytes)
df_results.to_csv(os.path.join(IMAGE_DIR, 'table_memory_allocation.csv'), index=False)
print(f'\n[Saved] {IMAGE_DIR}/figure_memory_comparison.png')
print(f'[Saved] {IMAGE_DIR}/table_memory_allocation.csv')
print('[Saved] image/table_memory_allocation.csv')


