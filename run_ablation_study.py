#!/usr/bin/env python3
"""
Ablation experiment for the BINN-ESN variants.

The default run uses the reported Lorenz setting with seeds 0-2. Set
ABLATION_SYSTEMS, ABLATION_N_SEEDS, or ABLATION_SEEDS to run additional
systems or random seeds.
"""

import os, sys, json, time, warnings, numpy as np, pandas as pd
from scipy.special import expit
from sklearn.metrics import mean_squared_error

try:
    from skopt import gp_minimize
    from skopt.space import Real, Integer
    from skopt.utils import use_named_args
    SKOPT_AVAILABLE = True
except ImportError:
    SKOPT_AVAILABLE = False

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import get_system_config, generate_data, Plugin_BINN_ESN, Standard_ESN, set_seed

RESULTS_DIR = 'results_ablation'
PARAMS_DIR = 'params_optimized'
os.makedirs(RESULTS_DIR, exist_ok=True)

def _parse_seeds():
    seeds_env = os.getenv('ABLATION_SEEDS', '').strip()
    if seeds_env:
        return [int(s.strip()) for s in seeds_env.split(',') if s.strip()]
    n_seeds = int(os.getenv('ABLATION_N_SEEDS', '3'))
    return list(range(n_seeds))


def _parse_systems():
    systems_env = os.getenv('ABLATION_SYSTEMS', '').strip()
    if systems_env:
        return [s.strip() for s in systems_env.split(',') if s.strip()]
    return ['Lorenz']


SEEDS = _parse_seeds()
SYSTEMS = _parse_systems()

warnings.filterwarnings('ignore')

# Optional enhancement for Full model only: keep ablations fixed (pure ablation),
# but allow extra budget to refine Full_BINN-ESN on the ablation split.
ENABLE_FULL_REFINEMENT = True
FULL_REFINEMENT_CALLS = int(os.getenv('FULL_REFINEMENT_CALLS', '30'))
FULL_LAMBDA_VPT = float(os.getenv('FULL_LAMBDA_VPT', '0.35'))
FULL_VPT_THRESHOLD = float(os.getenv('FULL_VPT_THRESHOLD', '0.5'))
FULL_VPT_HORIZON = int(os.getenv('FULL_VPT_HORIZON', '200'))

FULL_REFINE_SPACE = [
    Integer(700, 1500, name='res_size'),
    Real(0.1, 2.0, name='input_scale'),
    Real(0.05, 0.5, name='sparsity'),
    Real(0.5, 1.2, name='spectral_radius'),
    Real(0.1, 1.0, name='a'),
    Real(1e-9, 1e-2, 'log-uniform', name='reg'),
]


# =============================================================================
# Ablation variants
# =============================================================================
class Ablated_NoThreshold(Plugin_BINN_ESN):
    """Disable the dynamic threshold E."""
    def step(self, u_bias):
        p = self.params
        S = self.Win @ u_bias + self.W @ self.Y
        self.F = np.exp(-p['alpha_f']) * self.F + p['V_F'] * np.tanh(self.Mc) + S
        self.L = np.exp(-p['alpha_l']) * self.L + p['V_L'] * np.tanh(self.Wc)
        U = self.F * (1 + p['beta'] * self.L)
        # Remove the E contribution from the activation.
        self.E = np.zeros_like(self.E)
        activation = np.clip(U, -50, 50)
        self.Y = (1 - p['a']) * self.Y + p['a'] * expit(activation)
        return self.Y.copy()


class Ablated_NoCoupling(Plugin_BINN_ESN):
    """Disable the coupling term L."""
    def step(self, u_bias):
        p = self.params
        S = self.Win @ u_bias + self.W @ self.Y
        self.F = np.exp(-p['alpha_f']) * self.F + p['V_F'] * np.tanh(self.Mc) + S
        # Remove the F * (1 + beta * L) modulation.
        self.L = np.zeros_like(self.L)
        U = self.F
        E_next = np.exp(-p['alpha_e']) * self.E + p['V_E'] * self.Y
        activation = np.clip(U - E_next, -50, 50)
        self.Y = (1 - p['a']) * self.Y + p['a'] * expit(activation)
        self.E = E_next
        return self.Y.copy()


# =============================================================================
# Helper functions
# =============================================================================
def calculate_vpt(model, drive, start, targets, threshold=0.5):
    model.reset()
    for x in drive:
        model.step(np.hstack([1, x]).reshape(-1, 1))
    curr, vpt = start, 0
    for t in range(len(targets)):
        u = np.hstack([1, curr]).reshape(-1, 1)
        s = model.step(u)
        pred = model.Wout @ np.vstack([u, s]).flatten()
        if not np.isfinite(pred).all(): break
        if np.linalg.norm(pred - targets[t]) > threshold: break
        vpt += 1
        curr = pred
        if np.max(np.abs(curr)) > 100: break
    return vpt


def evaluate_with_params(ModelClass, params, data, seed):
    """Train one model variant and evaluate MSE/VPT for one seed."""
    set_seed(seed)
    inputs, targets = data[:-1], data[1:]
    train_len, init_len = 16000, 1000
    X_t, Y_t = inputs[:train_len], targets[:train_len]
    drive = inputs[train_len - init_len:train_len]
    start_pts = inputs[train_len:]
    targets_test = targets[train_len:]
    test_len = len(targets_test)

    params = params.copy()
    params['seed'] = seed
    m = ModelClass(in_size=3, out_size=3, params=params)
    m.train(X_t, Y_t, init_len, params.get('reg', 1e-6))

    # MSE
    m.reset()
    for x in drive:
        m.step(np.hstack([1, x]).reshape(-1, 1))
    preds = []
    for i in range(test_len):
        u = np.hstack([1, start_pts[i]]).reshape(-1, 1)
        s = m.step(u)
        preds.append(m.Wout @ np.vstack([u, s]).flatten())
    preds = np.array(preds)
    mse = mean_squared_error(targets_test, preds) if np.all(np.isfinite(preds)) else 1e5
    vpt = calculate_vpt(m, drive, start_pts[0], targets_test)
    return {'mse': mse, 'vpt': vpt}


def refine_full_binn_params(data, seed, base_params):
    """Optionally refine the full BINN-ESN backbone on the ablation split."""
    if not SKOPT_AVAILABLE:
        return base_params

    set_seed(seed)
    search_len, val_len, init_len = 10000, 1000, 1000
    X_s = data[:search_len - 1]
    Y_s = data[1:search_len]
    X_opt, Y_opt = X_s[:-val_len], Y_s[:-val_len]
    Y_val = Y_s[-val_len:]

    def vpt_proxy(preds, targets, threshold=0.5):
        max_h = min(len(preds), len(targets), FULL_VPT_HORIZON)
        if max_h <= 0:
            return 0
        for t in range(max_h):
            if np.linalg.norm(preds[t] - targets[t]) > threshold:
                return t
        return max_h

    fixed_mccnn = {
        'alpha_f': base_params.get('alpha_f', 0.5),
        'alpha_l': base_params.get('alpha_l', 0.5),
        'alpha_e': base_params.get('alpha_e', 0.5),
        'beta': base_params.get('beta', 5.0),
        'V_F': base_params.get('V_F', 0.5),
        'V_L': base_params.get('V_L', 0.5),
        'V_E': base_params.get('V_E', 0.5),
    }

    @use_named_args(FULL_REFINE_SPACE)
    def objective(**x):
        try:
            params = {**x, **fixed_mccnn, 'seed': seed}
            model = Plugin_BINN_ESN(in_size=3, out_size=3, params=params)
            model.train(X_opt, Y_opt, init_len, params.get('reg', 1e-6))
            warmup, start = X_opt[-init_len:], X_opt[-1]
            preds = model.predict_freerun(start, 50, warmup_data=warmup)
            if not np.all(np.isfinite(preds)):
                return 1e5
            preds = np.clip(preds, -100, 100)
            mse50 = mean_squared_error(Y_val[:50], preds)

            # Composite objective: short-term accuracy + long-term stability proxy.
            preds_long = model.predict_freerun(start, FULL_VPT_HORIZON, warmup_data=warmup)
            if not np.all(np.isfinite(preds_long)):
                return 1e5
            preds_long = np.clip(preds_long, -100, 100)
            vpt_p = vpt_proxy(preds_long, Y_val[:FULL_VPT_HORIZON], FULL_VPT_THRESHOLD)
            vpt_penalty = max(0.0, 1.0 - (vpt_p / max(1, FULL_VPT_HORIZON)))

            score = np.log(mse50 + 1e-12) + FULL_LAMBDA_VPT * vpt_penalty
            return min(score, 10.0)
        except Exception:
            return 1e5

    x0 = []
    for dim in FULL_REFINE_SPACE:
        v = base_params.get(dim.name, (dim.low + dim.high) / 2)
        v = float(np.clip(v, dim.low, dim.high))
        if isinstance(dim, Integer):
            v = int(round(v))
        x0.append(v)

    res = gp_minimize(
        objective,
        FULL_REFINE_SPACE,
        n_calls=FULL_REFINEMENT_CALLS,
        x0=x0,
        random_state=seed,
        n_jobs=-1,
        verbose=False,
    )

    refined = {dim.name: val for dim, val in zip(FULL_REFINE_SPACE, res.x)}
    refined.update(fixed_mccnn)
    refined['seed'] = seed
    return refined


# =============================================================================
# Main program
# =============================================================================
EXPERIMENTS_ORDER = [
    ('Full_BINN-ESN',        'load'),
    ('Ablated_NoThreshold',  'ablate'),
    ('Ablated_NoCoupling',   'ablate'),
    ('Standard_ESN',         'load'),
]

CONFIG = get_system_config()


def _write_model_summary(sys_name, model_name, rows):
    """Write per-seed metrics and aggregate summary for one model."""
    td = os.path.join(RESULTS_DIR, sys_name, model_name)
    os.makedirs(td, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(td, 'per_seed_metrics.csv'), index=False)

    valid = df[(df['mse'].notna()) & (df['vpt'].notna())]
    summary = {
        'mse_mean': float(valid['mse'].mean()) if not valid.empty else np.nan,
        'mse_median': float(valid['mse'].median()) if not valid.empty else np.nan,
        'mse_std': float(valid['mse'].std(ddof=0)) if not valid.empty else np.nan,
        'vpt_mean': float(valid['vpt'].mean()) if not valid.empty else np.nan,
        'vpt_median': float(valid['vpt'].median()) if not valid.empty else np.nan,
        'vpt_std': float(valid['vpt'].std(ddof=0)) if not valid.empty else np.nan,
        'n_seeds': int(len(valid)),
    }
    pd.DataFrame([summary]).to_csv(os.path.join(td, 'metrics_summary.csv'), index=False)


def main():
    print("=" * 70)
    print("  Ablation experiment")
    print("  - Full/ESN: load optimized parameters")
    print("  - Ablated: load full BINN-ESN backbone and disable E/L")
    print(f"  - Systems={SYSTEMS}, Seeds={SEEDS}")
    print(f"  - Full refinement: {ENABLE_FULL_REFINEMENT}, calls={FULL_REFINEMENT_CALLS}, lambda={FULL_LAMBDA_VPT}")
    print("=" * 70)
    overall = time.time()

    for sys_name in SYSTEMS:
        sys_func, _ = CONFIG[sys_name]
        print(f"\n{'='*60}\n>>> System: {sys_name}\n{'='*60}")

        for model_name, mode in EXPERIMENTS_ORDER:
            print(f"\n>> {model_name}")
            model_rows = []
            for seed in SEEDS:
                t0 = time.time()

                # Generate data.
                set_seed(seed)
                data_raw, _ = generate_data(sys_func, n_points=22000, seed=seed)
                data = data_raw[2000:]

                # Load parameters.
                if mode == 'load':
                    tag = 'BINN' if 'BINN' in model_name else 'ESN'
                    fname = f'{tag}_{sys_name}_seed{seed}.json'
                    fpath = os.path.join(PARAMS_DIR, fname)
                    with open(fpath) as f:
                        best = json.load(f)
                    best['seed'] = seed
                    ModelClass = Plugin_BINN_ESN if 'BINN' in model_name else Standard_ESN
                    if model_name == 'Full_BINN-ESN' and ENABLE_FULL_REFINEMENT:
                        best = refine_full_binn_params(data, seed, best)
                        print(f"  [{model_name}] seed={seed}: loaded + refined({FULL_REFINEMENT_CALLS} calls)")
                    else:
                        print(f"  [{model_name}] seed={seed}: loaded")

                else:  # ablate
                    # Load the same-seed BINN backbone before ablation.
                    binn_fname = f'BINN_{sys_name}_seed{seed}.json'
                    with open(os.path.join(PARAMS_DIR, binn_fname)) as f:
                        best = json.load(f)
                    best['seed'] = seed
                    ModelClass = Ablated_NoThreshold if 'Threshold' in model_name else Ablated_NoCoupling
                    print(f"  [{model_name}] seed={seed}: ablating E/L from BINN backbone")

                # Evaluate.
                metrics = evaluate_with_params(ModelClass, best, data, seed)
                print(f"  [{model_name}] seed={seed}: MSE={metrics['mse']:.6f}, VPT={metrics['vpt']}")

                # Save.
                td = os.path.join(RESULTS_DIR, sys_name, model_name, f'trial_{seed}')
                os.makedirs(td, exist_ok=True)
                pd.DataFrame([best]).to_csv(os.path.join(td, 'best_params.csv'), index=False)
                pd.DataFrame([metrics]).to_csv(os.path.join(td, 'metrics.csv'), index=False)
                model_rows.append({'seed': seed, 'mse': metrics['mse'], 'vpt': metrics['vpt']})

                print(f"  seed={seed} done in {time.time()-t0:.1f}s")

            _write_model_summary(sys_name, model_name, model_rows)

    print(f"\n>>> Done! {(time.time()-overall)/60:.1f} minutes")
    print_summary()


def print_summary():
    print("\n" + "="*70)
    print(" Summary")
    print("="*70)
    models = ['Full_BINN-ESN', 'Ablated_NoThreshold', 'Ablated_NoCoupling', 'Standard_ESN']
    for sys_name in SYSTEMS:
        print(f"\n>>> {sys_name}")
        for mn in models:
            mdir = os.path.join(RESULTS_DIR, sys_name, mn)
            if not os.path.exists(mdir):
                print(f"  {mn}: NO DATA"); continue
            files = sorted([f for f in os.listdir(mdir) if f.startswith('trial_')])
            if not files:
                print(f"  {mn}: NO DATA"); continue
            mses, vpts = [], []
            for tf in files:
                df = pd.read_csv(os.path.join(mdir, tf, 'metrics.csv'))
                mses.append(df['mse'].iloc[0]); vpts.append(df['vpt'].iloc[0])
            print(f"  {mn:22s}  MSE={np.mean(mses):.2e}  VPT={np.mean(vpts):.1f} +/- {np.std(vpts):.1f}")


if __name__ == "__main__":
    main()

