import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from scipy.integrate import solve_ivp
from scipy.special import expit
from sklearn.preprocessing import StandardScaler
import os
import random
import math
import pandas as pd  

# =============================================================================
# Reproducibility helpers
# =============================================================================
def set_seed(seed):
    """
    Sets seeds for all random number generators to ensure strict reproducibility.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

# =============================================================================
# Dynamical system definitions
# =============================================================================
def get_system_config():
    """
    Return ODE definitions and default sequence lengths.
    """
    return {
        # Lorenz: sigma=10, rho=28, beta=8/3
        'Lorenz': (lambda t, s: [10*(s[1]-s[0]), s[0]*(28-s[2])-s[1], s[0]*s[1]-8/3*s[2]], 22000),
        # Chen: a=35, b=3, c=28
        'Chen':   (lambda t, s: [35*(s[1]-s[0]), (28-35)*s[0]-s[0]*s[2]+28*s[1], s[0]*s[1]-3*s[2]], 22000),
        # Lü: a=36, b=3, c=20
        'Lü':     (lambda t, s: [36*(s[1]-s[0]), -s[0]*s[2]+20*s[1], s[0]*s[1]-3*s[2]], 22000)
    }

def generate_data(system_func, n_points, seed):
    """
    Generate a chaotic trajectory and scale it using the training segment.

    The initial transient is excluded when fitting the scaler to avoid
    contaminating the normalization statistics.
    """
    # Generate raw trajectory.
    np.random.seed(seed)
    # Random initial states introduce a transient segment at the beginning.
    initial_state = np.random.rand(3) * 40 - 20
    t_span = (0, n_points * 0.005)
    
    sol = solve_ivp(system_func, t_span, initial_state, t_eval=np.linspace(0, t_span[1], n_points))
    data_raw = sol.y.T
    
    scaler = StandardScaler()
    
    # Exclude the physical-system washout from mean/std estimation.
    system_washout = 2000
    
    # Fit the scaler only on the training segment.
    fit_start_idx = system_washout
    fit_end_idx = 16000
    
    # Keep the scaler fit range valid for shorter sequences.
    if fit_end_idx > n_points:
        fit_end_idx = int(n_points * 0.8)
        
    # Fit on the stable-attractor segment only.
    scaler.fit(data_raw[fit_start_idx : fit_end_idx])
    
    # Apply the same scaler to the full trajectory.
    scaled_data = scaler.transform(data_raw)
    
    return scaled_data, scaler

def calculate_vpt(y_true, y_pred, threshold=0.5):
    """
    Valid prediction time (VPT).
    """
    row_norms = np.linalg.norm(y_true - y_pred, axis=1)
    std = np.std(y_true)
    if std < 1e-9: std = 1.0
    nrmse_steps = row_norms / std
    for i, err in enumerate(nrmse_steps):
        if err > threshold:
            return i
    return len(y_true)


# =============================================================================
# Mackey-Glass and real-world data helpers
# =============================================================================
def generate_mackey_glass(length=10000, tau=17, beta=0.2, gamma=0.1, n=10, dt=1.0, history_val=1.2):
    """
    Generates a Mackey-Glass time series using fourth-order Runge-Kutta.
    tau=17 is the standard value for chaotic behavior.
    """
    # Time steps
    steps = int(length / dt)
    history_steps = int(tau / dt)
    
    # Initialize series
    x = np.zeros(steps + history_steps)
    x[:history_steps] = history_val
    
    for t in range(history_steps, steps + history_steps - 1):
        x_tau = x[t - history_steps]
        
        k1 = dt * (beta * x_tau / (1 + x_tau**n) - gamma * x[t])
        
        x_tau_half = x[t - history_steps] 
        k2 = dt * (beta * x_tau_half / (1 + x_tau_half**n) - gamma * (x[t] + 0.5 * k1))
        k3 = dt * (beta * x_tau_half / (1 + x_tau_half**n) - gamma * (x[t] + 0.5 * k2))
        
        x_tau_next = x[t - history_steps + 1] if t - history_steps + 1 < len(x) else x_tau
        k4 = dt * (beta * x_tau_next / (1 + x_tau_next**n) - gamma * (x[t] + k3))
        
        x[t+1] = x[t] + (k1 + 2*k2 + 2*k3 + k4) / 6.0
        
    transient = min(1000, len(x) // 10)
    
    data_raw = x[history_steps + transient : ].reshape(-1, 1)
    
    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(data_raw)
    
    return scaled_data, scaler

def load_real_world_data(csv_path, target_col='OT', seq_len=96, pred_len=24, train_ratio=0.7):
    """
    Standard loader for multivariate real-world datasets like ETTh1, Weather, etc.
    Load numeric columns and fill missing values.
    """
    df = pd.read_csv(csv_path)
    
    cols_to_drop = [col for col in ['Id', 'id', 'Unnamed: 0'] if col in df.columns]
    if cols_to_drop:
        df = df.drop(columns=cols_to_drop)
        
    df_data = df.select_dtypes(include=[np.number])
    
    # =========================================================================
    # Clean missing values in real-world data.
    # =========================================================================
    df_data = df_data.ffill().bfill()
    df_data = df_data.dropna(axis=1, how='all')
    
    data = df_data.values
    mean = np.mean(data, axis=0)
    std = np.std(data, axis=0)
    std[std == 0] = 1e-8
    data = (data - mean) / std
    
    train_size = int(len(data) * train_ratio)
    train_data = data[:train_size]
    test_data = data[train_size:]
    
    return train_data, test_data, mean, std

# =============================================================================
# 2. Plugin_BINN_ESN (MCCNN Neuron) 
# =============================================================================
class Plugin_BINN_ESN:
    def __init__(self, in_size, out_size, params):
        self.in_size = in_size
        self.out_size = out_size
        self.res_size = int(params['res_size'])
        self.params = params
        
        rng = np.random.RandomState(params['seed'])
        
        # Input weights
        self.Win = (rng.rand(self.res_size, 1 + in_size) - 0.5) * params['input_scale']
        
        W_raw = rng.rand(self.res_size, self.res_size) - 0.5
        W_raw[rng.rand(*W_raw.shape) > params['sparsity']] = 0
        rho = np.max(np.abs(np.linalg.eigvals(W_raw)))
        self.W = params['spectral_radius'] * (W_raw / (rho + 1e-9))
        
        # MCCNN Internal Biases "uniform distribution U(-1, 1)"
        self.Mc = (rng.rand(self.res_size, 1) - 0.5) * 2.0
        self.Wc = (rng.rand(self.res_size, 1) - 0.5) * 2.0
        self.Wout = None
        self.reset()

    def reset(self):
        self.Y = np.zeros((self.res_size, 1))
        self.F = np.zeros((self.res_size, 1))
        self.L = np.zeros((self.res_size, 1))
        self.E = np.zeros((self.res_size, 1))

    # def step(self, u_bias):
    #     p = self.params
        
    #     # Eq 1
    #     S = self.Win @ u_bias + self.W @ self.Y
        
    #     # Eq 12: Feeding Input F
    #     self.F = np.exp(-p['alpha_f']) * self.F + p['V_F'] * np.tanh(self.Mc) + S
        
    #     # Eq 13: Couple Linking L
    #     self.L = np.exp(-p['alpha_l']) * self.L + p['V_L'] * np.tanh(self.Wc)
        
    #     # Eq 14: Modulation Product U
    #     U = self.F * (1 + p['beta'] * self.L)
        
    #     # Eq 15: Dynamic Activity E
    #     E_next = np.exp(-p['alpha_e']) * self.E + p['V_E'] * self.Y
        
    #     # Eq 16: Output Y (Leaky Integrator + Sigmoid)
    #     # expit is sigmoid. No clip needed as sigmoid is bounded (0, 1).
    #     activation = U - E_next
    #     self.Y = (1 - p['a']) * self.Y + p['a'] * expit(activation)
        
    #     self.E = E_next 
    #     return self.Y.copy()

    def step(self, u_bias):
        p = self.params
        
        # Eq 1
        S = self.Win @ u_bias + self.W @ self.Y
        
        # Eq 12: Feeding Input F
        self.F = np.exp(-p['alpha_f']) * self.F + p['V_F'] * np.tanh(self.Mc) + S
        
        # Eq 13: Couple Linking L
        self.L = np.exp(-p['alpha_l']) * self.L + p['V_L'] * np.tanh(self.Wc)
        
        # Eq 14: Modulation Product U
        U = self.F * (1 + p['beta'] * self.L)
        
        # Eq 15: Dynamic Activity E
        E_next = np.exp(-p['alpha_e']) * self.E + p['V_E'] * self.Y
        
        # Eq 16: Output Y (Leaky Integrator + Sigmoid)
        # =========================================================================
        # Bound unstable activations during free-running prediction.
        # =========================================================================
        activation = np.clip(U - E_next, -50, 50) 
        
        self.Y = (1 - p['a']) * self.Y + p['a'] * expit(activation)
        
        self.E = E_next 
        return self.Y.copy()

    def train(self, X, Y_target, init_len, reg):
        self.reset()
        states = []
        for t in range(len(X)):
            u = np.hstack([1, X[t]]).reshape(-1, 1)
            s = self.step(u)
            # "washout period consisting of the first 1,000 steps"
            if t >= init_len:
                states.append(np.vstack([u, s]).flatten())
        
        S_mat = np.array(states).T 
        Y_mat = Y_target[init_len:].T 
        I = np.eye(S_mat.shape[0])
        
        try:
            A = S_mat @ S_mat.T + reg * I
            B = S_mat @ Y_mat.T
            self.Wout = np.linalg.solve(A, B).T
        except np.linalg.LinAlgError:
            self.Wout = Y_mat @ S_mat.T @ np.linalg.pinv(S_mat @ S_mat.T + reg * np.eye(S_mat.shape[0]))

    def predict(self, X, continuation=False):
            if not continuation:
                self.reset()
            
            preds = []
            for t in range(len(X)):
                u = np.hstack([1, X[t]]).reshape(-1, 1)
                s = self.step(u)
                p = self.Wout @ np.vstack([u, s]).flatten()
                preds.append(p)
            return np.array(preds)

    def predict_freerun(self, start_input, steps, warmup_data=None):
        self.reset()
        if warmup_data is not None:
            for x in warmup_data:
                u = np.hstack([1, x]).reshape(-1, 1)
                self.step(u)
        else:
            u = np.hstack([1, start_input]).reshape(-1, 1)
            self.step(u)
            
        curr = start_input
        preds = []
        for _ in range(steps):
            u = np.hstack([1, curr]).reshape(-1, 1)
            s = self.step(u)
            p = self.Wout @ np.vstack([u, s]).flatten()
            if np.max(np.abs(p)) > 1e3: p = np.sign(p) * 1e3
            preds.append(p)
            curr = p
        return np.array(preds)

    def save_model(self, filepath):
        np.savez(filepath, Wout=self.Wout)
    def load_model(self, filepath):
        data = np.load(filepath)
        self.Wout = data['Wout']

# =============================================================================
# 3. Standard_ESN (Baseline)
# =============================================================================
class Standard_ESN:
    def __init__(self, in_size, out_size, params):
        self.in_size = in_size
        self.res_size = int(params['res_size'])
        self.params = params
        
        rng = np.random.RandomState(params['seed'])
        
        self.Win = (rng.rand(self.res_size, 1 + in_size) - 0.5) * params['input_scale']
        W_raw = rng.rand(self.res_size, self.res_size) - 0.5
        W_raw[rng.rand(*W_raw.shape) > params['sparsity']] = 0
        rho = np.max(np.abs(np.linalg.eigvals(W_raw)))
        self.W = params['spectral_radius'] * (W_raw / (rho + 1e-9))
        self.Wout = None
        self.reset()

    def reset(self):
        self.Y = np.zeros((self.res_size, 1))

    def step(self, u_bias):
        pre_activation = self.Win @ u_bias + self.W @ self.Y
        a = self.params.get('a', 1.0)
        # Standard ESN uses tanh activation
        self.Y = (1 - a) * self.Y + a * np.tanh(pre_activation)
        return self.Y.copy()

    def train(self, X, Y_target, init_len, reg):
        self.reset()
        states = []
        for t in range(len(X)):
            u = np.hstack([1, X[t]]).reshape(-1, 1)
            s = self.step(u)
            if t >= init_len:
                states.append(np.vstack([u, s]).flatten())
        S_mat = np.array(states).T
        Y_mat = Y_target[init_len:].T
        I = np.eye(S_mat.shape[0])
        try:
            A = S_mat @ S_mat.T + reg * I
            B = S_mat @ Y_mat.T
            self.Wout = np.linalg.solve(A, B).T
        except np.linalg.LinAlgError:
            self.Wout = Y_mat @ S_mat.T @ np.linalg.pinv(S_mat @ S_mat.T + reg * np.eye(S_mat.shape[0]))

    def predict(self, X, continuation=False):
        if not continuation:
            self.reset()
        preds = []
        for t in range(len(X)):
            u = np.hstack([1, X[t]]).reshape(-1, 1)
            s = self.step(u)
            p = self.Wout @ np.vstack([u, s]).flatten()
            preds.append(p)
        return np.array(preds)
    
    def predict_freerun(self, start_input, steps, warmup_data=None):
        if warmup_data is not None:
            self.reset()
            for x in warmup_data:
                u = np.hstack([1, x]).reshape(-1, 1)
                self.step(u)
        
        curr = start_input
        preds = []
        for _ in range(steps):
            u = np.hstack([1, curr]).reshape(-1, 1)
            s = self.step(u)
            p = self.Wout @ np.vstack([u, s]).flatten()
            if np.max(np.abs(p)) > 1e3: p = np.sign(p) * 1e3
            preds.append(p)
            curr = p
        return np.array(preds)

    def save_model(self, filepath):
        np.savez(filepath, Wout=self.Wout)
    def load_model(self, filepath):
        data = np.load(filepath)
        self.Wout = data['Wout']



# =============================================================================
# 4. LSTM Model (Baseline)
# =============================================================================
class LSTM_Model(nn.Module):
    def __init__(self, in_size, out_size, params):
        super(LSTM_Model, self).__init__()
        
        if 'seed' in params:
            set_seed(params['seed'])
            
        self.hidden_size = int(params['hidden_size'])
        self.num_layers = int(params['num_layers'])
        self.seq_len = int(params['seq_len'])
        
        dropout_val = params['dropout'] if self.num_layers > 1 else 0.0
        self.lstm = nn.LSTM(in_size, self.hidden_size, self.num_layers, 
                            batch_first=True, dropout=dropout_val)
        self.fc = nn.Linear(self.hidden_size, out_size)
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.to(self.device)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])

    def create_sequences(self, data, seq_len):
        xs, ys = [], []
        limit = len(data) - seq_len
        for i in range(limit):
            xs.append(data[i : i + seq_len])
            ys.append(data[i + seq_len])
        return np.array(xs), np.array(ys)

    def fit_predict(self, X_train_raw, Y_train_raw, X_val_raw, epochs, lr, batch_size):
            X_seq, Y_seq = [], []
            limit = len(X_train_raw) - self.seq_len
            if limit <= 0: return None 
            
            for i in range(limit):
                X_seq.append(X_train_raw[i : i + self.seq_len])
                Y_seq.append(Y_train_raw[i + self.seq_len - 1])
                
            X_seq = np.array(X_seq)
            Y_seq = np.array(Y_seq)
            
            train_tensor_x = torch.FloatTensor(X_seq).to(self.device)
            train_tensor_y = torch.FloatTensor(Y_seq).to(self.device)
            dataset = TensorDataset(train_tensor_x, train_tensor_y)
            
            loader = DataLoader(dataset, batch_size=int(batch_size), shuffle=True, num_workers=0)
            
            optimizer = torch.optim.Adam(self.parameters(), lr=lr, weight_decay=1e-5)
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode='min', factor=0.5, patience=5
            )
            criterion = nn.MSELoss()
            
            # Initialize AMP for mixed-precision training.
            scaler = torch.amp.GradScaler('cuda')
            
            self.train()
            for epoch in range(epochs):
                total_loss = 0
                for xb, yb in loader:
                    optimizer.zero_grad()
                    
                    # Run the forward pass in mixed precision.
                    with torch.amp.autocast('cuda'):
                        out = self(xb)
                        loss = criterion(out, yb)
                    
                    # Scale gradients before backpropagation when AMP is enabled.
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(self.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                    
                    total_loss += loss.item()
                
                avg_loss = total_loss / len(loader)
                scheduler.step(avg_loss)
                
            self.eval()
            
            if len(X_val_raw) > 0:
                if self.seq_len > 1:
                    prefix = X_train_raw[-(self.seq_len - 1):]
                    full_data_X = np.vstack([prefix, X_val_raw])
                else:
                    full_data_X = X_val_raw
                    
                val_xs = []
                for i in range(len(X_val_raw)):
                    val_xs.append(full_data_X[i : i + self.seq_len])
                X_val_seq = np.array(val_xs)
                
                with torch.no_grad():
                    val_tensor = torch.FloatTensor(X_val_seq).to(self.device)
                    with torch.amp.autocast('cuda'):
                        preds = self(val_tensor).cpu().numpy()
                return preds
            return None

    def predict_freerun(self, start_seq, steps):
        self.eval()
        curr_seq = torch.FloatTensor(start_seq).unsqueeze(0).to(self.device)
        preds = []
        with torch.no_grad():
            for _ in range(steps):
                out = self(curr_seq)
                pred_np = out.cpu().numpy().flatten()
                if np.max(np.abs(pred_np)) > 1e3: pred_np = np.sign(pred_np)*1e3
                preds.append(pred_np)
                
                next_in = torch.FloatTensor(pred_np).unsqueeze(0).unsqueeze(0).to(self.device)
                curr_seq = torch.cat((curr_seq[:, 1:, :], next_in), dim=1)
        return np.array(preds)

    def save_model(self, filepath):
        torch.save(self.state_dict(), filepath)
        
    def load_model(self, filepath):
        self.load_state_dict(torch.load(filepath, map_location=self.device))
        self.to(self.device)
        self.eval()

# ==========================================
# 1. Temporal Convolutional Network (TCN)
# ==========================================
class Chomp1d(nn.Module):
    def __init__(self, chomp_size):
        super(Chomp1d, self).__init__()
        self.chomp_size = chomp_size

    def forward(self, x):
        return x[:, :, :-self.chomp_size].contiguous()

class TemporalBlock(nn.Module):
    def __init__(self, n_inputs, n_outputs, kernel_size, stride, dilation, padding, dropout=0.2):
        super(TemporalBlock, self).__init__()
        self.conv1 = nn.Conv1d(n_inputs, n_outputs, kernel_size,
                               stride=stride, padding=padding, dilation=dilation)
        self.chomp1 = Chomp1d(padding)
        self.relu1 = nn.ReLU()
        self.dropout1 = nn.Dropout(dropout)

        self.conv2 = nn.Conv1d(n_outputs, n_outputs, kernel_size,
                               stride=stride, padding=padding, dilation=dilation)
        self.chomp2 = Chomp1d(padding)
        self.relu2 = nn.ReLU()
        self.dropout2 = nn.Dropout(dropout)

        self.net = nn.Sequential(self.conv1, self.chomp1, self.relu1, self.dropout1,
                                 self.conv2, self.chomp2, self.relu2, self.dropout2)
        self.downsample = nn.Conv1d(n_inputs, n_outputs, 1) if n_inputs != n_outputs else None
        self.relu = nn.ReLU()
        self.init_weights()

    def init_weights(self):
        self.conv1.weight.data.normal_(0, 0.01)
        self.conv2.weight.data.normal_(0, 0.01)
        if self.downsample is not None:
            self.downsample.weight.data.normal_(0, 0.01)

    def forward(self, x):
        out = self.net(x)
        res = x if self.downsample is None else self.downsample(x)
        return self.relu(out + res)

class TCNModel(nn.Module):
    def __init__(self, input_size, output_size, num_channels, kernel_size=2, dropout=0.2):
        super(TCNModel, self).__init__()
        layers = []
        num_levels = len(num_channels)
        for i in range(num_levels):
            dilation_size = 2 ** i
            in_channels = input_size if i == 0 else num_channels[i-1]
            out_channels = num_channels[i]
            layers += [TemporalBlock(in_channels, out_channels, kernel_size, stride=1, dilation=dilation_size,
                                     padding=(kernel_size-1) * dilation_size, dropout=dropout)]
        self.network = nn.Sequential(*layers)
        self.linear = nn.Linear(num_channels[-1], output_size)

    def forward(self, x):
        # x shape: (batch_size, seq_len, input_size) -> need (batch_size, input_size, seq_len) for Conv1d
        x = x.transpose(1, 2)
        y1 = self.network(x)
        return self.linear(y1[:, :, -1])

# ==========================================
# 2. Time-Series Transformer
# ==========================================
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super(PositionalEncoding, self).__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        # Support both odd and even feature dimensions.
        pe[:, 0::2] = torch.sin(position * div_term)
        if d_model % 2 != 0:
            pe[:, 1::2] = torch.cos(position * div_term)[:, :-1]
        else:
            pe[:, 1::2] = torch.cos(position * div_term)
            
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return x + self.pe[:, :x.size(1), :]

class TransformerTimeSeries(nn.Module):
    def __init__(self, input_dim=1, output_dim=1, feature_size=16, num_layers=3, dropout=0.1):
        super(TransformerTimeSeries, self).__init__()
        self.model_type = 'Transformer'
        self.src_mask = None
        
        # Use an even feature dimension for multi-head attention.
        if feature_size % 2 != 0:
            feature_size += 1
            
        self.input_proj = nn.Linear(input_dim, feature_size)
        self.pos_encoder = PositionalEncoding(feature_size)
        
        # The adjusted feature size is divisible by nhead=2.
        self.encoder_layer = nn.TransformerEncoderLayer(
            d_model=feature_size, nhead=2, dropout=dropout, batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(self.encoder_layer, num_layers=num_layers)
        
        self.decoder = nn.Linear(feature_size, output_dim)
        self.init_weights()

    def init_weights(self):
        initrange = 0.1
        self.decoder.bias.data.zero_()
        self.decoder.weight.data.uniform_(-initrange, initrange)

    def forward(self, src):
        src = self.input_proj(src) 
        src = self.pos_encoder(src)
        output = self.transformer_encoder(src)
        output = self.decoder(output[:, -1, :]) 
        return output

    def _generate_square_subsequent_mask(self, sz):
        mask = (torch.triu(torch.ones(sz, sz)) == 1).transpose(0, 1)
        mask = mask.float().masked_fill(mask == 0, float('-inf')).masked_fill(mask == 1, float(0.0))
        return mask
