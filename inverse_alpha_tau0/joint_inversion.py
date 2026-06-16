# -*- coding: utf-8 -*-
"""
Two-parameter inversion of the altermagnetic coupling alpha and relaxation time tau0.

This script implements the two-parameter inverse calculation described in the
manuscript "Boltzmann-constrained extraction of spin splitting and momentum
relaxation in d-wave altermagnets". Using sparse Fermi-level-dependent
conductance data, the altermagnetic coupling alpha and the momentum relaxation
time tau0 are treated as learnable physical parameters and optimized jointly
with a differentiable representation of the steady-state distribution function.

This script implements the baseline two-parameter joint inversion reported in
the manuscript, demonstrating the simultaneous extraction of alpha and tau0
under Boltzmann-equation, directional contact-boundary, conductance-data, and
current-continuity constraints.

"""
import os
import time
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from scipy.linalg import solve
from matplotlib import rcParams
import pandas as pd

# ==========================================
# 0. Global Configuration
# ==========================================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "saved_models")
DATA_DIR = os.path.join(BASE_DIR, "results_data")
FIG_DIR = os.path.join(BASE_DIR, "figures")

for folder in [MODEL_DIR, DATA_DIR, FIG_DIR]:
    os.makedirs(folder, exist_ok=True)

rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans', 'sans-serif'],
    'font.size': 6,
    'axes.labelsize': 6,
    'xtick.labelsize': 6,
    'ytick.labelsize': 6,
    'legend.fontsize': 6,
    'lines.linewidth': 1.2,
    'axes.linewidth': 0.5,
    'xtick.major.width': 0.5,
    'ytick.major.width': 0.5,
    'xtick.major.size': 2,
    'ytick.major.size': 2,
    'xtick.direction': 'in',
    'ytick.direction': 'in',
    'figure.dpi': 600,
    'mathtext.fontset': 'cm',
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.05
})

PARAMS = {
    'L_x': 1.0,
    'g_L': 1.0,
    'g_R': 0.0,

    # --- Ground Truth (for synthetic data generation) ---
    'True_Alpha': 0.4,
    'True_tau0': 1.0,

    # --- Initial guesses for the learnable parameters ---
    'Init_Alpha': 0.1,
    'Init_tau0': 0.5,

    'Ef_min': 0.5,
    'Ef_max': 1.5,
    'N_data': 12,

    'n_epochs': 100000,

    'lr_net': 1e-3,
    'lr_params': 5e-3,
    'layers': 5,
    'hidden': 128,
    'N_theta': 288,

    # --- Loss weights ---
    'w_bc': 10.0,
    'w_data_max': 10.0,
    'w_cont': 0.5,
    'warmup_data': 5000,
    'delay_cont': 10000,
    'warmup_cont': 5000
}


def setup_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True


# ==========================================
# 1. Numerical Solver 
# ==========================================
class NumericalSolver:
    """Generates dense-discretization Boltzmann reference solutions."""

    def __init__(self):
        self.Nx = 5000
        self.Nt = 5000
        self.x_grid = np.linspace(0, PARAMS['L_x'], self.Nx)
        self.dx = PARAMS['L_x'] / (self.Nx - 1)
        self.d_theta = 2 * np.pi / self.Nt
        self.thetas = np.linspace(0, 2 * np.pi, self.Nt, endpoint=False)
        self.v_cutoff = 0.02
        self.cache = {}

    def run(self, alpha, tau0, E_F):
        key = (alpha, tau0, E_F)
        if key in self.cache:
            return self.cache[key]
        tau = tau0

        pos_v, pos_W, neg_v, neg_W = [], [], [], []
        for sigma in [1, -1]:
            A = np.maximum(0.5 + alpha * sigma * np.cos(2 * self.thetas), 1e-5)
            kF = np.sqrt(E_F / A)
            W = 1.0 / (2.0 * A)
            v = kF * np.cos(self.thetas) * (1.0 + 2.0 * alpha * sigma)
            mask_p = v > self.v_cutoff
            pos_v.append(v[mask_p])
            pos_W.append(W[mask_p])
            mask_n = v < -self.v_cutoff
            neg_v.append(v[mask_n])
            neg_W.append(W[mask_n])
        v_pos, W_pos = np.concatenate(pos_v), np.concatenate(pos_W)
        v_neg, W_neg = np.concatenate(neg_v), np.concatenate(neg_W)
        D_total = (np.sum(W_pos) + np.sum(W_neg)) * self.d_theta
        lam_pos, lam_neg = v_pos * tau, np.abs(v_neg) * tau
        N = self.Nx
        M = np.zeros((N, N))
        b = np.zeros(N)
        for i in range(N):
            xi = self.x_grid[i]
            tL = PARAMS['g_L'] * np.exp(-xi / lam_pos) * W_pos
            tR = PARAMS['g_R'] * np.exp(-(PARAMS['L_x'] - xi) / lam_neg) * W_neg
            b[i] = (np.sum(tL) + np.sum(tR)) * self.d_theta / D_total
        for i in range(N):
            for j in range(i):
                d = self.x_grid[i] - self.x_grid[j]
                k = (1. / lam_pos) * np.exp(-d / lam_pos) * W_pos
                M[i, j] = np.sum(k) * self.d_theta * self.dx / D_total
            for j in range(i + 1, N):
                d = self.x_grid[j] - self.x_grid[i]
                k = (1. / lam_neg) * np.exp(-d / lam_neg) * W_neg
                M[i, j] = np.sum(k) * self.d_theta * self.dx / D_total
            tp = (1. - np.exp(-self.dx / lam_pos)) * W_pos
            tn = (1. - np.exp(-self.dx / lam_neg)) * W_neg
            M[i, i] = (np.sum(tp) + np.sum(tn)) * self.d_theta / D_total
        g_bar = solve(np.eye(N) - M, b)

        sample_step = 20
        idx_list = np.arange(0, N, sample_step)
        J_list = []
        for idx in idx_list:
            x = self.x_grid[idx]
            J_b = np.sum(v_pos * PARAMS['g_L'] * np.exp(-x / lam_pos) * W_pos) + \
                  np.sum(v_neg * PARAMS['g_R'] * np.exp(-(1 - x) / lam_neg) * W_neg)
            J_s = 0.0
            if idx > 0:
                xp = self.x_grid[:idx]
                gp = g_bar[:idx]
                k = (1. / tau) * np.exp(-(x - xp[:, None]) / lam_pos)
                integ = np.trapz(k * gp[:, None], xp, axis=0)
                J_s += np.sum(integ * W_pos)
            if idx < N - 1:
                xp = self.x_grid[idx:]
                gp = g_bar[idx:]
                k = (1. / tau) * np.exp(-(xp[:, None] - x) / lam_neg)
                integ = np.trapz(k * gp[:, None], xp, axis=0)
                J_s -= np.sum(integ * W_neg)
            J_list.append((J_b + J_s) * self.d_theta)
        G = np.mean(J_list)

        self.cache[key] = (g_bar, G, J_list)
        return g_bar, G, J_list


# ==========================================
# 2.  Physics Engine
# ==========================================
class DynamicPhysicsEngine:
    """Computes angular Fermi-surface quantities for the inverse differentiable Boltzmann solver."""
    def __init__(self, device=DEVICE):
        self.device = device
        self.v_cutoff = 0.02
        self.N_t = PARAMS['N_theta']
        self.theta_grid = torch.linspace(0, 2 * np.pi, self.N_t + 1, device=device)[:-1].reshape(1, -1)
        self.d_theta = 2 * np.pi / self.N_t

    def compute_props(self, E_F_tensor, alpha_scalar, tau0_scalar):
        tau = tau0_scalar

        props = {}
        cos_2t = torch.cos(2 * self.theta_grid)
        cos_t = torch.cos(self.theta_grid)
        W_sum = 0
        for sigma in [1, -1]:
            key = 'up' if sigma == 1 else 'down'
            A = 0.5 + alpha_scalar * sigma * cos_2t
            A = torch.clamp(A, min=1e-5)
            kF = torch.sqrt(E_F_tensor / A)
            W = 1.0 / (2.0 * A)
            v = kF * cos_t * (1.0 + 2.0 * alpha_scalar * sigma)
            mask = (torch.abs(v) > self.v_cutoff).float()
            props[key] = {'v': v, 'W': W, 'mask': mask}
            W_sum = W_sum + torch.sum(W * mask, dim=1, keepdim=True)
        D_total = W_sum * self.d_theta
        return props, tau, D_total


# ==========================================
# 3. Neural representation of g_sigma(x, theta; E_F)
# ==========================================
class InverseDistributionNet(nn.Module):

    def __init__(self):
        super().__init__()
        num_layers = PARAMS['layers']
        hidden_size = PARAMS['hidden']

        layers = []
        layers.append(nn.Linear(3, hidden_size))
        layers.append(nn.Tanh())
        for _ in range(num_layers - 2):
            layers.append(nn.Linear(hidden_size, hidden_size))
            layers.append(nn.Tanh())
        layers.append(nn.Linear(hidden_size, 2))
        layers.append(nn.Sigmoid())
        self.net = nn.Sequential(*layers)

    def forward(self, x, theta, E_F):
        inp = torch.cat([x, theta, E_F], dim=1)
        out = self.net(inp)
        return out[:, 0:1], out[:, 1:2]


# ==========================================
# 4. Inverse Optimization Framework
# ==========================================
class JointInversionRunner:
    """Orchestrates ground-truth generation, training, and visualisation."""

    def __init__(self):
        self.phys = DynamicPhysicsEngine(DEVICE)
        self.x_data_fixed = torch.linspace(
            0.4 * PARAMS['L_x'], 0.6 * PARAMS['L_x'], 20, device=DEVICE
        ).reshape(-1, 1)

        self.solver = None
        self.ef_points = np.linspace(PARAMS['Ef_min'], PARAMS['Ef_max'], PARAMS['N_data'])
        self.obs_data = None
        self.obs_g_values = None
        self.numerical_time = 0.0

    def prepare_observations(self):
        """Load or generate dense-discretization conductance observations."""
        if self.obs_data is not None:
            return

        obs_csv = os.path.join(DATA_DIR, "joint_conductance_observations.csv")

        if os.path.exists(obs_csv):
            print(f">>> Step 1: Loading cached conductance observations: {obs_csv}")
            df = pd.read_csv(obs_csv)

            self.ef_points = df["E_F"].to_numpy()
            self.obs_g_values = df["G"].to_numpy().tolist()
            self.obs_data = []

            for val_ef, val_G in zip(self.ef_points, self.obs_g_values):
                t_ef = torch.tensor([[val_ef]], dtype=torch.float32, device=DEVICE)
                t_G = torch.tensor([[val_G]], dtype=torch.float32, device=DEVICE)
                self.obs_data.append((t_ef, t_G))

            self.numerical_time = 0.0
            print(f"    Loaded {len(self.obs_data)} conductance observations.")
            return

        print(">>> Step 1: Generating dense-discretization conductance observations ...")
        start_time = time.time()
        self.solver = NumericalSolver()
        self.obs_data = []
        self.obs_g_values = []

        np.random.seed(42)
        for val_ef in self.ef_points:
            _, G_true, _ = self.solver.run(PARAMS['True_Alpha'], PARAMS['True_tau0'], val_ef)
            G_obs = G_true

            self.obs_g_values.append(G_obs)

            t_ef = torch.tensor([[val_ef]], dtype=torch.float32, device=DEVICE)
            t_G = torch.tensor([[G_obs]], dtype=torch.float32, device=DEVICE)
            self.obs_data.append((t_ef, t_G))

        self.numerical_time = time.time() - start_time

        pd.DataFrame({
            "E_F": self.ef_points,
            "G": self.obs_g_values
        }).to_csv(obs_csv, index=False)

        print(f"    Target parameters: alpha={PARAMS['True_Alpha']}, tau0={PARAMS['True_tau0']}")
        print(f"    Generated {len(self.obs_data)} conductance observations.")
        print(f"    Numerical time: {self.numerical_time:.2f} s")
        print(f"    Cached observations saved to: {obs_csv}")

    def train(self):
        print("\n>>> Step 2: Joint inversion of alpha and tau0 ...")

        model = InverseDistributionNet().to(DEVICE)
        alpha_param = nn.Parameter(torch.tensor(PARAMS['Init_Alpha'], device=DEVICE))
        tau0_param = nn.Parameter(torch.tensor(PARAMS['Init_tau0'], device=DEVICE))

        optimizer = optim.Adam([
            {'params': model.parameters(), 'lr': PARAMS['lr_net']},
            {'params': alpha_param, 'lr': PARAMS['lr_params']},
            {'params': tau0_param, 'lr': PARAMS['lr_params']}
        ])
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=90000, eta_min=1e-6)

        model_path = os.path.join(MODEL_DIR, "joint_inversion_model.pth")
        if os.path.exists(model_path):
            print(f"  [Inverse solver] Loading existing model: {model_path}")
            checkpoint = torch.load(model_path, map_location=DEVICE)
            model.load_state_dict(checkpoint['model_state_dict'])
            with torch.no_grad():
                alpha_param.copy_(checkpoint['alpha_param'].to(DEVICE))
                tau0_param.copy_(checkpoint['tau0_param'].to(DEVICE))
            try:
                optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            except Exception:
                print("  [Warn] Could not load optimizer state, using fresh optimizer.")

            param_hist = checkpoint.get('param_hist', None)
            loss_hist = checkpoint.get('loss_hist', None)
            if param_hist is None or loss_hist is None:
                raise RuntimeError(
                    "Checkpoint found but missing param_hist/loss_hist. "
                    "Please regenerate the checkpoint with the current version of "
                    "joint_inversion.py, or keep joint_params_evolution.csv and "
                    "joint_loss_history.csv as external records."
                )
            if len(param_hist.get('alpha', [])) == 0 or len(loss_hist) == 0:
                raise RuntimeError(
                    "Checkpoint contains empty parameter/loss histories. "
                    "Please delete the incomplete checkpoint and rerun the script."
                )
            print(f"  Restored param history ({len(param_hist['alpha'])} epochs)")
            print(f"  Restored loss history ({len(loss_hist)} epochs)")

            self.results = {
                'hist': {'loss': loss_hist, 'params': param_hist},
                'final': {'alpha': alpha_param.item(), 'tau0': tau0_param.item()}
            }
            # Recompute viz data from loaded model
            with torch.no_grad():
                x_eval = torch.linspace(0, 1, 100, device=DEVICE).reshape(-1, 1)
                t_eval = self.phys.theta_grid.repeat(100, 1).reshape(-1, 1)
                ef_eval = torch.ones(100 * self.phys.N_t, 1, device=DEVICE)
                gu, gd = model(x_eval.repeat(1, self.phys.N_t).reshape(-1, 1), t_eval, ef_eval)
                props_e, _, D_tot_e = self.phys.compute_props(
                    torch.tensor([[1.0]], device=DEVICE), alpha_param, tau0_param)
                gu = gu.reshape(100, self.phys.N_t)
                gd = gd.reshape(100, self.phys.N_t)
                J_final = torch.sum(gu * props_e['up']['v'].repeat(100,1) * props_e['up']['W'].repeat(100,1) * props_e['up']['mask'].repeat(100,1) +
                                    gd * props_e['down']['v'].repeat(100,1) * props_e['down']['W'].repeat(100,1) * props_e['down']['mask'].repeat(100,1), dim=1) * self.phys.d_theta
                iu = torch.sum(gu * props_e['up']['W'].repeat(100,1) * props_e['up']['mask'].repeat(100,1), 1)
                id = torch.sum(gd * props_e['down']['W'].repeat(100,1) * props_e['down']['mask'].repeat(100,1), 1)
                gbar_final = (iu + id) * self.phys.d_theta / D_tot_e.item()
                self.results['viz'] = {'J': J_final.cpu().numpy(), 'gbar': gbar_final.cpu().numpy()}
            self.plot_all()
            return

        start_time = time.time()
        loss_hist = []
        param_hist = {'alpha': [], 'tau0': []}
        
        self.prepare_observations()

        for epoch in range(1, PARAMS['n_epochs'] + 1):
            optimizer.zero_grad()

            w_data_curr = PARAMS['w_data_max'] * min(1.0, epoch / PARAMS['warmup_data'])
            if epoch < PARAMS['delay_cont']:
                w_cont_curr = 0.0
            else:
                w_cont_curr = PARAMS['w_cont'] * min(1.0, (epoch - PARAMS['delay_cont']) / PARAMS['warmup_cont'])

            # Boltzmann residual loss (L_BTE)
            x_col = torch.rand(1000, 1, device=DEVICE) * PARAMS['L_x']
            x_col.requires_grad = True
            ef_col = torch.rand(1000, 1, device=DEVICE) * (PARAMS['Ef_max'] - PARAMS['Ef_min']) + PARAMS['Ef_min']
            x_flat = x_col.repeat(1, self.phys.N_t).reshape(-1, 1)
            ef_flat = ef_col.repeat(1, self.phys.N_t).reshape(-1, 1)
            t_flat = self.phys.theta_grid.repeat(1000, 1).reshape(-1, 1)

            g_u, g_d = model(x_flat, t_flat, ef_flat)
            dg_u_dx = torch.autograd.grad(g_u, x_flat, torch.ones_like(g_u), create_graph=True)[0]
            dg_d_dx = torch.autograd.grad(g_d, x_flat, torch.ones_like(g_d), create_graph=True)[0]

            props, tau, D_total = self.phys.compute_props(ef_col, alpha_param, tau0_param)

            g_u = g_u.reshape(1000, self.phys.N_t)
            g_d = g_d.reshape(1000, self.phys.N_t)
            dg_u_dx = dg_u_dx.reshape(1000, self.phys.N_t)
            dg_d_dx = dg_d_dx.reshape(1000, self.phys.N_t)

            i_u = torch.sum(g_u * props['up']['W'] * props['up']['mask'], 1, keepdim=True)
            i_d = torch.sum(g_d * props['down']['W'] * props['down']['mask'], 1, keepdim=True)
            g_bar = (i_u + i_d) * self.phys.d_theta / D_total

            res_u = props['up']['v'] * dg_u_dx + (g_u - g_bar) / tau
            res_d = props['down']['v'] * dg_d_dx + (g_d - g_bar) / tau
            loss_bte = torch.mean((res_u * props['up']['mask']) ** 2 + (res_d * props['down']['mask']) ** 2)

            # Current-continuity loss (L_cont)
            dJ_u = torch.sum(dg_u_dx * props['up']['v'] * props['up']['W'] * props['up']['mask'], 1, keepdim=True)
            dJ_d = torch.sum(dg_d_dx * props['down']['v'] * props['down']['W'] * props['down']['mask'], 1, keepdim=True)
            loss_cont = torch.mean(((dJ_u + dJ_d) * self.phys.d_theta) ** 2)

            # Directional contact-boundary loss (L_bc)
            x0 = torch.zeros(50, 1, device=DEVICE)
            xL = torch.ones(50, 1, device=DEVICE) * PARAMS['L_x']
            ef_bc = torch.rand(50, 1, device=DEVICE) * (PARAMS['Ef_max'] - PARAMS['Ef_min']) + PARAMS['Ef_min']
            x0_rep = x0.repeat(1, self.phys.N_t).reshape(-1, 1)
            xL_rep = xL.repeat(1, self.phys.N_t).reshape(-1, 1)
            ef_bc_rep = ef_bc.repeat(1, self.phys.N_t).reshape(-1, 1)
            t_rep = self.phys.theta_grid.repeat(50, 1).reshape(-1, 1)
            gu0, gd0 = model(x0_rep, t_rep, ef_bc_rep)
            guL, gdL = model(xL_rep, t_rep, ef_bc_rep)
            props_bc, _, _ = self.phys.compute_props(ef_bc, alpha_param, tau0_param)
            m_Lu = (props_bc['up']['v'] > 0).float().reshape(-1, 1)
            m_Ld = (props_bc['down']['v'] > 0).float().reshape(-1, 1)
            m_Ru = (props_bc['up']['v'] < 0).float().reshape(-1, 1)
            m_Rd = (props_bc['down']['v'] < 0).float().reshape(-1, 1)
            loss_bc = torch.mean(((gu0 - PARAMS['g_L']) * m_Lu) ** 2 + ((gd0 - PARAMS['g_L']) * m_Ld) ** 2 +
                                 ((guL - PARAMS['g_R']) * m_Ru) ** 2 + ((gdL - PARAMS['g_R']) * m_Rd) ** 2)

            # Conductance-data loss (L_data)
            G_preds = []
            G_trues = []

            n_d = self.x_data_fixed.shape[0]
            x_rep = self.x_data_fixed.repeat(1, self.phys.N_t).reshape(-1, 1)
            t_rep_d = self.phys.theta_grid.repeat(n_d, 1).reshape(-1, 1)

            for (t_ef, t_G) in self.obs_data:
                ef_rep = t_ef.repeat(n_d * self.phys.N_t, 1)
                gu, gd = model(x_rep, t_rep_d, ef_rep)
                props_d, _, _ = self.phys.compute_props(t_ef, alpha_param, tau0_param)

                gu = gu.reshape(n_d, self.phys.N_t)
                gd = gd.reshape(n_d, self.phys.N_t)
                vu = props_d['up']['v'].repeat(n_d, 1)
                vd = props_d['down']['v'].repeat(n_d, 1)
                wu = props_d['up']['W'].repeat(n_d, 1)
                wd = props_d['down']['W'].repeat(n_d, 1)
                mu = props_d['up']['mask'].repeat(n_d, 1)
                md = props_d['down']['mask'].repeat(n_d, 1)

                J = torch.sum(gu * vu * wu * mu + gd * vd * wd * md, dim=1) * self.phys.d_theta
                G_preds.append(torch.mean(J))
                G_trues.append(t_G.squeeze())

            G_preds_tensor = torch.stack(G_preds)
            G_trues_tensor = torch.stack(G_trues)
            loss_data = torch.mean((G_preds_tensor - G_trues_tensor) ** 2)

            # Inverse objective
            loss = loss_bte + PARAMS['w_bc'] * loss_bc + \
                   w_data_curr * loss_data + w_cont_curr * loss_cont

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            alpha_param.data.clamp_(min=1e-4, max=0.45)
            tau0_param.data.clamp_(min=0.1)

            if epoch < 90000:
                scheduler.step()

            curr_alpha = alpha_param.item()
            curr_tau0 = tau0_param.item()
            loss_hist.append([loss.item(), loss_data.item(), loss_bte.item(), loss_bc.item(), loss_cont.item()])
            param_hist['alpha'].append(curr_alpha)
            param_hist['tau0'].append(curr_tau0)

            if epoch % 2000 == 0:
                err_alpha = abs(curr_alpha - PARAMS['True_Alpha']) / PARAMS['True_Alpha'] * 100
                err_tau0 = abs(curr_tau0 - PARAMS['True_tau0']) / PARAMS['True_tau0'] * 100
                current_lr = optimizer.param_groups[1]['lr']
                print(f"Epoch {epoch:06d} | L_inv: {loss.item():.2e} | L_data: {loss_data.item():.2e} | "
                      f"L_BTE: {loss_bte.item():.2e} | L_cont: {loss_cont.item():.2e}")
                print(f"            | alpha: {curr_alpha:.4f} (error: {err_alpha:.1f}%) | "
                      f"tau0: {curr_tau0:.4f} (error: {err_tau0:.1f}%)")

        train_time = time.time() - start_time
        final_alpha = alpha_param.item()
        final_tau0 = tau0_param.item()

        print("\n" + "=" * 50)
        print("        [Final Result Summary]        ")
        print("=" * 50)
        print(f"Training time   : {train_time:.2f} s")
        print(f"Inverted alpha  : {final_alpha:.4f}  "
              f"(error: {abs(final_alpha - PARAMS['True_Alpha']) / PARAMS['True_Alpha'] * 100:.2f}%)")
        print(f"Inverted tau0   : {final_tau0:.4f}  "
              f"(error: {abs(final_tau0 - PARAMS['True_tau0']) / PARAMS['True_tau0'] * 100:.2f}%)")
        print("=" * 50 + "\n")

        # Save model
        torch.save({
            'model_state_dict': model.state_dict(),
            'alpha_param': alpha_param.detach(),
            'tau0_param': tau0_param.detach(),
            'optimizer_state_dict': optimizer.state_dict(),
            'param_hist': param_hist,
            'loss_hist': loss_hist,
        }, model_path)
        print(f"Model saved to {model_path}")

        # --- Post-training evaluation at Ef = 1.0 ---
        with torch.no_grad():
            x_eval = torch.linspace(0, 1, 100, device=DEVICE).reshape(-1, 1)
            t_eval = self.phys.theta_grid.repeat(100, 1).reshape(-1, 1)
            ef_eval = torch.ones(100 * self.phys.N_t, 1, device=DEVICE)
            gu, gd = model(x_eval.repeat(1, self.phys.N_t).reshape(-1, 1), t_eval, ef_eval)
            props_e, _, D_tot_e = self.phys.compute_props(
                torch.tensor([[1.0]], device=DEVICE), alpha_param, tau0_param)

            gu = gu.reshape(100, self.phys.N_t)
            gd = gd.reshape(100, self.phys.N_t)
            vu = props_e['up']['v'].repeat(100, 1)
            vd = props_e['down']['v'].repeat(100, 1)
            wu = props_e['up']['W'].repeat(100, 1)
            wd = props_e['down']['W'].repeat(100, 1)
            mu = props_e['up']['mask'].repeat(100, 1)
            md = props_e['down']['mask'].repeat(100, 1)

            J_final = torch.sum(gu * vu * wu * mu + gd * vd * wd * md, dim=1) * self.phys.d_theta
            iu = torch.sum(gu * wu * mu, 1)
            id = torch.sum(gd * wd * md, 1)
            gbar_final = (iu + id) * self.phys.d_theta / D_tot_e.item()

        self.results = {
            'hist': {'loss': loss_hist, 'params': param_hist},
            'viz': {'J': J_final.cpu().numpy(), 'gbar': gbar_final.cpu().numpy()},
            'final': {'alpha': final_alpha, 'tau0': final_tau0}
        }
        self.plot_all()

    def plot_all(self):
        print(">>> Step 3: Evaluation & Visualization...")
        hist = self.results['hist']
        params = hist['params']
        losses = np.array(hist['loss'])

        # --- Export CSV data ---
        epochs_array = np.arange(1, len(params['alpha']) + 1)

        params_df = pd.DataFrame({
            'epoch': epochs_array,
            'alpha': params['alpha'],
            'tau0': params['tau0']
        })
        params_csv = os.path.join(DATA_DIR, "joint_params_evolution.csv")
        params_df.to_csv(params_csv, index=False)
        print(f"  Saved: {params_csv}")

        loss_df = pd.DataFrame({
            'epoch': epochs_array,
            'loss_inv': losses[:, 0],
            'loss_data': losses[:, 1],
            'loss_BTE': losses[:, 2],
            'loss_bc': losses[:, 3],
            'loss_cont': losses[:, 4]
        })
        loss_csv = os.path.join(DATA_DIR, "joint_loss_history.csv")
        loss_df.to_csv(loss_csv, index=False)
        print(f"  Saved: {loss_csv}")

        # ---  Joint parameter trajectory ---
        fig1, ax1 = plt.subplots(figsize=(3.375, 3.0))
        ax1.plot(params['alpha'], params['tau0'], color='#4a7dba', alpha=0.8, zorder=1, linewidth=0.8)
        ax1.scatter(params['alpha'][0], params['tau0'][0],
                    color='#4a7dba', edgecolors='none', marker='o', s=40, zorder=2, label='Start')
        ax1.scatter(params['alpha'][-1], params['tau0'][-1],
                    color='green', edgecolors='none', marker='P', s=60, zorder=3, label='End')
        ax1.scatter(PARAMS['True_Alpha'], PARAMS['True_tau0'],
                    color='#d93026', edgecolors='none', marker='*', s=100, zorder=4, label='True')
        ax1.set_xlabel(r"Altermagnetic coupling $\alpha$")
        ax1.set_ylabel(r"Relaxation time $\tau_0$")
        ax1.tick_params(top=True, right=True)
        ax1.grid(True, linestyle='--', alpha=0.3)
        ax1.legend(frameon=False, loc='best')
        fig1.savefig(os.path.join(FIG_DIR, "param_trajectory.png"), bbox_inches='tight', dpi=600)
        plt.close(fig1)

        # --- Parameter Convergence Dynamics ---
        fig2, (ax2a, ax2b) = plt.subplots(1, 2, figsize=(6.75, 2.5))

        ax2a.axhline(PARAMS['True_Alpha'], color='gray', linestyle='--', linewidth=1.0, alpha=0.6)
        ax2a.plot(params['alpha'], color='#d93026')
        ax2a.text(-0.1, 1.02, "(a)", transform=ax2a.transAxes,
                  fontsize=6, fontweight='normal', va='bottom', ha='right')
        ax2a.set_xlabel("Epoch")
        ax2a.set_ylabel(r"Inverted $\alpha$")
        ax2a.set_ylim(0, 0.5)
        ax2a.xaxis.set_major_locator(ticker.MultipleLocator(20000))
        ax2a.ticklabel_format(style='plain', axis='x')
        ax2a.tick_params(top=True, right=True)

        ax2b.axhline(PARAMS['True_tau0'], color='gray', linestyle='--', linewidth=1.0, alpha=0.6)
        ax2b.plot(params['tau0'], color='#4a7dba')
        ax2b.text(-0.1, 1.02, "(b)", transform=ax2b.transAxes,
                  fontsize=6, fontweight='normal', va='bottom', ha='right')
        ax2b.set_xlabel("Epoch")
        ax2b.set_ylabel(r"Inverted $\tau_0$")
        ax2b.xaxis.set_major_locator(ticker.MultipleLocator(20000))
        ax2b.ticklabel_format(style='plain', axis='x')
        ax2b.tick_params(top=True, right=True)

        plt.subplots_adjust(wspace=0.25)
        fig2.savefig(os.path.join(FIG_DIR, "alpha_tau0_evolution.png"), bbox_inches='tight', dpi=600)
        plt.close(fig2)

        # --- Loss history ---
        fig3, ax3 = plt.subplots(figsize=(3.375, 2.5))
        ax3.semilogy(losses[:, 0], color='#4a7dba', linestyle='-', linewidth=0.8,
                     label=r'$\mathcal{L}_{\mathrm{inv}}$')
        ax3.semilogy(losses[:, 1], color='#d93026', linestyle='--', linewidth=0.8,
                     label=r'$\mathcal{L}_{\mathrm{data}}$')
        ax3.semilogy(losses[:, 2], color='#8fc7de', linestyle='-.', linewidth=0.8,
                     label=r'$\mathcal{L}_{\mathrm{BTE}}$')
        ax3.semilogy(losses[:, 3], color='#fa874f', linestyle=':', linewidth=0.8,
                     label=r'$\mathcal{L}_{\mathrm{bc}}$')
        ax3.semilogy(losses[:, 4], color='#ffd680', linestyle='-', linewidth=0.8,
                     alpha=0.6, label=r'$\mathcal{L}_{\mathrm{cont}}$')
        ax3.set_xlabel("Epoch")
        ax3.set_ylabel("Loss")
        ax3.ticklabel_format(style='plain', axis='x')
        ax3.xaxis.set_major_locator(ticker.MaxNLocator(integer=True, nbins=6))
        ax3.tick_params(top=True, right=True)
        ax3.legend(frameon=False, loc='upper right', ncol=1,
                   fontsize=6, handlelength=1.5, handletextpad=0.3,
                   labelspacing=0.25, borderaxespad=0.2)
        ax3.grid(True, which="major", linestyle='--', alpha=0.3)
        fig3.savefig(os.path.join(FIG_DIR, "loss_history.png"), bbox_inches='tight', dpi=600)
        plt.close(fig3)

        # ---  Current conservation  ---
        solver = NumericalSolver()
        x_true = solver.x_grid
        g_bar_true, _, _ = solver.run(PARAMS['True_Alpha'], PARAMS['True_tau0'], 1.0)

        fig4, ax4 = plt.subplots(figsize=(3.375, 2.5))
        j_vals = self.results['viz']['J']
        ax4.plot(np.linspace(0, 1, 100), j_vals, color='#fa874f')
        ax4.tick_params(top=True, right=True)

        std_val = np.std(j_vals)
        ax4.text(0.05, 0.92, f"Std: {std_val:.3f}", transform=ax4.transAxes,
                fontsize=6, va='top', ha='left',
                bbox=dict(facecolor='white', alpha=0.6, edgecolor='none'))

        ax4.set_xlabel(r"$x/L_x$")
        ax4.set_ylabel(r"$j_x(x)$")
        ax4.set_ylim(np.mean(j_vals) - 0.4, np.mean(j_vals) + 0.4)
        ax4.yaxis.set_major_locator(ticker.MultipleLocator(0.2))
        ax4.grid(axis='y', linestyle='--', alpha=0.3)
        fig4.savefig(os.path.join(FIG_DIR, "current_density.png"), bbox_inches='tight', dpi=600)
        plt.close(fig4)

        # --- local electrochemical-potential profile  ---
        fig5, ax5 = plt.subplots(figsize=(3.375, 2.5))
        ax5.plot(x_true, g_bar_true, color='#4a7dba', linestyle='-', label='Num')
        ax5.plot(np.linspace(0, 1, 100), self.results['viz']['gbar'],
                 color='#d93026', linestyle='--', label='Diff')
        ax5.tick_params(top=True, right=True)

        ax5.text(0.95, 0.95, r"$E_F=1.0$", transform=ax5.transAxes,
                 fontsize=6, va='top', ha='right',
                 bbox=dict(facecolor='white', edgecolor='none', alpha=0.7, pad=1))

        ax5.set_xlabel(r"$x/L_x$")
        ax5.set_ylabel(r"$\bar{g}(x)$")
        ax5.set_ylim(-0.05, 1.05)
        ax5.set_xlim(-0.04, 1.04)
        ax5.legend(frameon=False, loc='lower left')
        fig5.savefig(os.path.join(FIG_DIR, "local_electrochemical_potential_profile.png"), bbox_inches='tight', dpi=600)
        plt.close(fig5)

        print(">>> All figures saved.")


# ==========================================
# 5. Main
# ==========================================
if __name__ == "__main__":
    setup_seed(42)
    runner = JointInversionRunner()
    runner.train()
    print("\nAll tasks completed.")
