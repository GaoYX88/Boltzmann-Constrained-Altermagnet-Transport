# -*- coding: utf-8 -*-
"""
Single-parameter inversion of the altermagnetic coupling alpha.

This script implements the single-parameter inverse calculation described in the
manuscript "Boltzmann-constrained extraction of spin splitting and momentum
relaxation in d-wave altermagnets". Using sparse Fermi-level-dependent
conductance data, the altermagnetic coupling alpha is treated as a learnable
physical parameter and optimized jointly with a differentiable representation of
the steady-state distribution function.

This script implements the baseline single-parameter alpha inversion, the
current-continuity comparison, and the generalization tests reported in the
manuscript. The measurement-noise and data-volume sensitivity tests are provided
as separate scripts in their corresponding experiment folders.
======================================================
Unified script for single-parameter alpha-inversion experiments:
  'wcont=0.5'        — Standard inversion with current-continuity loss
  'wcont=0'          — Ablation without the current-continuity loss
  'noise'            — Redirects to the separate noise-robustness script
  'sensitivity'      — Redirects to the separate data-volume sensitivity script
  'generalize_005'   — Generalization to target alpha = 0.05
  'generalize_02'    — Generalization to target alpha = 0.2
  'generalize_03'    — Generalization to target alpha = 0.3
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
import random
import pandas as pd

# ==========================================
# Experiment Selector (change this to run different experiments)
# ==========================================
EXPERIMENT = 'wcont=0.5'
# Options: 'wcont=0.5' | 'wcont=0' | 'noise' | 'sensitivity'
#          | 'generalize_005' | 'generalize_02' | 'generalize_03'

# ==========================================
# 0. Global Configuration 
# ==========================================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")
print(f"Experiment: {EXPERIMENT}")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
EXP_DIR_NAME = EXPERIMENT.replace('.', '_')
EXP_DIR = os.path.join(BASE_DIR, EXP_DIR_NAME)
MODEL_DIR = os.path.join(EXP_DIR, "saved_models")
DATA_DIR = os.path.join(EXP_DIR, "results_data")
FIG_DIR = os.path.join(EXP_DIR, "figures")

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
    'True_lf': 1.0,

    'Ef_min': 0.5,
    'Ef_max': 1.5,
    'N_data': 8,

    'n_epochs': 25000,
    'lr_net': 1e-3,
    'lr_alpha': 5e-3,
    'batch_size': 1000,
    'N_theta': 288,

    # --- Loss weights ---
    'w_bc': 10.0,
    'w_data_max': 10.0,
    'w_cont': 0.5,

    # --- Experiment-Specific Configurations ---
    'noise_levels': [0.0, 0.01, 0.02, 0.05, 0.10],
    'noise_repeats': 3,
    'sensitivity_N_list': [2, 4, 6, 8, 10, 12, 16, 20],
}


def configure_experiment(exp_name):
    """Override PARAMS based on experiment choice."""
    if exp_name == 'wcont=0':
        PARAMS['w_cont'] = 0.0
    elif exp_name.startswith('generalize_'):
        alpha_str = exp_name.split('_')[1]
        alpha_val = float(alpha_str) / 100.0 if len(alpha_str) <= 2 else float(alpha_str.replace('_', '.'))
        # Handle naming: generalize_005 -> 0.05, generalize_02 -> 0.2, generalize_03 -> 0.3
        if alpha_str == '005':
            alpha_val = 0.05
        elif alpha_str == '02':
            alpha_val = 0.2
        elif alpha_str == '03':
            alpha_val = 0.3
        PARAMS['True_Alpha'] = alpha_val
        PARAMS['w_cont'] = 0.1


configure_experiment(EXPERIMENT)


def setup_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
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

    def run(self, alpha, lf, E_F):
        key = (alpha, lf, E_F)
        if key in self.cache:
            return self.cache[key]
        vF_base = np.sqrt(2 * E_F)
        tau = lf / vF_base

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
        v_neg_abs = np.abs(v_neg)
        D_total = (np.sum(W_pos) + np.sum(W_neg)) * self.d_theta

        lam_pos, lam_neg = v_pos * tau, v_neg_abs * tau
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

    def compute_props(self, E_F_tensor, alpha_scalar):
        vF_base = torch.sqrt(2 * E_F_tensor)
        tau = 1.0 / vF_base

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
        self.net = nn.Sequential(
            nn.Linear(3, 128),
            nn.Tanh(),
            nn.Linear(128, 128),
            nn.Tanh(),
            nn.Linear(128, 128),
            nn.Tanh(),
            nn.Linear(128, 128),
            nn.Tanh(),
            nn.Linear(128, 2),
            nn.Sigmoid()
        )

    def forward(self, x, theta, E_F):
        inp = torch.cat([x, theta, E_F], dim=1)
        out = self.net(inp)
        return out[:, 0:1], out[:, 1:2]


# ==========================================
# 4. Inverse differentiable-solver training framework
# ==========================================
class InverseTrainer:

    def __init__(self, noise_std=0.0, model_tag=""):
        self.phys = DynamicPhysicsEngine(DEVICE)
        self.model = InverseDistributionNet().to(DEVICE)
        self.alpha_param = nn.Parameter(torch.tensor(0.1, device=DEVICE))

        self.optimizer = optim.Adam([
            {'params': self.model.parameters(), 'lr': PARAMS['lr_net']},
            {'params': self.alpha_param, 'lr': PARAMS['lr_alpha']}
        ])
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=PARAMS['n_epochs'], eta_min=1e-6
        )

        self.loss_history = []
        self.alpha_history = []
        self.obs_data_tensors = []
        self.obs_g_values = []
        self.noise_std = noise_std
        self.model_tag = model_tag

        self.ef_points = np.linspace(PARAMS['Ef_min'], PARAMS['Ef_max'], PARAMS['N_data'])
        self.x_data_fixed = torch.linspace(
            0.4 * PARAMS['L_x'], 0.6 * PARAMS['L_x'], 20, device=DEVICE
        ).reshape(-1, 1)

    # ------------------------------------------------------------------
    def generate_ground_truth(self):
        """Generates synthetic Fermi-level-dependent conductance data."""
        print(">>> Step 1: Generating dense-discretization conductance data ...")
        t_start = time.time()
        solver = NumericalSolver()

        print(f"    Target parameters: alpha={PARAMS['True_Alpha']}, lf/Lx={PARAMS['True_lf']}")
        print(f"    Scanning E_F range: [{PARAMS['Ef_min']}, {PARAMS['Ef_max']}], N={PARAMS['N_data']}")
        print(f"    Sample Points: {self.ef_points}")

        self.obs_data_tensors = []
        self.obs_g_values = []

        for val_ef in self.ef_points:
            _, G_true, _ = solver.run(PARAMS['True_Alpha'], PARAMS['True_lf'], val_ef)
            # Optionally add Gaussian noise 
            if self.noise_std > 0:
                G_noisy = G_true + np.random.normal(0, self.noise_std * abs(G_true))
            else:
                G_noisy = G_true
            self.obs_g_values.append(G_noisy)

            t_ef = torch.tensor([[val_ef]], dtype=torch.float32, device=DEVICE)
            t_G = torch.tensor([[G_noisy]], dtype=torch.float32, device=DEVICE)
            self.obs_data_tensors.append((t_ef, t_G))

        self.numerical_time = time.time() - t_start
        print(f"    Generated {len(self.obs_g_values)} data points (noise_std={self.noise_std}).")
        print(f"    Numerical Time: {self.numerical_time:.2f} s")

    # ------------------------------------------------------------------
    def train(self):
        print(">>> Step 2: Inverse Training Start...")
        start_time = time.time()

        # Check for an existing checkpoint for the selected run
        model_name = f"inverse_model_{self.model_tag}.pth" if self.model_tag else "inverse_model_final.pth"
        model_path = os.path.join(MODEL_DIR, model_name)
        if os.path.exists(model_path):
            print(f"  [Inverse solver] Loading existing model: {model_path}")
            checkpoint = torch.load(model_path, map_location=DEVICE)
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.alpha_param = nn.Parameter(checkpoint['alpha_param'].to(DEVICE))

            try:
                self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            except Exception:
                print("  [Warn] Could not load optimizer state (version mismatch), using fresh optimizer.")
            print(f"  Loaded alpha = {self.alpha_param.item():.4f}")
            self.solver_time = 0.0

            # Restore training history from checkpoint (preferred) or CSV (legacy)
            self.alpha_history = checkpoint.get('alpha_history', None)
            self.loss_history = checkpoint.get('loss_history', None)

            if self.alpha_history is None:
                alpha_csv = os.path.join(DATA_DIR, "alpha_evolution.csv")
                if os.path.exists(alpha_csv):
                    df = pd.read_csv(alpha_csv)
                    self.alpha_history = df['alpha'].tolist()
                    print(f"  Restored alpha_history ({len(self.alpha_history)} epochs) from {alpha_csv}")
                else:
                    self.alpha_history = []

            if self.loss_history is None:
                self.loss_history = []

            if self.alpha_history:
                print(f"  Restored alpha_history ({len(self.alpha_history)} epochs)")
            if self.loss_history:
                print(f"  Restored loss_history ({len(self.loss_history)} epochs)")

            self.final_losses = {'Total': -1, 'Data': -1, 'BTE': -1, 'bc': -1, 'cont': -1}
            self._losses_from_checkpoint = True
            return

        for epoch in range(1, PARAMS['n_epochs'] + 1):
            self.optimizer.zero_grad()

            # Dynamic weights: warm-up + delayed current-continuity loss
            w_data_curr = PARAMS['w_data_max'] * min(1.0, epoch / 5000.0)
            if epoch < 10000:
                w_cont_curr = 0.0
            else:
                w_cont_curr = PARAMS['w_cont'] * min(1.0, (epoch - 10000) / 5000.0)

            # A. Boltzmann residual loss (L_BTE)
            N_b = PARAMS['batch_size']
            x_col = torch.rand(N_b, 1, device=DEVICE) * PARAMS['L_x']
            x_col.requires_grad = True
            ef_col = torch.rand(N_b, 1, device=DEVICE) * (PARAMS['Ef_max'] - PARAMS['Ef_min']) + PARAMS['Ef_min']

            x_flat = x_col.repeat(1, self.phys.N_t).reshape(-1, 1)
            ef_flat = ef_col.repeat(1, self.phys.N_t).reshape(-1, 1)
            t_flat = self.phys.theta_grid.repeat(N_b, 1).reshape(-1, 1)

            g_u, g_d = self.model(x_flat, t_flat, ef_flat)
            dg_u_dx = torch.autograd.grad(g_u, x_flat, torch.ones_like(g_u), create_graph=True)[0]
            dg_d_dx = torch.autograd.grad(g_d, x_flat, torch.ones_like(g_d), create_graph=True)[0]

            props, tau, D_total = self.phys.compute_props(ef_col, self.alpha_param)

            g_u = g_u.reshape(N_b, self.phys.N_t)
            g_d = g_d.reshape(N_b, self.phys.N_t)
            dg_u_dx = dg_u_dx.reshape(N_b, self.phys.N_t)
            dg_d_dx = dg_d_dx.reshape(N_b, self.phys.N_t)

            i_u = torch.sum(g_u * props['up']['W'] * props['up']['mask'], 1, keepdim=True)
            i_d = torch.sum(g_d * props['down']['W'] * props['down']['mask'], 1, keepdim=True)
            g_bar = (i_u + i_d) * self.phys.d_theta / D_total

            res_u = props['up']['v'] * dg_u_dx + (g_u - g_bar) / tau
            res_d = props['down']['v'] * dg_d_dx + (g_d - g_bar) / tau
            loss_bte = torch.mean((res_u * props['up']['mask']) ** 2) + \
                       torch.mean((res_d * props['down']['mask']) ** 2)

            # B. Current-continuity loss (L_cont)
            dJ_u = torch.sum(dg_u_dx * props['up']['v'] * props['up']['W'] * props['up']['mask'], 1, keepdim=True)
            dJ_d = torch.sum(dg_d_dx * props['down']['v'] * props['down']['W'] * props['down']['mask'], 1, keepdim=True)
            dJ_total = (dJ_u + dJ_d) * self.phys.d_theta
            loss_cont = torch.mean(dJ_total ** 2)

            # C. Directional contact-boundary loss (L_bc)
            ef_bc = torch.rand(50, 1, device=DEVICE) * (PARAMS['Ef_max'] - PARAMS['Ef_min']) + PARAMS['Ef_min']
            x0 = torch.zeros(50, 1, device=DEVICE)
            xL = torch.ones(50, 1, device=DEVICE) * PARAMS['L_x']

            x0_rep = x0.repeat(1, self.phys.N_t).reshape(-1, 1)
            xL_rep = xL.repeat(1, self.phys.N_t).reshape(-1, 1)
            ef_bc_rep = ef_bc.repeat(1, self.phys.N_t).reshape(-1, 1)
            t_rep = self.phys.theta_grid.repeat(50, 1).reshape(-1, 1)

            gu0, gd0 = self.model(x0_rep, t_rep, ef_bc_rep)
            guL, gdL = self.model(xL_rep, t_rep, ef_bc_rep)

            props_bc, _, _ = self.phys.compute_props(ef_bc, self.alpha_param)
            v_up_flat = props_bc['up']['v'].reshape(-1, 1)
            v_down_flat = props_bc['down']['v'].reshape(-1, 1)

            mask_Lu = (v_up_flat > 0).float()
            mask_Ld = (v_down_flat > 0).float()
            mask_Ru = (v_up_flat < 0).float()
            mask_Rd = (v_down_flat < 0).float()

            loss_bc = torch.mean(((gu0 - PARAMS['g_L']) * mask_Lu) ** 2) + \
                      torch.mean(((gd0 - PARAMS['g_L']) * mask_Ld) ** 2) + \
                      torch.mean(((guL - PARAMS['g_R']) * mask_Ru) ** 2) + \
                      torch.mean(((gdL - PARAMS['g_R']) * mask_Rd) ** 2)

            # D. Conductance-data loss (L_data)
            loss_data = torch.tensor(0.0, device=DEVICE)
            x_data = self.x_data_fixed
            n_data_x = x_data.shape[0]
            x_data_rep = x_data.repeat(1, self.phys.N_t).reshape(-1, 1)
            t_data_rep = self.phys.theta_grid.repeat(n_data_x, 1).reshape(-1, 1)

            for (t_ef_true, t_G_true) in self.obs_data_tensors:
                ef_data_rep = t_ef_true.repeat(n_data_x * self.phys.N_t, 1)
                gu_pred, gd_pred = self.model(x_data_rep, t_data_rep, ef_data_rep)
                props_d, _, _ = self.phys.compute_props(t_ef_true, self.alpha_param)

                gu_2d = gu_pred.reshape(n_data_x, self.phys.N_t)
                gd_2d = gd_pred.reshape(n_data_x, self.phys.N_t)

                vu_2d = props_d['up']['v'].repeat(n_data_x, 1)
                vd_2d = props_d['down']['v'].repeat(n_data_x, 1)
                wu_2d = props_d['up']['W'].repeat(n_data_x, 1)
                wd_2d = props_d['down']['W'].repeat(n_data_x, 1)
                mu_2d = props_d['up']['mask'].repeat(n_data_x, 1)
                md_2d = props_d['down']['mask'].repeat(n_data_x, 1)

                Ju = torch.sum(gu_2d * vu_2d * wu_2d * mu_2d, dim=1) * self.phys.d_theta
                Jd = torch.sum(gd_2d * vd_2d * wd_2d * md_2d, dim=1) * self.phys.d_theta
                G_pred = torch.mean(Ju + Jd)
                loss_data = loss_data + (G_pred - t_G_true.squeeze()) ** 2

            loss_data = loss_data / len(self.obs_data_tensors)

            # Inverse objective
            loss = loss_bte + PARAMS['w_bc'] * loss_bc + \
                   w_data_curr * loss_data + w_cont_curr * loss_cont

            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()
            self.alpha_param.data.clamp_(min=1e-4)
            self.scheduler.step()

            curr_alpha = self.alpha_param.item()
            self.loss_history.append(
                [loss.item(), loss_data.item(), loss_bte.item(), loss_bc.item(), loss_cont.item()]
            )
            self.alpha_history.append(curr_alpha)

            if epoch % 1000 == 0:
                print(f"Ep {epoch} | Total: {loss.item():.2e} | Data: {loss_data.item():.2e} | "
                      f"BTE: {loss_bte.item():.2e} | cont({w_cont_curr:.1f}): {loss_cont.item():.2e} | "
                      f"alpha: {curr_alpha:.4f}")

        self.solver_time = time.time() - start_time
        self.final_losses = {
            'Total': loss.item(), 'Data': loss_data.item(), 'BTE': loss_bte.item(),
            'bc': loss_bc.item(), 'cont': loss_cont.item()
        }

        # Save model
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'alpha_param': self.alpha_param,
            'optimizer_state_dict': self.optimizer.state_dict(),
            'alpha_history': self.alpha_history,
            'loss_history': self.loss_history,
        }, model_path)
        print(f"Model saved to {model_path}")
        print(f"Training Done. Time: {self.solver_time:.1f}s. Final alpha: {curr_alpha:.4f}")

    # ------------------------------------------------------------------
    def evaluate_and_plot(self, result_dict=None):
        print(">>> Step 3: Evaluation & Visualization...")
        solver = NumericalSolver()

        # ----  Alpha Evolution ---
        if self.alpha_history:
            alpha_df = pd.DataFrame({
                'epoch': np.arange(1, len(self.alpha_history) + 1),
                'alpha': self.alpha_history
            })
            alpha_df.to_csv(os.path.join(DATA_DIR, "alpha_evolution.csv"), index=False)

            plt.figure()
            plt.plot(self.alpha_history, 'r-', label='Inverted')
            plt.axhline(PARAMS['True_Alpha'], color='k', linestyle='--', label='True')
            plt.xlabel("Epoch"); plt.ylabel(r"Inverted $\alpha$")
            plt.title(f"Alpha-inversion trajectory (final: {self.alpha_history[-1]:.4f})")
            plt.legend(); plt.grid()
            plt.savefig(os.path.join(FIG_DIR, "alpha_evolution.png"))
            plt.close()

        # ---- Macroscopic Conductance Spectrum ----
        ef_vals = self.ef_points
        g_true_vals = self.obs_g_values
        ef_dense = np.linspace(PARAMS['Ef_min'], PARAMS['Ef_max'], 50)
        g_pred_vals = []

        x_eval = torch.linspace(0, 1, 100, device=DEVICE).reshape(-1, 1)
        x_rep = x_eval.repeat(1, self.phys.N_t).reshape(-1, 1)
        t_rep = self.phys.theta_grid.repeat(100, 1).reshape(-1, 1)

        self.model.eval()
        with torch.no_grad():
            for val_ef in ef_dense:
                ef_tensor = torch.tensor([[val_ef]], dtype=torch.float32, device=DEVICE)
                ef_rep = ef_tensor.repeat(100 * self.phys.N_t, 1)
                gu, gd = self.model(x_rep, t_rep, ef_rep)
                props, _, _ = self.phys.compute_props(ef_tensor, self.alpha_param)

                gu = gu.reshape(100, self.phys.N_t)
                gd = gd.reshape(100, self.phys.N_t)
                vu = props['up']['v'].repeat(100, 1)
                vd = props['down']['v'].repeat(100, 1)
                wu = props['up']['W'].repeat(100, 1)
                wd = props['down']['W'].repeat(100, 1)
                mu = props['up']['mask'].repeat(100, 1)
                md = props['down']['mask'].repeat(100, 1)

                J = torch.sum(gu * vu * wu * mu + gd * vd * wd * md, dim=1) * self.phys.d_theta
                g_pred_vals.append(torch.mean(J).item())

        plt.figure()
        plt.plot(ef_vals, g_true_vals, 'ko', label='Observed Data', markersize=4)
        plt.plot(ef_dense, g_pred_vals, color='#d93026', linestyle='-', label='Inverse reconstruction', linewidth=1.2)
        plt.xlabel(r"Fermi level $E_F$"); plt.ylabel("Conductance $G$")
        plt.title("Fermi-level-dependent conductance fit")
        plt.legend(); plt.grid(True)
        plt.savefig(os.path.join(FIG_DIR, "macroscopic_conductance_fit.png"))
        plt.close()

        # ---- Spin-resolved nonequilibrium phase-space distributions ----
        test_efs = [PARAMS['Ef_min'], (PARAMS['Ef_min'] + PARAMS['Ef_max']) / 2, PARAMS['Ef_max']]

        from matplotlib.colors import LinearSegmentedColormap
        custom_cmap = LinearSegmentedColormap.from_list("custom_theme",
            ['#4a7dba', '#8fc7de', '#ffd680', '#fa874f', '#d93026'])

        gu_all, gd_all = [], []
        with torch.no_grad():
            for i, val_ef in enumerate(test_efs):
                ef_tensor = torch.tensor([[val_ef]], dtype=torch.float32, device=DEVICE)
                ef_rep = ef_tensor.repeat(100 * self.phys.N_t, 1)
                gu, gd = self.model(x_rep, t_rep, ef_rep)
                gu_all.append(gu.reshape(100, self.phys.N_t).cpu().numpy().T)
                gd_all.append(gd.reshape(100, self.phys.N_t).cpu().numpy().T)

        vmin_global = min(np.min(gu_all), np.min(gd_all))
        vmax_global = max(np.max(gu_all), np.max(gd_all))

        fig3, axes3 = plt.subplots(3, 2, figsize=(6.75, 7.5), sharex=True, sharey=True)
        subplot_labels = ['(a)', '(b)', '(c)', '(d)', '(e)', '(f)']
        text_box_style = dict(facecolor='black', edgecolor='none', alpha=0.3, pad=1.5)

        for i in range(3):
            ax1, ax2 = axes3[i]
            im1 = ax1.imshow(gu_all[i], aspect='auto', origin='lower',
                             extent=[0, 1, 0, 2 * np.pi], cmap=custom_cmap,
                             vmin=vmin_global, vmax=vmax_global)
            im2 = ax2.imshow(gd_all[i], aspect='auto', origin='lower',
                             extent=[0, 1, 0, 2 * np.pi], cmap=custom_cmap,
                             vmin=vmin_global, vmax=vmax_global)

            ax1.text(0.05, 0.95, r"Spin Up $\uparrow$", transform=ax1.transAxes,
                     color='white', va='top', ha='left', bbox=text_box_style)
            ax2.text(0.05, 0.95, r"Spin Down $\downarrow$", transform=ax2.transAxes,
                     color='white', va='top', ha='left', bbox=text_box_style)

            for ax in [ax1, ax2]:
                ax.tick_params(top=True, right=True)

            label_idx = i * 2
            ax1.text(-0.1, 1.05, subplot_labels[label_idx], transform=ax1.transAxes,
                     fontsize=6, fontweight='normal', va='bottom', ha='right')
            ax2.text(-0.05, 1.05, subplot_labels[label_idx + 1], transform=ax2.transAxes,
                     fontsize=6, fontweight='normal', va='bottom', ha='right')

            ef_text = r"$E_F={}$".format(test_efs[i])
            ax2.text(0.95, 0.05, ef_text, transform=ax2.transAxes,
                     fontsize=6, va='bottom', ha='right',
                     bbox=dict(facecolor='white', edgecolor='none', alpha=0.7, pad=1))

        for ax in axes3[:, 0]:
            ax.set_ylabel(r"$\theta$ (rad)")
            ax.set_yticks([0, np.pi, 2*np.pi])
            ax.set_yticklabels(['0', r'$\pi$', r'$2\pi$'])

        for ax in axes3[-1, :]:
            ax.set_xlabel(r"$x / L_x$")

        cbar = fig3.colorbar(im2, ax=axes3, fraction=0.03, pad=0.05, shrink=0.9)
        cbar.set_label(r"$g_{\uparrow, \downarrow}(x, \theta)$", fontsize=6)
        cbar.ax.tick_params(labelsize=6, direction='in')

        plt.subplots_adjust(left=0.1, right=0.85, wspace=0.1, hspace=0.25)
        plt.savefig(os.path.join(FIG_DIR, "microscopic_phase-space_heatmaps.png"), bbox_inches='tight', dpi=600)
        plt.close()

        # ----  Loss History ----
        if self.loss_history:
            hist = np.array(self.loss_history)
            fig_loss, ax_loss = plt.subplots(figsize=(3.375, 2.5))
            ax_loss.semilogy(hist[:, 0], color='#4a7dba', linestyle='-', linewidth=0.8,
                             label=r'$\mathcal{L}_{\mathrm{inv}}$')
            ax_loss.semilogy(hist[:, 1], color='#d93026', linestyle='--', linewidth=0.8,
                             label=r'$\mathcal{L}_{\mathrm{data}}$')
            ax_loss.semilogy(hist[:, 2], color='#8fc7de', linestyle='-.', linewidth=0.8,
                             label=r'$\mathcal{L}_{\mathrm{BTE}}$')
            ax_loss.semilogy(hist[:, 3], color='#fa874f', linestyle=':', linewidth=0.8,
                             label=r'$\mathcal{L}_{\mathrm{bc}}$')
            if hist.shape[1] > 4:
                ax_loss.semilogy(hist[:, 4], color='#ffd680', linestyle='-', linewidth=0.8,
                                 alpha=0.6, label=r'$\mathcal{L}_{\mathrm{cont}}$')
            ax_loss.set_xlabel("Epoch")
            ax_loss.set_ylabel("Loss")
            ax_loss.ticklabel_format(style='plain', axis='x')
            ax_loss.xaxis.set_major_locator(ticker.MaxNLocator(integer=True, nbins=6))
            ax_loss.tick_params(top=True, right=True)
            ax_loss.legend(frameon=False, loc='upper right', ncol=1,
                           fontsize=6, handlelength=1.5, handletextpad=0.3,
                           labelspacing=0.25, borderaxespad=0.2)
            ax_loss.grid(True, which="major", linestyle='--', alpha=0.3)
            plt.savefig(os.path.join(FIG_DIR, "loss_history.png"), bbox_inches='tight', dpi=600)
            plt.close()
        

        # ---- Local electrochemical-potential profiles ----
        fig5, axes5 = plt.subplots(1, 3, figsize=(6.75, 2.25), sharex=True, sharey=True)
        subplot_labels = ['(a)', '(b)', '(c)']
        for i, val_ef in enumerate(test_efs):
            g_bar_num, _, _ = solver.run(PARAMS['True_Alpha'], PARAMS['True_lf'], val_ef)
            with torch.no_grad():
                ef_tensor = torch.tensor([[val_ef]], dtype=torch.float32, device=DEVICE)
                ef_rep = ef_tensor.repeat(100 * self.phys.N_t, 1)
                gu, gd = self.model(x_rep, t_rep, ef_rep)
                props, _, D_total = self.phys.compute_props(ef_tensor, self.alpha_param)
                gu = gu.reshape(100, self.phys.N_t)
                gd = gd.reshape(100, self.phys.N_t)
                wu = props['up']['W'].repeat(100, 1)
                wd = props['down']['W'].repeat(100, 1)
                mu = props['up']['mask'].repeat(100, 1)
                md = props['down']['mask'].repeat(100, 1)
                iu = torch.sum(gu * wu * mu, 1)
                id_ = torch.sum(gd * wd * md, 1)
                gbar_pred = (iu + id_) * self.phys.d_theta / D_total.item()
                gbar_pred = gbar_pred.cpu().numpy()
            ax = axes5[i]
            ax.plot(np.linspace(0, 1, solver.Nx), g_bar_num, color='#4a7dba', linestyle='-', label='Num')
            ax.plot(np.linspace(0, 1, 100), gbar_pred, color='#d93026', linestyle='--', label='Diff')

            ax.tick_params(top=True, right=True)

            ax.text(0, 1.02, subplot_labels[i], transform=ax.transAxes,
                    fontsize=6, fontweight='normal', va='bottom', ha='right')

            param_text = r"$E_F={}$".format(val_ef)
            ax.text(0.95, 0.95, param_text, transform=ax.transAxes,
                    fontsize=6, va='top', ha='right',
                    bbox=dict(facecolor='white', edgecolor='none', alpha=0.7, pad=1))

            ax.set_ylim(-0.05, 1.05)
            ax.set_xlim(-0.04, 1.04)
            if i == 0:
                ax.set_ylabel(r"$\bar{g}(x)$")
            ax.set_xlabel(r"$x / L_x$")
            if i == 0:
                ax.legend(loc='lower left', frameon=False)
        plt.subplots_adjust(wspace=0.1, hspace=0.1)
        plt.savefig(os.path.join(FIG_DIR, "local_electrochemical_potential_profiles.png"), bbox_inches='tight', dpi=600)
        plt.close()

        # ---- Current-continuity check ----
        COLUMN_COLORS = ['#4a7dba', '#fa874f', '#d93026']
        subplot_labels_curr = ['(a)', '(b)', '(c)']

        fig6, axes6 = plt.subplots(1, 3, figsize=(6.75, 2.25))
        x_coords = np.linspace(0, 1, 100)
        current_dict = {'x': x_coords}

        for i, val_ef in enumerate(test_efs):
            with torch.no_grad():
                ef_tensor = torch.tensor([[val_ef]], dtype=torch.float32, device=DEVICE)
                ef_rep = ef_tensor.repeat(100 * self.phys.N_t, 1)
                gu, gd = self.model(x_rep, t_rep, ef_rep)
                props, _, _ = self.phys.compute_props(ef_tensor, self.alpha_param)
                gu = gu.reshape(100, self.phys.N_t)
                gd = gd.reshape(100, self.phys.N_t)
                vu = props['up']['v'].repeat(100, 1)
                vd = props['down']['v'].repeat(100, 1)
                wu = props['up']['W'].repeat(100, 1)
                wd = props['down']['W'].repeat(100, 1)
                mu = props['up']['mask'].repeat(100, 1)
                md = props['down']['mask'].repeat(100, 1)
                Ju = torch.sum(gu * vu * wu * mu, dim=1)
                Jd = torch.sum(gd * vd * wd * md, dim=1)
                J_diff = (Ju + Jd) * self.phys.d_theta
                J_diff = J_diff.cpu().numpy()

            current_dict[f'J_ef_{val_ef:.1f}'] = J_diff
            ax = axes6[i]
            ax.plot(np.linspace(0, 1, 100), J_diff, color=COLUMN_COLORS[i])

            ax.tick_params(top=True, right=True)

            ax.text(-0.1, 1.02, subplot_labels_curr[i], transform=ax.transAxes,
                    fontsize=6, fontweight='normal', va='bottom', ha='right')

            std_val = np.std(J_diff)
            ax.text(0.05, 0.92, f"Std: {std_val:.3f}", transform=ax.transAxes,
                    fontsize=6, va='top', ha='left',
                    bbox=dict(facecolor='white', alpha=0.6, edgecolor='none'))

            ef_text = r"$E_F={}$".format(val_ef)
            ax.text(0.95, 0.95, ef_text, transform=ax.transAxes,
                    fontsize=6, va='top', ha='right',
                    bbox=dict(facecolor='white', edgecolor='none', alpha=0.7, pad=1))

            ax.set_xlabel(r"$x/L_x$")
            ax.set_ylabel(r"$j_x(x)$")

            mean_j = np.mean(J_diff)
            std_j = np.std(J_diff)
            margin = max(0.2, 3.0 * std_j)
            ax.set_ylim(mean_j - margin, mean_j + margin)
            ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=5))
            ax.grid(axis='y', linestyle='--', alpha=0.3)

        current_df = pd.DataFrame(current_dict)
        current_df.to_csv(os.path.join(DATA_DIR, "current_profiles.csv"), index=False)

        plt.subplots_adjust(wspace=0.1)
        plt.savefig(os.path.join(FIG_DIR, "current_density.png"), bbox_inches='tight', dpi=600)
        plt.close()

        # ---- Final Report ----
        final_alpha = self.alpha_history[-1] if self.alpha_history else self.alpha_param.item()
        err_val = abs(final_alpha - PARAMS['True_Alpha']) / PARAMS['True_Alpha'] * 100

        print("\n" + "=" * 50)
        print("        [Final Result Summary]        ")
        print("=" * 50)
        print(f"Target alpha      : {PARAMS['True_Alpha']:.4f}")
        print(f"Inverted alpha    : {final_alpha:.4f}")
        print(f"Relative Error    : {err_val:.4f}%")
        print("=" * 50 + "\n")

        with open(os.path.join(DATA_DIR, "inversion_result.txt"), "w") as f:
            f.write("==================================================\n")
            f.write("        Single-Parameter Alpha-Inversion Report\n")
            f.write("==================================================\n")
            f.write("[Inversion Result]\n")
            f.write(f"Target alpha    : {PARAMS['True_Alpha']:.4f}\n")
            f.write(f"Inverted alpha  : {final_alpha:.4f}\n")
            f.write(f"Relative Error  : {err_val:.4f}%\n\n")
            f.write("[Experiment Settings]\n")
            f.write(f"Fixed lf/Lx     : {PARAMS['True_lf']}\n")
            f.write(f"E_F range       : [{PARAMS['Ef_min']}, {PARAMS['Ef_max']}]\n")
            f.write(f"N_data          : {PARAMS['N_data']}\n")
            f.write(f"w_cont          : {PARAMS['w_cont']}\n")
            f.write(f"Model Config    : MLP, Hidden=128\n")
            f.write(f"Input Dims      : 3 (x, theta, EF)\n\n")
            f.write("[Time Statistics]\n")
            f.write(f"Numerical Time  : {self.numerical_time:.2f} s\n")
            f.write(f"Diff. solver time : {self.solver_time:.2f} s\n\n")
            f.write("[Final Losses]\n")
            if getattr(self, '_losses_from_checkpoint', False):
                f.write("(Not available — pretrained checkpoint loaded.)\n")
            else:
                f.write(f"Total Loss      : {self.final_losses['Total']:.2e}\n")
                f.write(f"Data Loss       : {self.final_losses['Data']:.2e}\n")
                f.write(f"BTE Loss        : {self.final_losses['BTE']:.2e}\n")
                f.write(f"bc Loss         : {self.final_losses['bc']:.2e}\n")
                f.write(f"cont Loss       : {self.final_losses['cont']:.2e}\n")
            f.write("==================================================\n")

        print(f"Report saved to {os.path.join(DATA_DIR, 'inversion_result.txt')}")

        if result_dict is not None:
            result_dict['final_alpha'] = final_alpha
            result_dict['error'] = err_val


# ==========================================
# 5. Experiment Runners
# ==========================================

def run_standard():
    """Run a single alpha inversion with the current loss-weight configuration."""
    setup_seed(42)
    trainer = InverseTrainer()
    trainer.generate_ground_truth()
    trainer.train()
    trainer.evaluate_and_plot()
    print("\nAll tasks completed.")


def run_noise():
    """Noise robustness: test across multiple noise levels with repeats."""
    print("=" * 60)
    print(">>> Noise Robustness Experiment <<<")
    print("    Please run:  cd noise && python3 noise.py")
    print("=" * 60)
    return


def run_sensitivity():
    """Data-volume sensitivity: test inversion accuracy versus N_data."""
    print("=" * 60)
    print(">>> Data Sensitivity Experiment <<<")
    print("    Please run:  cd sensitivity && python3 sensitivity.py")
    print("=" * 60)
    return


def run_generalization():
    """Generalization: test inversion on unseen alpha values."""
    print("=" * 60)
    print(f">>> Generalization test (target alpha = {PARAMS['True_Alpha']}) <<<")
    print("=" * 60)

    setup_seed(42)
    trainer = InverseTrainer()
    trainer.generate_ground_truth()
    trainer.train()
    trainer.evaluate_and_plot()
    print(f"\nGeneralization test (alpha={PARAMS['True_Alpha']}) complete.")


# ==========================================
# 6.main
# ==========================================
EXPERIMENT_RUNNERS = {
    'wcont=0.5': run_standard,
    'wcont=0': run_standard,
    'noise': run_noise,
    'sensitivity': run_sensitivity,
    'generalize_005': run_generalization,
    'generalize_02': run_generalization,
    'generalize_03': run_generalization,
}

if __name__ == "__main__":
    if EXPERIMENT not in EXPERIMENT_RUNNERS:
        raise ValueError(f"Unknown EXPERIMENT '{EXPERIMENT}'. "
                         f"Options: {list(EXPERIMENT_RUNNERS.keys())}")

    start_all = time.time()
    EXPERIMENT_RUNNERS[EXPERIMENT]()
    print(f"\nTotal Execution Time: {time.time() - start_all:.1f}s")
