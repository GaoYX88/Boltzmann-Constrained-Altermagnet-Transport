# -*- coding: utf-8 -*-
"""
Noise-robustness test for single-parameter alpha inversion.

This script evaluates the robustness of Boltzmann-constrained alpha inversion
under Gaussian perturbations of Fermi-level-dependent conductance data.

Gaussian relative noise levels of 0%, 1%, 2%, 5%, and 10% are tested, with
three independent repeats for each noise level.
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
    'True_Alpha': 0.4,
    'True_lf': 1.0,
    'Ef_min': 0.5,
    'Ef_max': 1.5,
    'N_data': 8,

    'n_epochs': 25000,
    'lr_net': 1e-3,
    'layers': 5,
    'hidden': 128,
    'N_theta': 288,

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

    def run(self, alpha, lf, E_F):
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
        return g_bar, G, J_list


# ==========================================
# 2. Dynamic Physics Engine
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
# 4. Noise Robustness Scanner
# ==========================================
class RobustnessRunner:
    def __init__(self):
        self.phys = DynamicPhysicsEngine(DEVICE)
        self.x_data_fixed = torch.linspace(
            0.4 * PARAMS['L_x'], 0.6 * PARAMS['L_x'], 20, device=DEVICE
        ).reshape(-1, 1)

        self.results_list = []
        self.history_store = {}

        self.ef_points = np.linspace(PARAMS['Ef_min'], PARAMS['Ef_max'], PARAMS['N_data'])
        self.ground_truth_G = None

    def prepare_ground_truth(self):
        """Load or generate dense-discretization conductance reference data."""
        if self.ground_truth_G is not None:
            return

        ref_csv = os.path.join(DATA_DIR, "conductance_reference.csv")

        if os.path.exists(ref_csv):
            print(f">>> Loading cached dense-discretization conductance data: {ref_csv}")
            df = pd.read_csv(ref_csv)
            self.ef_points = df["E_F"].to_numpy()
            self.ground_truth_G = df["G"].to_numpy().tolist()
            return

        print(">>> Generating dense-discretization conductance data ...")
        solver = NumericalSolver()
        self.ground_truth_G = []

        for val_ef in self.ef_points:
            _, G_true, _ = solver.run(PARAMS['True_Alpha'], PARAMS['True_lf'], val_ef)
            self.ground_truth_G.append(G_true)

        pd.DataFrame({
            "E_F": self.ef_points,
            "G": self.ground_truth_G
        }).to_csv(ref_csv, index=False)

        print(f">>> Cached conductance reference saved to: {ref_csv}")
        

    def get_noisy_data(self, noise_level):
        self.prepare_ground_truth()
        obs_data = []
        for i, val_ef in enumerate(self.ef_points):
            G_true = self.ground_truth_G[i]
            noise = np.random.normal(0, 1) * noise_level
            G_noisy = G_true * (1.0 + noise)

            t_ef = torch.tensor([[val_ef]], dtype=torch.float32, device=DEVICE)
            t_G = torch.tensor([[G_noisy]], dtype=torch.float32, device=DEVICE)
            obs_data.append((t_ef, t_G))
        return obs_data

    def train_case(self, noise_level, run_idx):
        tag = f"noise{int(noise_level * 100):02d}_run{run_idx + 1}"
        model_path = os.path.join(MODEL_DIR, f"inverse_model_{tag}.pth")

        print(f"\n>>> Running noise robustness case: "
              f"noise={noise_level * 100:.0f}%, run={run_idx + 1}")
        model = InverseDistributionNet().to(DEVICE)
        alpha_param = nn.Parameter(torch.tensor(0.1, device=DEVICE))

        lr_net = PARAMS['lr_net']
        lr_alpha = 5.0 * lr_net
        optimizer = optim.Adam([
            {'params': model.parameters(), 'lr': lr_net},
            {'params': alpha_param, 'lr': lr_alpha}
        ])
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=PARAMS['n_epochs'], eta_min=1e-6
        )

        start_time = time.time()
        loss_hist = []
        alpha_hist = []
        loaded_checkpoint = False

        if os.path.exists(model_path):
            print(f"    [Inverse solver] Loading existing model: {model_path}")
            checkpoint = torch.load(model_path, map_location=DEVICE)

            model.load_state_dict(checkpoint['model_state_dict'])

            with torch.no_grad():
                alpha_param.copy_(checkpoint['alpha_param'].to(DEVICE))

            alpha_hist = checkpoint.get('alpha_history', [])
            loss_hist = checkpoint.get('loss_history', [])

            if not alpha_hist or not loss_hist:
                print("    [Warn] Checkpoint has no training history; retraining this case.")
            else:
                train_time = np.nan
                summary_csv = os.path.join(DATA_DIR, "robustness_results.csv")

                if os.path.exists(summary_csv):
                    old_df = pd.read_csv(summary_csv)
                    row = old_df[
                        (old_df["noise_pct"] == int(noise_level * 100)) &
                        (old_df["run"] == run_idx + 1)
                    ]

                    if not row.empty:
                        if "solver_time" in row.columns:
                            train_time = float(row.iloc[0]["solver_time"])
                        elif "pinn_time" in row.columns:
                            train_time = float(row.iloc[0]["pinn_time"])

                loaded_checkpoint = True

        if not loaded_checkpoint:
            obs_data = self.get_noisy_data(noise_level)
                           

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

                props, tau, D_total = self.phys.compute_props(ef_col, alpha_param)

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
                props_bc, _, _ = self.phys.compute_props(ef_bc, alpha_param)
                m_Lu = (props_bc['up']['v'] > 0).float().reshape(-1, 1)
                m_Ld = (props_bc['down']['v'] > 0).float().reshape(-1, 1)
                m_Ru = (props_bc['up']['v'] < 0).float().reshape(-1, 1)
                m_Rd = (props_bc['down']['v'] < 0).float().reshape(-1, 1)
                loss_bc = torch.mean(((gu0 - PARAMS['g_L']) * m_Lu) ** 2 + ((gd0 - PARAMS['g_L']) * m_Ld) ** 2 +
                                    ((guL - PARAMS['g_R']) * m_Ru) ** 2 + ((gdL - PARAMS['g_R']) * m_Rd) ** 2)

                # Conductance-data loss (L_data)
                loss_data = torch.tensor(0.0, device=DEVICE)
                n_d = self.x_data_fixed.shape[0]
                x_rep = self.x_data_fixed.repeat(1, self.phys.N_t).reshape(-1, 1)
                t_rep_d = self.phys.theta_grid.repeat(n_d, 1).reshape(-1, 1)
                for (t_ef, t_G) in obs_data:
                    ef_rep = t_ef.repeat(n_d * self.phys.N_t, 1)
                    gu, gd = model(x_rep, t_rep_d, ef_rep)
                    props_d, _, _ = self.phys.compute_props(t_ef, alpha_param)
                    gu = gu.reshape(n_d, self.phys.N_t)
                    gd = gd.reshape(n_d, self.phys.N_t)
                    vu = props_d['up']['v'].repeat(n_d, 1)
                    vd = props_d['down']['v'].repeat(n_d, 1)
                    wu = props_d['up']['W'].repeat(n_d, 1)
                    wd = props_d['down']['W'].repeat(n_d, 1)
                    mu = props_d['up']['mask'].repeat(n_d, 1)
                    md = props_d['down']['mask'].repeat(n_d, 1)
                    J = torch.sum(gu * vu * wu * mu + gd * vd * wd * md, dim=1) * self.phys.d_theta
                    loss_data += (torch.mean(J) - t_G.squeeze()) ** 2
                loss_data /= len(obs_data)

                # Inverse objective
                loss = loss_bte + PARAMS['w_bc'] * loss_bc + \
                    w_data_curr * loss_data + w_cont_curr * loss_cont

                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                alpha_param.data.clamp_(min=1e-4)
                scheduler.step()

                curr_alpha = alpha_param.item()
                loss_hist.append([loss.item(), loss_data.item(), loss_bte.item(), loss_bc.item(), loss_cont.item()])
                alpha_hist.append(curr_alpha)

                if epoch % 5000 == 0:
                    print(f"    Ep {epoch} | Total: {loss.item():.2e} | Data: {loss_data.item():.2e} | "
                          f"BTE: {loss_bte.item():.2e} | cont({w_cont_curr:.1f}): {loss_cont.item():.2e} | "
                          f"alpha: {curr_alpha:.4f}")
            train_time = time.time() - start_time

        final_alpha = alpha_param.item()                
        err = abs(final_alpha - PARAMS['True_Alpha']) / PARAMS['True_Alpha'] * 100
        print(f"    Done. noise={noise_level:.2f}, alpha={final_alpha:.4f}, error={err:.2f}%")

        with torch.no_grad():
            x_eval = torch.linspace(0, 1, 100, device=DEVICE).reshape(-1, 1)
            t_eval = self.phys.theta_grid.repeat(100, 1).reshape(-1, 1)
            ef_eval = torch.ones(100 * self.phys.N_t, 1, device=DEVICE)
            gu, gd = model(x_eval.repeat(1, self.phys.N_t).reshape(-1, 1), t_eval, ef_eval)
            props_e, _, D_tot_e = self.phys.compute_props(
                torch.tensor([[1.0]], device=DEVICE), alpha_param)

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

        # Save model
        tag = f"noise{int(noise_level * 100):02d}_run{run_idx + 1}"
        model_path = os.path.join(MODEL_DIR, f"inverse_model_{tag}.pth")
        if not loaded_checkpoint:
            torch.save({
                'model_state_dict': model.state_dict(),
                'alpha_param': alpha_param.detach(),
                'optimizer_state_dict': optimizer.state_dict(),
                'alpha_history': alpha_hist,
                'loss_history': loss_hist,
            }, model_path)
            print(f"    Model saved to {model_path}")

        loss_value = loss_hist[-1][0] if loss_hist else np.nan

        return {
            'final_alpha': final_alpha,
            'err': err,
            'loss': loss_value,
            'time': train_time,
            'hist': {'alpha': alpha_hist, 'loss': loss_hist},
            'viz': {'J': J_final.cpu().numpy(), 'gbar': gbar_final.cpu().numpy()}
        }

    def run_robustness_scan(self):
        noise_levels = [0.0, 0.01, 0.02, 0.05, 0.1]
        n_repeats = 3
        all_results = []

        for run_idx in range(n_repeats):
            for noise in noise_levels:
                seed = 42 + run_idx * 100
                setup_seed(seed)

                res = self.train_case(noise, run_idx)

                self.history_store[(run_idx, noise)] = res
                final_alpha = res['final_alpha']
                err = res['err']
                all_results.append({
                    'noise_level': noise,
                    'noise_pct': int(noise * 100),
                    'run': run_idx + 1,
                    'final_alpha': final_alpha,
                    'target_alpha': PARAMS['True_Alpha'],
                    'error': err,
                    'solver_time': res['time']
                })
                print(f"  Result: alpha={final_alpha:.4f}, error={err:.2f}%")

        self.results_df = pd.DataFrame(all_results)
        self.results_df.to_csv(os.path.join(DATA_DIR, "robustness_results.csv"), index=False)
        print("\n>>> Robustness Scan Completed.")

        self.plot_trend()

    def plot_trend(self):
        print(">>> Plotting Trend Figure ...")
        df = self.results_df

        # Compute mean per noise level
        stats = df.groupby('noise_level')['error'].mean().reset_index()

        # Save CSV
        csv_path = os.path.join(DATA_DIR, "noise_robustness.csv")
        stats.to_csv(csv_path, index=False)
        print(f"  Saved: {csv_path}")

        # Plot mean line only
        fig, ax = plt.subplots(figsize=(3.375, 2.5))
        ax.plot(stats['noise_level'] * 100, stats['error'], 'o-',
                color='#4a7dba', linewidth=1.0, markersize=4)

        for _, row in stats.iterrows():
            ax.annotate(f"{row['error']:.2f}%",
                        (row['noise_level'] * 100, row['error']),
                        textcoords="offset points", xytext=(0, 6),
                        ha='center', fontsize=5)

        ax.set_xlabel("Noise Level (%)")
        ax.set_ylabel("Relative Error (%)")
        ax.tick_params(top=True, right=True)
        ax.grid(True, linestyle='--', alpha=0.3)

        fig.savefig(os.path.join(FIG_DIR, "noise_robustness.png"),
                    bbox_inches='tight', dpi=600)
        plt.close(fig)
        print(">>> Figure Saved.")


# ==========================================
# 5. Main
# ==========================================
if __name__ == "__main__":
    runner = RobustnessRunner()
    runner.run_robustness_scan()
    print("\nAll tasks completed.")
