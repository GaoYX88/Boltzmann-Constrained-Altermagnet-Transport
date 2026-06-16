# -*- coding: utf-8 -*-
"""
Forward differentiable Boltzmann-solver benchmark for d-wave altermagnets.

This script implements the forward transport benchmark described in the manuscript
"Boltzmann-constrained extraction of spin splitting and momentum relaxation in
d-wave altermagnets". For fixed microscopic parameters, a differentiable neural
representation of the steady-state distribution function is optimized subject to
the linearized Boltzmann equation, directional contact injection, and local particle
conservation, and is benchmarked against a dense-discretization Boltzmann solver.

The script generates the local electrochemical-potential profiles and the
spin-resolved nonequilibrium phase-space distributions used in the forward
benchmark.
"""
import os
import time
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import solve
from matplotlib import rcParams
import random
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
    if not os.path.exists(folder):
        os.makedirs(folder)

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

THEME_COLORS = {
    'dark_blue': '#4a7dba',
    'light_blue': '#8fc7de',
    'yellow': '#ffd680',
    'orange': '#fa874f',
    'red': '#d93026'
}
PARAMS = {
    'L_x': 1.0,
    'E_F': 1.0,
    'g_L': 1.0,
    'g_R': 0.0,

    # --- Numerical Solver Parameters ---
    'N_x_num': 5000,   
    'N_theta_num': 5000,
    'v_cutoff': 0.02,

    # --- Differentiable-solver training parameters --- 
    'n_epochs': 20000,    
    'lr': 1e-3,           
    'batch_size_x': 1000, 
    'N_theta_diff': 288, 
    'w_bc': 20.0,
    'w_cont': 0,

    'save_current_diagnostic': False
}

def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True

# ==========================================
# 1. Physics Engine
# ==========================================
class PhysicsEngine:
    """Computes angular Fermi-surface quantities for the differentiable Boltzmann solver."""
    def __init__(self, alpha, lf, device=DEVICE):
        self.alpha = alpha
        self.E_F = PARAMS['E_F']
        self.v_cutoff = PARAMS['v_cutoff']
        self.device = device
        
        self.vF_base = np.sqrt(2 * self.E_F)
        self.tau = lf / self.vF_base
        
        self.N_t = PARAMS['N_theta_diff']
        self.theta_grid = torch.linspace(0, 2*np.pi, self.N_t + 1, device=device)[:-1].reshape(1, -1)
        self.d_theta = 2 * np.pi / self.N_t
        
        self.props = {}
        for sigma in [1, -1]:
            key = 'up' if sigma == 1 else 'down'
            
            cos_2t = torch.cos(2 * self.theta_grid)
            A = 0.5 + self.alpha * sigma * cos_2t
            A = torch.clamp(A, min=1e-5)  
            kF = torch.sqrt(self.E_F / A)
            W = 1.0 / (2.0 * A)
            v = kF * torch.cos(self.theta_grid) * (1.0 + 2.0 * self.alpha * sigma)
            
            # Velocity cutoff mask for collision integral
            mask = (torch.abs(v) > self.v_cutoff).float()
            self.props[key] = {'v': v, 'W': W, 'mask': mask}
            
        W_sum = torch.sum(self.props['up']['W'] * self.props['up']['mask']) + \
                torch.sum(self.props['down']['W'] * self.props['down']['mask'])
        self.D_total = W_sum * self.d_theta

# ==========================================
# 2. Numerical Solver
# ==========================================
class NumericalSolver:
    """Generates dense-discretization Boltzmann reference solutions."""
    def __init__(self):
        self.Nx = PARAMS['N_x_num']
        self.Nt = PARAMS['N_theta_num']
        self.x_grid = np.linspace(0, PARAMS['L_x'], self.Nx)
        self.dx = PARAMS['L_x'] / (self.Nx - 1)
        self.d_theta = 2 * np.pi / self.Nt
        self.thetas = np.linspace(0, 2*np.pi, self.Nt, endpoint=False)
        self.cache = {} 

    def run(self, alpha, lf):
        key = (alpha, lf)
        if key in self.cache: return self.cache[key]
        
        print(f"  [Numerical] Computing dense-discretization reference for alpha={alpha}, lf/Lx={lf}...")
        
        vF_base = np.sqrt(2 * PARAMS['E_F'])
        tau = lf / vF_base
        
        pos_v, pos_W, neg_v, neg_W = [], [], [], []
        for sigma in [1, -1]:
            A = np.maximum(0.5 + alpha * sigma * np.cos(2*self.thetas), 1e-5)
            kF = np.sqrt(PARAMS['E_F'] / A)
            W = 1.0 / (2.0 * A)
            v = kF * np.cos(self.thetas) * (1.0 + 2.0 * alpha * sigma)
            
            mask_p = v > PARAMS['v_cutoff']
            pos_v.append(v[mask_p]); pos_W.append(W[mask_p])
            mask_n = v < -PARAMS['v_cutoff']
            neg_v.append(v[mask_n]); neg_W.append(W[mask_n])
            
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
                k = (1./lam_pos) * np.exp(-d/lam_pos) * W_pos
                M[i, j] = np.sum(k) * self.d_theta * self.dx / D_total
            for j in range(i+1, N):
                d = self.x_grid[j] - self.x_grid[i]
                k = (1./lam_neg) * np.exp(-d/lam_neg) * W_neg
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
            J_b = np.sum(v_pos*PARAMS['g_L']*np.exp(-x/lam_pos)*W_pos) + \
                  np.sum(v_neg*PARAMS['g_R']*np.exp(-(1-x)/lam_neg)*W_neg)
            
            J_s = 0.0
            if idx > 0:
                xp = self.x_grid[:idx]
                gp = g_bar[:idx]
                k = (1./tau)*np.exp(-(x-xp[:,None])/lam_pos)
                integ = np.trapz(k*gp[:,None], xp, axis=0)
                J_s += np.sum(integ * W_pos)
            if idx < N-1:
                xp = self.x_grid[idx:]
                gp = g_bar[idx:]
                k = (1./tau)*np.exp(-(xp[:,None]-x)/lam_neg)
                integ = np.trapz(k*gp[:,None], xp, axis=0)
                J_s -= np.sum(integ * W_neg)
            J_list.append((J_b + J_s) * self.d_theta)
            
        G = np.mean(J_list)
        self.cache[key] = (g_bar, G)
        return g_bar, G

# ==========================================
# 3. Neural representation of g_sigma(x, theta) 
# ==========================================
class DistributionNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, 2), 
            nn.Sigmoid()      
        )
        
    def forward(self, x, theta):
        N_b = x.shape[0]
        N_t = theta.shape[1]
        
        x_rep = x.repeat(1, N_t).reshape(-1, 1)
        t_rep = theta.repeat(N_b, 1).reshape(-1, 1)
        
        inp = torch.cat([x_rep, t_rep], dim=1)
        out = self.net(inp)
        
        g_up = out[:, 0].reshape(N_b, N_t)
        g_down = out[:, 1].reshape(N_b, N_t)
        return g_up, g_down

# ==========================================
# 4. Differentiable-solver training framework 
# ==========================================
class DifferentiableSolverTrainer:
    def __init__(self, alpha, lf):
        self.alpha = alpha
        self.lf = lf
        self.phys = PhysicsEngine(alpha, lf)
        self.model = DistributionNet().to(DEVICE)
        self.optimizer = optim.Adam(self.model.parameters(), lr=PARAMS['lr'])
        self.loss_history = []
        self.model_path = os.path.join(MODEL_DIR, f"model_a{alpha}_lf{lf}.pth")

    def train(self):
        if os.path.exists(self.model_path):
            print(f"  [Diff solver] Loading existing model: {self.model_path}")
            self.model.load_state_dict(torch.load(self.model_path, map_location=DEVICE))
            return 0.0

        print(f"  [Diff. solver] Initialization (alpha={self.alpha}, lf/Lx={self.lf})...")
        start_time = time.time()
        
        for epoch in range(1, PARAMS['n_epochs'] + 1):
            self.optimizer.zero_grad()
            
            # ------------------------------------------------
            # A. Boltzmann residual loss (L_BTE)
            # ------------------------------------------------
            x_col = torch.rand(PARAMS['batch_size_x'], 1, device=DEVICE) * PARAMS['L_x']
            x_col.requires_grad = True
            
            N_b = PARAMS['batch_size_x']
            N_t = self.phys.N_t
            
            x_flat = x_col.repeat(1, N_t).reshape(-1, 1)
            t_flat = self.phys.theta_grid.repeat(N_b, 1).reshape(-1, 1)
            
            out_flat = self.model.net(torch.cat([x_flat, t_flat], dim=1))
            g_u_flat, g_d_flat = out_flat[:, 0:1], out_flat[:, 1:2]
            
            dg_u_dx = torch.autograd.grad(g_u_flat, x_flat, torch.ones_like(g_u_flat), create_graph=True)[0]
            dg_d_dx = torch.autograd.grad(g_d_flat, x_flat, torch.ones_like(g_d_flat), create_graph=True)[0]
            
            g_u = g_u_flat.reshape(N_b, N_t)
            g_d = g_d_flat.reshape(N_b, N_t)
            dg_u_dx = dg_u_dx.reshape(N_b, N_t)
            dg_d_dx = dg_d_dx.reshape(N_b, N_t)
        
            i_u = torch.sum(g_u * self.phys.props['up']['W'] * self.phys.props['up']['mask'], 1, keepdim=True)
            i_d = torch.sum(g_d * self.phys.props['down']['W'] * self.phys.props['down']['mask'], 1, keepdim=True)
            g_bar = (i_u + i_d) * self.phys.d_theta / self.phys.D_total
            
            res_u = self.phys.props['up']['v'] * dg_u_dx + (g_u - g_bar) / self.phys.tau
            res_d = self.phys.props['down']['v'] * dg_d_dx + (g_d - g_bar) / self.phys.tau
            
            loss_bte = torch.mean((res_u * self.phys.props['up']['mask'])**2) + \
                       torch.mean((res_d * self.phys.props['down']['mask'])**2)
            
            # ------------------------------------------------
            # B. Current-continuity loss (L_cont)
            # ------------------------------------------------
            dJ_u_dx = torch.sum(dg_u_dx * self.phys.props['up']['v'] * self.phys.props['up']['W'] * self.phys.props['up']['mask'], 1, keepdim=True)
            dJ_d_dx = torch.sum(dg_d_dx * self.phys.props['down']['v'] * self.phys.props['down']['W'] * self.phys.props['down']['mask'], 1, keepdim=True)
            
            dJ_total_dx = (dJ_u_dx + dJ_d_dx) * self.phys.d_theta
            loss_cont = torch.mean(dJ_total_dx**2)
            
            # ------------------------------------------------
            # C. Directional contact-boundary loss (L_bc)
            # ------------------------------------------------
            x0 = torch.zeros(50, 1, device=DEVICE)
            gu0, gd0 = self.model(x0, self.phys.theta_grid)
            
            mask_Lu = (self.phys.props['up']['v'] > 0).float()
            mask_Ld = (self.phys.props['down']['v'] > 0).float()
            
            loss_L = torch.mean(((gu0 - PARAMS['g_L']) * mask_Lu)**2) + \
                     torch.mean(((gd0 - PARAMS['g_L']) * mask_Ld)**2)
            

            xL = torch.ones(50, 1, device=DEVICE) * PARAMS['L_x']
            guL, gdL = self.model(xL, self.phys.theta_grid)
            
            mask_Ru = (self.phys.props['up']['v'] < 0).float()
            mask_Rd = (self.phys.props['down']['v'] < 0).float()
            
            loss_R = torch.mean(((guL - PARAMS['g_R']) * mask_Ru)**2) + \
                     torch.mean(((gdL - PARAMS['g_R']) * mask_Rd)**2)
            
            loss = loss_bte + PARAMS['w_bc']*(loss_L + loss_R) + \
                   PARAMS['w_cont']*loss_cont         
            loss.backward()
            self.optimizer.step()
            self.loss_history.append(loss.item())
             
            if epoch % 200 == 0:
                print(f"    Epoch {epoch}/{PARAMS['n_epochs']} | Total: {loss.item():.2e} | BTE: {loss_bte.item():.2e} | bc: {(loss_L+loss_R).item():.2e}  | cont(diag): {loss_cont.item():.2e}")
                
        # Save Model
        torch.save(self.model.state_dict(), self.model_path)
        training_time = time.time()-start_time
        print(f"  Training Time: {training_time:.1f}s")
        
        # Save Loss Plot
        plt.figure()
        plt.semilogy(self.loss_history)
        plt.title(f"Loss History (a={self.alpha}, lf={self.lf})")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.savefig(os.path.join(FIG_DIR, f"Loss_a{self.alpha}_lf{self.lf}.png"))
        plt.close()
        
        return training_time

    def predict(self, x_arr):
        self.model.eval()
        x_t = torch.tensor(x_arr, dtype=torch.float32, device=DEVICE).reshape(-1, 1)
        with torch.no_grad():
            g_u, g_d = self.model(x_t, self.phys.theta_grid)
            
            iu = torch.sum(g_u * self.phys.props['up']['W'] * self.phys.props['up']['mask'], 1, keepdim=True)
            id = torch.sum(g_d * self.phys.props['down']['W'] * self.phys.props['down']['mask'], 1, keepdim=True)
            g_bar = (iu + id) * self.phys.d_theta / self.phys.D_total
            
            ju = torch.sum(g_u * self.phys.props['up']['v'] * self.phys.props['up']['W'] * self.phys.props['up']['mask'], 1)
            jd = torch.sum(g_d * self.phys.props['down']['v'] * self.phys.props['down']['W'] * self.phys.props['down']['mask'], 1)
            J = (ju + jd) * self.phys.d_theta
            
            return g_bar.cpu().numpy().flatten(), J.cpu().numpy().flatten(), g_u.cpu().numpy(), g_d.cpu().numpy()

# ==========================================
# 5. main
# ==========================================
def main():
    setup_seed(42)
    solver_num = NumericalSolver()
    
    configs = [
        (0.0, 0.2), (0.0, 1.0), (0.0, 5.0), 
        (0.4, 0.2), (0.4, 1.0), (0.4, 5.0)  
    ]
    models = {} 
    time_stats = {} 
    
    print("="*60)
    print(">>> Step 1: Training / Loading differentiable-solver models")
    print("="*60)
    for alpha, lf in configs:
        trainer = DifferentiableSolverTrainer(alpha, lf)
        diff_time = trainer.train()
        models[(alpha, lf)] = trainer
        
        t_start = time.time()
        solver_num.run(alpha, lf) 
        num_time = time.time() - t_start
        
        time_stats[(alpha, lf)] = (num_time, diff_time)

    print("\n" + "="*60)
    print(">>> Step 2: Evaluation and visualization")
    print("="*60)
    x_eval = solver_num.x_grid
    
    # ------------------------------------------------
    # [Optional diagnostic] Current-continuity verification
    # ------------------------------------------------
    if PARAMS['save_current_diagnostic']:
        print("[Diagnostic] Checking current-continuity behavior...")
        trainer = models[(0.4, 1.0)]
        _, J_diff , _, _ = trainer.predict(x_eval)
        G_diff = np.mean(J_diff)
        _, G_num = solver_num.run(0.4, 1.0)

        plt.figure(figsize=(8, 5))
        plt.plot(x_eval, J_diff, 'b-', linewidth=2, label=r"Diff. solver $j_x(x)$")
        plt.title(f"Current-density diagnostic (alpha=0.4, lf/Lx=1.0) | "
                  f"G_diff={G_diff:.4f}\n"
                  f"Err w.r.t. Num: {abs(G_diff-G_num)/G_num*100:.2f}%")
        plt.xlabel(r"$x$")
        plt.ylabel(r"Current Density $j_x(x)$")
        plt.legend()
        plt.ylim(G_diff * 0.8, G_diff * 1.2)
        plt.savefig(os.path.join(FIG_DIR, "current_density.png"), bbox_inches='tight', dpi=600)
        plt.close()

    # ------------------------------------------------
    # 2x3 comparison of local electrochemical-potential profiles
    # ------------------------------------------------
    print("\n[Plotting & Exporting] Local electrochemical-potential profiles...")
    fig, axes = plt.subplots(2, 3, figsize=(6.75, 4.5), sharex=True, sharey=True)

    alpha_list = [0.0, 0.4]
    lf_list = [0.2, 1.0, 5.0]
    subplot_labels = ['(a)', '(b)', '(c)', '(d)', '(e)', '(f)']

    dict_num = {}
    dict_diff = {}

    for i, alpha in enumerate(alpha_list):
        for j, lf in enumerate(lf_list):
            ax = axes[i, j]
            g_num, _ = solver_num.run(alpha, lf)
            g_diff, _, _, _ = models[(alpha, lf)].predict(x_eval)

            g_num_flat = np.array(g_num).flatten()
            g_diff_flat = np.array(g_diff).flatten()

            if 'x' not in dict_num:
                dict_num['x'] = np.linspace(0, PARAMS['L_x'], len(g_num_flat))
            if 'x' not in dict_diff:
                dict_diff['x'] = np.linspace(0, PARAMS['L_x'], len(g_diff_flat))

            tag = f"a{alpha}_lf{lf}"
            dict_num[f"Num_{tag}"] = g_num_flat
            dict_diff[f"Diff_{tag}"] = g_diff_flat

            ax.plot(dict_num['x'], g_num_flat, color='#4a7dba', linestyle='-', label='Num')
            ax.plot(dict_diff['x'], g_diff_flat, color='#d93026', linestyle='--', label='Diff')

            ax.tick_params(top=True, right=True)

            label_idx = i * 3 + j
            ax.text(0, 1.02, subplot_labels[label_idx], transform=ax.transAxes,
                    fontsize=6, fontweight='normal', va='bottom', ha='right')

            param_text = r"$\alpha={}$, $l_f/L_x={}$".format(alpha, lf)
            ax.text(0.95, 0.95, param_text, transform=ax.transAxes,
                    fontsize=6, va='top', ha='right',
                    bbox=dict(facecolor='white', edgecolor='none', alpha=0.7, pad=1))

            ax.set_ylim(-0.05, 1.05)
            ax.set_xlim(-0.04, 1.04)
            if j == 0: ax.set_ylabel(r"$\bar{g}(x)$")
            if i == 1: ax.set_xlabel(r"$x / L_x$")
            if i == 0 and j == 0: ax.legend(loc='lower left', frameon=False)

    plt.subplots_adjust(wspace=0.1, hspace=0.1)
    plt.savefig(os.path.join(FIG_DIR, "local_electrochemical_potential_profile.png"), bbox_inches='tight', dpi=600)
    plt.close()

    pd.DataFrame(dict_num).to_csv(os.path.join(DATA_DIR, "forward_gbar_Num.csv"), index=False)
    pd.DataFrame(dict_diff).to_csv(os.path.join(DATA_DIR, "forward_gbar_Diff.csv"), index=False)
    print(">>> Forward g_bar data successfully saved to: forward_gbar_Num.csv and forward_gbar_Diff.csv")

    # ------------------------------------------------
    # Spin-resolved nonequilibrium phase-space distributions
    # ------------------------------------------------
    print("\n[Plotting & Exporting] Spin-resolved nonequilibrium phase-space distributions...")
    from matplotlib.colors import LinearSegmentedColormap
    
    trainer = models[(0.4, 1.0)]
    _, _, gu, gd = trainer.predict(x_eval) 
    
    Nx = len(dict_diff['x'])  
    gu_matrix = gu.reshape(Nx, -1).T
    gd_matrix = gd.reshape(Nx, -1).T
    
    np.savetxt(os.path.join(DATA_DIR, "forward_heatmap_up.csv"), gu_matrix, delimiter=",")
    np.savetxt(os.path.join(DATA_DIR, "forward_heatmap_down.csv"), gd_matrix, delimiter=",")
    print(">>> Heatmap data saved to: forward_heatmap_up.csv and forward_heatmap_down.csv")

    custom_cmap = LinearSegmentedColormap.from_list("custom_theme",
        ['#4a7dba', '#8fc7de', '#ffd680', '#fa874f', '#d93026'])

    vmin_global = min(gu_matrix.min(), gd_matrix.min())
    vmax_global = max(gu_matrix.max(), gd_matrix.max())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.75, 3.0), sharey=True)

    im1 = ax1.imshow(gu_matrix, aspect='auto', origin='lower', extent=[0, 1, 0, 2*np.pi],
                     cmap=custom_cmap, vmin=vmin_global, vmax=vmax_global)
    im2 = ax2.imshow(gd_matrix, aspect='auto', origin='lower', extent=[0, 1, 0, 2*np.pi],
                     cmap=custom_cmap, vmin=vmin_global, vmax=vmax_global)

    text_box_style = dict(facecolor='black', edgecolor='none', alpha=0.3, pad=1.5)
    ax1.text(0.05, 0.95, r"Spin Up $\uparrow$", transform=ax1.transAxes,
             color='white', va='top', ha='left', bbox=text_box_style)
    ax2.text(0.05, 0.95, r"Spin Down $\downarrow$", transform=ax2.transAxes,
             color='white', va='top', ha='left', bbox=text_box_style)

    for ax in [ax1, ax2]:
        ax.tick_params(top=True, right=True)
        ax.set_xlabel(r"$x / L_x$")

    ax1.set_ylabel(r"$\theta$ (rad)")
    ax1.set_yticks([0, np.pi, 2*np.pi])
    ax1.set_yticklabels(['0', r'$\pi$', r'$2\pi$'])

    ax1.text(-0.1, 1.05, "(a)", transform=ax1.transAxes, fontsize=6, fontweight='normal', va='bottom', ha='right')
    ax2.text(-0.05, 1.05, "(b)", transform=ax2.transAxes, fontsize=6, fontweight='normal', va='bottom', ha='right')

    cbar = fig.colorbar(im2, ax=[ax1, ax2], fraction=0.03, pad=0.05, shrink=0.9)
    cbar.set_label(r"$g_{\uparrow, \downarrow}(x, \theta)$", fontsize=6)
    cbar.ax.tick_params(labelsize=6, direction='in')

    plt.subplots_adjust(left=0.1, right=0.85, wspace=0.1)
    plt.savefig(os.path.join(FIG_DIR, "microscopic_phase-space_heatmaps.png"), bbox_inches='tight', dpi=600)
    plt.close()

    print("\n" + "="*75)
    print(">>> [Accuracy Table] Relative Error Comparison: G_Num vs G_Diff")
    print("="*75)
    
    alpha_list = [0.0, 0.4]
    lf_list = [0.2, 1.0, 5.0]
    
    for alpha in alpha_list:
        print(f"\n▶ alpha = {alpha} (d-wave altermagnetic coupling)")
        print(f"{'lf/Lx':<12} | {'G_Num ':<15} | {'G_Diff ':<15} | {'Relative Error':<15}")
        print("-" * 65)
        
        for lf in lf_list:
            _, G_num = solver_num.run(alpha, lf)

            trainer = models[(alpha, lf)]
            _, J_diff, _, _ = trainer.predict(x_eval)
            G_diff = np.mean(J_diff)
            
            error = abs(G_num - G_diff) / G_num * 100

            print(f"{lf:<12.1f} | {G_num:<15.6f} | {G_diff:<15.6f} | {error:.3f} %")
            
    print("-" * 65 + "\n")

    print("\n" + "="*75)
    print(">>> [Time Statistics] Computational cost comparison")
    print("="*75)
    print(f"{'Case (Alpha, lf/Lx)':<20} | {'Numerical Time (s)':<20} | {'Diff Time (s)':<15} | {'Speedup (Num/Diff)':<20}")
    print("-" * 75)
    
    for (alpha, lf), (t_num, t_diff) in time_stats.items():
        if t_diff > 0:
            ratio = f"{t_num / t_diff:.4f}x"
        else:
            ratio = "N/A (Loaded)"
        
        print(f"({alpha}, {lf}){'':<8} | {t_num:<20.4f} | {t_diff:<15.4f} | {ratio:<20}")
    print("-" * 75)
    
    print(f"\nAll Done! Results saved in:\n  Models: {MODEL_DIR}\n  Data:   {DATA_DIR}\n  Figures:{FIG_DIR}")

if __name__ == "__main__":
    start_all = time.time()
    main()
    print(f"Total Execution Time: {time.time()-start_all:.1f}s")