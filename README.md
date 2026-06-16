# Boltzmann-constrained extraction of spin splitting and momentum relaxation in d-wave altermagnets

**Y. X. Gao, Z. W. Fan, Q. S. Yao, Y. D. Ji, H. Geng**

---

This repository contains the accompanying implementation for the manuscript "Boltzmann-constrained extraction of spin splitting and momentum relaxation in d-wave altermagnets". It provides differentiable Boltzmann-solver implementations for forward transport simulation, single-parameter extraction of the altermagnetic coupling, and joint microscopic parameter inversion in d-wave altermagnets. The physical constraints are formulated from the linearized Boltzmann transport equation, directional contact-boundary conditions, local particle conservation, conductance observations, and current-continuity constraints.

## Repository Structure

```
Boltzmann-Constrained-Altermagnet-Transport/
├── forward_simulation/            # Forward differentiable Boltzmann-solver benchmark
│   ├── forward_bte.py
│   ├── saved_models/              
│   ├── results_data/              
│   └── figures/                   
├── inverse_alpha/                 # Single-parameter alpha inversion
│   ├── inverse_alpha.py           
│   ├── noise/
│   │   └── noise.py               # Standalone noise-robustness test
│   ├── sensitivity/
│   │   └── sensitivity.py         # Standalone data-volume sensitivity test
│   ├── wcont=0/                   # Ablation without the current-continuity loss
│   ├── wcont=0_5/                 # Baseline with the current-continuity loss
│   ├── generalize_005/            # Generalization to target alpha = 0.05
│   ├── generalize_02/             # Generalization to target alpha = 0.2
│   └── generalize_03/             # Generalization to target alpha = 0.3
├── inverse_alpha_tau0/            # Joint alpha + tau0 inversion
│   ├── joint_inversion.py         # Baseline two-parameter inversion
│   └── noise_1%/
│       └── noise_1_percent.py     # Two-parameter inversion under 1% conductance noise
├── requirements.txt               # Python dependencies
├── environment.yml                # Conda environment specification
└── README.md
```

---

## Requirements

- Python 3.10+
- PyTorch ≥ 2.0
- NumPy, SciPy, Matplotlib, Pandas

### Quick Install

```bash
pip install -r requirements.txt
```

### Conda (recommended for reproducibility)

```bash
conda env create -f environment.yml
conda activate altermagnetism-transport
```

---

## Usage

### 1. Forward differentiable Boltzmann-solver benchmark

Run the forward differentiable Boltzmann-solver benchmark and compare the local electrochemical-potential profiles with the dense-discretization Boltzmann reference solutions.

```bash
cd forward_simulation
python forward_bte.py
```

The generated CSV files and figures are saved in:

```text
results_data/
figures/
```

---

### 2. Single-parameter inversion of alpha

Run the Boltzmann-constrained inverse calculation for extracting the altermagnetic coupling alpha from sparse Fermi-level-dependent conductance observations.

**Baseline and generalization experiments** are controlled by the  `EXPERIMENT` variable in `inverse_alpha.py`:

```python
EXPERIMENT = 'wcont=0.5'        # Baseline inversion with current-continuity loss
EXPERIMENT = 'wcont=0'          # Ablation without current-continuity loss
EXPERIMENT = 'generalize_005'   # Generalization to target alpha = 0.05
EXPERIMENT = 'generalize_02'    # Generalization to target alpha = 0.2
EXPERIMENT = 'generalize_03'    # Generalization to target alpha = 0.3
```

Then run:

```bash
cd inverse_alpha
python inverse_alpha.py
```


**Noise robustness and data-volume sensitivity** are provided as standalone scripts:

```bash
cd inverse_alpha/noise
python noise.py

cd inverse_alpha/sensitivity
python sensitivity.py
```

If the corresponding checkpoint is available in `saved_models/`, the scripts load the saved model and regenerate the results and figures. If no compatible checkpoint is found, the scripts perform full training and save the generated outputs in `results_data/` and `figures/`.

---

### 3. Joint inversion of alpha and tau0

Run the Boltzmann-constrained two-parameter inverse calculation for simultaneously extracting the altermagnetic coupling alpha and the relaxation time tau0.

**Baseline two-parameter inversion:**

```bash
cd inverse_alpha_tau0
python joint_inversion.py
```

**Two-parameter inversion under 1% conductance noise:**

```bash
cd inverse_alpha_tau0/noise_1%
python noise_1_percent.py
```

If a compatible checkpoint is available in `saved_models/`, the script loads the saved model and regenerates the figures. If no checkpoint is found, the script performs full training and saves the trained model in `saved_models/`. Generated data and figures are saved in `results_data/` and `figures/`.

---

## Citation

If you use this code or find it helpful for your research, please cite the corresponding manuscript:

**"Boltzmann-constrained extraction of spin splitting and momentum relaxation in d-wave altermagnets"**

Citation information will be updated after submission or publication.