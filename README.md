# Unified Scaling Laws for Turbulent Boundary Layers

Code accompanying the paper:

> **Unified scaling laws for turbulent boundary layers across flow regimes**  
> Gonzalo Arranz and Adrián Lozano-Durán  
> California Institute of Technology

This repository provides tools to (1) discover optimal dimensionless groups for turbulent boundary layer (TBL) quantities using the information-theoretic formulation of the Buckingham-Π theorem, and (2) train Kolmogorov–Arnold Network (KAN) surrogate models on the identified dimensionless groups.

> Pretrained models for the mean velocity profile and wall shear stress are **coming soon**.

---

## Overview

Wall-bounded turbulent flows under pressure gradients (favorable, adverse, and separated/reattaching) are challenging to describe with a unified scaling. This work uses information-theoretic Π-discovery (`IT_PI`) to identify — without assuming any functional form — the dimensionless groups that maximize predictive power for:

- **Mean wall shear stress** $\tau_w$: two groups ($\Pi_1^\tau$, $\Pi_2^\tau$) suffice.
- **Mean velocity profile** $U/U_e$: three groups ($\Pi_1^U$, $\Pi_2^U$, $\Pi_3^U$) are required.

The discovered groups depend only on streamwise-local quantities ($U_e$, $\delta$, $\delta^*$, $\theta$, $\nu$, $\widetilde{dP}_e$), yet implicitly encode upstream history effects.

### Discovered Scaling Laws

**Wall shear stress** — dimensionless output $\Pi_o^\tau = \tau_w / \rho U_e^2$:

$$
\Pi_1^\tau = \frac{\theta^{3/4}\,\nu^{1/4}}{U_e^{1/4}\,\delta^*}, \qquad
\Pi_2^\tau = \gamma_P \frac{\delta^{*\,11/18}\,\nu^{4/9}\,|\widetilde{dP}_e|^{5/18}}{U_e\,\theta^{7/9}}
$$

**Mean velocity profile** — dimensionless output $\Pi_o^U = U/U_e$:

$$
\Pi_1^U = \frac{y^{2/9}\,\theta^{7/9}}{\delta^*}, \qquad
\Pi_2^U = \frac{y\,\delta^{*\,2/3}\,\nu^{1/8}}{U_e^{1/8}\,\delta^{9/8}\,\theta^{2/3}}, \qquad
\Pi_3^U = \frac{\theta^{4/5}\,\nu^{1/5}}{U_e^{1/5}\,\delta^*}
$$

where $\gamma_P = \text{sign}(\widetilde{dP}_e)$ preserves the pressure-gradient direction, and $\widetilde{dP}_e = (1/\rho)\,dP_e/dx$.

---

## Repository Structure

```
.
├── ITPI_tau.py          # IT-Π discovery for wall shear stress (τ_w)
├── ITPI_U.py            # IT-Π discovery for mean velocity profiles
├── ITPI_U_stations.py   # Station-based variant of IT-Π for velocity profiles
├── torchNNs.py          # Neural network architectures (MLP, KAN)
├── train_tau_kan.py     # Train KAN model for τ_w prediction
├── IT_PI/               # Information-theoretic Π-theorem library (dependency)
└── *.h5                 # HDF5 simulation databases (not included; see Data)
```

---

## Dependencies

```
numpy
scipy
h5py
torch
scikit-learn
matplotlib
```

The `IT_PI` package (information-theoretic Buckingham-Π implementation) is also required. See [Yuan & Lozano-Durán, *Nat. Commun.* 16, 9171 (2025)](https://doi.org/10.1038/s41467-025-64270-z).

---

## Data

The code expects HDF5 databases in the working directory. They can be accessed
from:
[https://caltech.box.com/s/yj3mbypzw25pevoc3ia85p6oazk1oiuc](https://caltech.box.com/s/yj3mbypzw25pevoc3ia85p6oazk1oiuc)

| File | Contents |
|---|---|
| `BLramp.h5` | Ramp cases — `Re{Re}_alp{α}` groups, `α ∈ {-4,-3,-2,-1,5,10,15,20}`, `Re ∈ {300, 670}` |
| `BLsb.h5` | Separation bubble cases — `v{v:.2f}_s{s:.1f}` groups |
| `Coleman.h5` | Coleman et al. DNS cases — `18B`, `18C`, `21E` |
| `Bobke.h5` | Bobke et al. DNS cases — `b1n`, `b2n`, `m13n`, `m16n`, `m18n` |

Each group must contain the following datasets:

| Dataset | Description |
|---|---|
| `Ue` | Edge velocity (streamwise array) |
| `delta` | Boundary-layer thickness δ |
| `d1` | Displacement thickness δ* |
| `d2` | Momentum thickness θ |
| `nu` | Kinematic viscosity (scalar) |
| `dPe` | Specific pressure gradient $(1/\rho) dP_e/dx$ |
| `M` | Momentum integral (Gungor convention) |
| `dPw` | Wall pressure gradient |
| `tauw` | Wall shear stress τ_w |
| `Um` | Mean streamwise velocity field (Ny × Nx) |
| `y` | Wall-normal coordinate array |

---

## Usage

### 1. Discovering dimensionless groups for `τ_w`

```bash
python ITPI_tau.py
```

This loads all databases, samples `Ntrain = 8000` points, computes the null-space basis for the chosen variable set, and runs the IT-Π parallel optimizer. The output is the matrix of optimal exponents for the selected variables.

**Key parameters** (edit at the bottom of `ITPI_tau.py`):

```python
Vars  = ['Ue', 'd1', 'd2', 'nu', 'dPe']   # input variables
nin   = 2                                    # number of dimensionless groups
```

### 2. Discovering dimensionless groups for `U`

```bash
python ITPI_U.py
```

Loops over `num_input ∈ {1, 2, 3}` and saves `.npz` result files per iteration. Results are written to `<datapath>/npzs/`.

```bash
python ITPI_U_stations.py
```

Alternative version that samples whole x-stations (rather than individual points) to avoid spatial correlation bias. Use `Nstations` to control the sample size.

### 3. Training the KAN model for `τ_w`

```bash
python train_tau_kan.py
```

This:
1. Computes Π inputs from the discovered exponent matrix `e`.
2. Splits data 80/20 into train and test sets.
3. Trains a KAN with 2 hidden layers (2 neurons each, cubic B-splines, 3 knots).
4. Saves the model to `tau_kan_model_test.nndict`.
5. Plots (a) the model surface over $(\Pi^\tau_1, \Pi^\tau_2)$ and (b) a scatter/KDE comparison of predicted vs. actual $\Pi^\tau_o$.

**Toggle training vs. loading** with the `trainflag` variable:

```python
trainflag = True   # train from scratch
trainflag = False  # load saved model
```

**Device selection**: change `device='mps'` to `'cuda'` or `'cpu'` as appropriate.

---

## Module Reference

### `ITPI_tau.py`

| Class | Description |
|---|---|
| `pgdata` | Container for multi-case TBL data. Handles appending, variable selection, and basis matrix computation. |
| `tauRamp` | Loads ramp cases from `BLramp.h5`. |
| `tauSB` | Loads separation-bubble cases from `BLsb.h5`. |
| `tauColeman` | Loads Coleman DNS cases from `Coleman.h5`. |
| `tauBobke` | Loads Bobke DNS cases from `Bobke.h5`. |

### `ITPI_U_stations.py`

| Class | Description |
|---|---|
| `pgdataU_stations` | Extends `pgdata` with per-station indexing for spatially aware sampling. |
| `uRamp` / `uSB` / `uColeman` / `uBobke` | Dataset loaders that build `(X, station_ids)` arrays. |

---

## Citation

If you use this code, please cite:

```bibtex
@article{arranz2026unified,
  title   = {Unified scaling laws for turbulent boundary layers across flow regimes},
  author  = {Arranz, Gonzalo and Lozano-Dur\'{a}n, Adri\'{a}n},
}
```

and the IT-Π methodology:

```bibtex
@article{yuan2025dimensionless,
  title   = {Dimensionless learning based on information},
  author  = {Yuan, Y. and Lozano-Dur\'{a}n, A.},
  journal = {Nature Communications},
  volume  = {16},
  pages   = {9171},
  year    = {2025},
}
```

---

