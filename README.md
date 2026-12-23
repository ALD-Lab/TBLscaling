# Unified Scaling Laws for Turbulent Boundary Layers

Explore [model evaluation results for over 400 cases and subcases](https://www.ald-lab.com/blog/unified-scaling-turbulent-boundary-layers) on the ALD Lab blog. The interactive plots compare predicted mean velocity profiles and wall shear stress with data from experiments and simulations.

**Gonzalo Arranz** (Caltech) and **Adrián Lozano-Durán** (Caltech and MIT)  
[Unified scaling laws for turbulent boundary layers across flow regimes](https://doi.org/10.1103/xkjx-m38x) · *Physical Review Letters* · [arXiv preprint](https://arxiv.org/abs/2604.09947)

The code uses information theory to identify which dimensionless groups best predict the mean flow in turbulent boundary layers. A separate example shows how to train a Kolmogorov–Arnold network (KAN) to predict mean wall shear stress.

> Pretrained models for the mean velocity profile and wall shear stress are **coming soon**.

## Scaling laws

Three dimensionless groups describe the mean velocity profile, and two describe the mean wall shear stress. The study covers favorable, zero, and adverse pressure gradients, including flows that separate and reattach.

All inputs come from the same streamwise station $x$. The displacement thickness $\delta_{\ast}$ and momentum thickness $\theta$ carry information about the upstream flow.

### Mean velocity profile

The model predicts $U/U_e$ from three dimensionless inputs.

```math
\Pi_1^U = \frac{y^{2/9}\theta^{7/9}}{\delta_{\ast}}, \qquad
\Pi_2^U = \frac{y\,\delta_{\ast}^{2/3}\nu^{1/8}}{U_e^{1/8}\delta^{9/8}\theta^{2/3}}, \qquad
\Pi_3^U = \frac{\theta^{4/5}\nu^{1/5}}{U_e^{1/5}\delta_{\ast}}
```

Here $U$ is the mean streamwise velocity at distance $y$ from the wall, $U_e$ is the edge velocity, $\delta$ is the boundary-layer thickness, and $\nu$ is the kinematic viscosity. At a given station, only the first two groups vary with $y$.

### Mean wall shear stress

In the paper, we obtain the mean wall shear stress from the slope of the predicted velocity profile at the wall.

```math
\tau_w = \rho \nu \left.\frac{\partial U}{\partial y}\right|_{y=0}
```

We express the resulting prediction for $\tau_w/(\rho U_e^2)$ in terms of two dimensionless inputs.

```math
\Pi_1^\tau = \frac{\theta^{3/4}\nu^{1/4}}{U_e^{1/4}\delta_{\ast}}, \qquad
\Pi_2^\tau = \gamma_P \frac{\delta_{\ast}^{11/18}\nu^{4/9}|d\tilde{P}_e|^{5/18}}{U_e\,\theta^{7/9}}
```

Here $\rho$ is the fluid density and $d\tilde{P}_e = (1/\rho)\mathrm{d}P_e/\mathrm{d}x$ is the pressure gradient at the boundary-layer edge divided by density. The factor $\gamma_P$ preserves the sign of the pressure gradient. When the gradient is zero, $\gamma_P = 1$ and $\Pi_2^\tau = 0$.

## Repository contents

| File or directory | Purpose |
| --- | --- |
| [`IT_PI/`](IT_PI/) | Serial and parallel implementations of the information-theoretic Buckingham Π method (IT-Π). |
| [`ITPI_tau.py`](ITPI_tau.py) | Load simulation data and identify dimensionless groups for mean wall shear stress. |
| [`ITPI_U_stations.py`](ITPI_U_stations.py) | Sample complete stations for mean velocity analysis. This example is incomplete. |
| [`train_tau_kan.py`](train_tau_kan.py) | Train or load a KAN that predicts mean wall shear stress directly. |
| [`torchNNs.py`](torchNNs.py) | PyTorch implementations of multilayer perceptrons and KANs, with training routines. |

## Setup

Use Python 3.10 or later. Run all commands from the repository root.

```bash
python -m pip install numpy scipy h5py torch scikit-learn matplotlib cma
```

The repository includes `IT_PI/`. For details of the method, see [Yuan and Lozano-Durán (2025)](https://doi.org/10.1038/s41467-025-64425-8).

## Simulation data

Download the HDF5 files from [TBLscaling Simulation Data v1.0](https://github.com/ALD-Lab/TBLscaling/releases/tag/data-v1.0) using the links below. Place them in the repository root and run the scripts from that directory. Group discovery uses all four files. The wall shear training example uses only `BLramp.h5` and `BLsb.h5`.

| Download | Flow cases | HDF5 groups |
| --- | --- | --- |
| [`BLramp.h5`](https://github.com/ALD-Lab/TBLscaling/releases/download/data-v1.0/BLramp.h5) | Ramp flows | `Re{Re}_alp{α}` with `Re` = 300 or 670 and `α` = −4, −3, −2, −1, 5, 10, 15, or 20 |
| [`BLsb.h5`](https://github.com/ALD-Lab/TBLscaling/releases/download/data-v1.0/BLsb.h5) | Separation bubbles | `v0.28_s65.0`, `v0.30_s65.0`, `v0.40_s45.0` |
| [`Coleman.h5`](https://github.com/ALD-Lab/TBLscaling/releases/download/data-v1.0/Coleman.h5) | Coleman et al., direct numerical simulations | `18B`, `18C`, `21E` |
| [`Bobke.h5`](https://github.com/ALD-Lab/TBLscaling/releases/download/data-v1.0/Bobke.h5) | [Bobke et al., large-eddy simulations](https://www.mech.kth.se/~rvinuesa/APGData/) | `b1n`, `b2n`, `m13n`, `m16n`, `m18n` |

### HDF5 fields

The wall shear scripts read the following fields from each group.

| Field | Meaning |
| --- | --- |
| `Ue`, `delta` | Edge velocity and boundary-layer thickness |
| `d1`, `d2` | Displacement thickness and momentum thickness |
| `nu` | Kinematic viscosity, stored as a scalar |
| `dPe` | Edge pressure gradient divided by density |
| `M`, `dPw` | Momentum integral and wall pressure gradient |
| `tauw` | Mean wall shear stress divided by density, $\tau_w/\rho$ |

The velocity example also uses `y` (wall-normal coordinate), `Ve` (wall-normal edge velocity), and `Um` and `Vm` (mean streamwise and wall-normal velocity fields). Its single-station helper reads `x` (streamwise coordinate).

## Examples

### Identify the wall shear groups

```bash
python ITPI_tau.py
```

The script randomly samples 8,000 points across the four databases. It uses IT-Π to find two groups from `Ue`, `d1`, `d2`, `nu`, and `dPe`, then prints the normalized exponents in that order. The default parallel search uses eight workers. Adjust `n_jobs` to change this setting.

### Train a wall shear model

This example trains a KAN to predict $\tau_w/(\rho U_e^2)$ directly from $\Pi_1^\tau$ and $\Pi_2^\tau$ using the simulated wall shear as the target. The script specifies the exponents in the array `e`, so you can run it independently of the discovery step.

Before training, check the `device` argument in `train_tau_kan.py`. The default is `'mps'` for supported Macs. Use `'cuda'` for a CUDA-enabled GPU or `'cpu'` for a CPU.

```bash
python train_tau_kan.py
```

The script randomly splits individual samples into approximately 64% for training, 16% for validation, and 20% for testing. Samples from the same flow case can appear in multiple sets.

- With `trainflag = True`, the script trains a KAN with two hidden layers of two units each for 1,000 epochs. The network uses cubic B-splines with `num_knots = 3`. The script saves the weights to `tau_kan_model_test.nndict`, overwriting any existing file of that name.
- With `trainflag = False`, the script loads those local weights. It still reads the data and draws a new random split.

The script creates a contour plot of the model response and a comparison of predicted and reference values. To display the figures when running from a terminal, add `plt.show()` at the end of the script.

### Mean velocity example

`ITPI_U_stations.py` is designed to sample 500 streamwise stations and select all points with $y < \delta$ at each station. The example cannot run as distributed. It imports `ITPI_gen`, which is missing from the repository, and expects a `Vm` field that is absent from all three groups in the archived `BLsb.h5` file.

## Module reference

| Module | Data container | Loaders for ramp, separation bubble, Coleman, and Bobke cases |
| --- | --- | --- |
| `ITPI_tau.py` | `pgdata` | `tauRamp`, `tauSB`, `tauColeman`, `tauBobke` |
| `ITPI_U_stations.py` | `pgdataU_stations` | `uRamp`, `uSB`, `uColeman`, `uBobke` |

## Citation

Please cite the [scaling laws paper](https://arxiv.org/abs/2604.09947) and the [IT-Π method](https://www.nature.com/articles/s41467-025-64425-8) if you use this work.

```bibtex
@misc{arranz2026unified,
  title         = {Unified scaling laws for turbulent boundary layers across flow regimes},
  author        = {Arranz, Gonzalo and Lozano-Dur\'{a}n, Adri\'{a}n},
  year          = {2026},
  note          = {Accepted for publication in Physical Review Letters},
  doi           = {10.1103/xkjx-m38x},
  eprint        = {2604.09947},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2604.09947}
}

@article{yuan2025dimensionless,
  title   = {Dimensionless learning based on information},
  author  = {Yuan, Yuan and Lozano-Dur\'{a}n, Adri\'{a}n},
  journal = {Nature Communications},
  volume  = {16},
  pages   = {9171},
  year    = {2025},
  doi     = {10.1038/s41467-025-64425-8}
}
```
