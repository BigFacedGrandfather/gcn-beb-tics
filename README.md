# GCN-BEB-TICS

**Graph neural network surrogate for Binary-Encounter-Bethe (BEB) total ionization cross
sections (TICS) of small molecules.**

Given a molecular structure (an `.xyz` file with elements H, C, N, O, F), this model
predicts the full BEB-level TICS curve — 40 points on a log-spaced incident-electron-energy
grid from 10 to 10,000 eV — in a single forward pass, without any quantum-chemical
calculation.

This repository accompanies the paper:

> *Data-Driven Prediction of Total Ionization Cross Sections for Small Molecules Using
> Graph Neural Networks*, Plasma Sources Science and Technology (under review).

<!-- After creating a Zenodo release, paste the DOI badge here, e.g.:
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.XXXXXXX.svg)](https://doi.org/10.5281/zenodo.XXXXXXX)
-->

## Contents

```
predict.py              Standalone inference: xyz -> 40-point TICS curve
model/                  GNN model definitions (PyTorch Geometric)
checkpoints/
  qtp00_SAGEConv_distance.pth        best model for the CAM-QTP(0,0) reference
  hf_ResGatedGraphConv_distance.pth  best model for the Hartree-Fock reference
examples/               Example input structures (CF4, C2F6)
requirements.txt
```

## Installation

```bash
pip install -r requirements.txt
```
Requires Python 3.8+ with PyTorch and PyTorch Geometric. A GPU is optional (CPU works).

## Usage

```bash
# Predict with the QTP00 model (SAGEConv-Distance) and print the curve:
python predict.py examples/CF4.xyz --model qtp00

# Predict with the HF model (ResGatedGraphConv-Distance), save CSV, and plot:
python predict.py examples/C2F6.xyz --model hf --out cf4.csv --plot
```

Output columns: `energy_eV`, `TICS_1e-16_cm2` (cross section in units of 10⁻¹⁶ cm²).

From Python:

```python
from predict import predict, ENERGY_GRID
tics = predict("examples/CF4.xyz", model_key="qtp00")   # numpy array, shape (40,)
```

## Models

Two reference levels are provided (the BEB inputs B, U were computed at each level):

| key     | architecture                | reference          | test RMSE* |
|---------|-----------------------------|--------------------|-----------|
| `qtp00` | SAGEConv + Distance         | CAM-QTP(0,0)       | 0.0476    |
| `hf`    | ResGatedGraphConv + Distance| Hartree-Fock       | 0.0456    |

\*Per-molecule curve RMSE on the held-out test set, in units of 10⁻¹⁶ cm².

## Scope and limitations

- **Elements**: H, C, N, O, F only (the model was trained on QM9-derived small molecules).
- **Single ionization**: the BEB targets describe single (total) electron-impact ionization;
  multiple ionization is not modeled.
- Inputs outside the training distribution (other elements, much larger molecules) are not
  supported and will give unreliable predictions.

## Data

The model was trained on a QM9-derived dataset of 133,858 molecules with BEB-level TICS
computed at the HF and CAM-QTP(0,0) levels. The processed training data are available from
the corresponding author on reasonable request.

## Citation

If you use this code or the models, please cite the paper above (full reference and DOI to
be added upon publication) and this archived release (Zenodo DOI).

## License

Released under the MIT License (see `LICENSE`).
