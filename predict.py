#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
predict.py — Predict the BEB total ionization cross section (TICS) curve of a molecule
directly from its 3D structure, using a trained GNN surrogate.

Input : an XYZ file (element symbols + 3D coordinates), elements limited to H, C, N, O, F.
Output: a 40-point TICS curve sampled on a log-spaced incident-electron-energy grid
        (10 - 10,000 eV), in units of 1e-16 cm^2.

The graph is built exactly as in training: element one-hot node features and bonds defined
by Cordero covalent radii (+ uncertainty). No HDF5 / dataset files are required.

Usage
-----
    python predict.py examples/CF4.xyz --model qtp00          # SAGEConv-Distance (QTP00)
    python predict.py examples/C2F6.xyz --model hf --plot      # ResGatedGraphConv-Distance (HF)

Models
------
    qtp00 : checkpoints/qtp00_SAGEConv_distance.pth        (best for QTP00 reference)
    hf    : checkpoints/hf_ResGatedGraphConv_distance.pth  (best for HF reference)
"""
import argparse
import os
import numpy as np
import torch
from torch_geometric.data import Data, Batch

from model.gcn_distance_improved import GCNDistanceImproved

# --- Fixed conventions (must match training) ---------------------------------
ELEMENT_LIST = ["C", "F", "H", "N", "O"]          # sorted; one-hot dimension = 5
ENERGY_GRID = np.logspace(1, 4, 40)               # 40 points, 10 - 10,000 eV

# Cordero et al. (2008) covalent radii and uncertainties (Angstrom)
COVALENT = {
    "H": (0.31, 0.05), "C": (0.76, 0.01), "N": (0.71, 0.01),
    "O": (0.66, 0.02), "F": (0.57, 0.03),
}

MODELS = {
    "qtp00": "checkpoints/qtp00_SAGEConv_distance.pth",
    "hf":    "checkpoints/hf_ResGatedGraphConv_distance.pth",
}


def read_xyz(path):
    """Read a standard .xyz file -> (elements list, coords [N,3] float)."""
    with open(path) as f:
        lines = f.read().splitlines()
    n = int(lines[0].split()[0])
    elements, coords = [], []
    for ln in lines[2:2 + n]:
        p = ln.split()
        elements.append(p[0])
        coords.append([float(p[1]), float(p[2]), float(p[3])])
    return elements, np.asarray(coords, dtype=np.float64)


def build_graph(elements, coords):
    """Build a PyG Data object: one-hot x, Cordero edges, pos."""
    for e in elements:
        if e not in ELEMENT_LIST:
            raise ValueError(f"Unsupported element '{e}'. Supported: {ELEMENT_LIST}")
    pos = torch.tensor(coords, dtype=torch.float)
    # one-hot node features
    x = torch.zeros((len(elements), len(ELEMENT_LIST)), dtype=torch.float)
    for i, e in enumerate(elements):
        x[i, ELEMENT_LIST.index(e)] = 1.0
    # Cordero edges
    dist = torch.cdist(pos, pos)
    edges = []
    for i in range(len(elements)):
        for j in range(i + 1, len(elements)):
            ri, ui = COVALENT[elements[i]]
            rj, uj = COVALENT[elements[j]]
            thr = ri + rj + (ui ** 2 + uj ** 2) ** 0.5
            if dist[i, j] <= thr:
                edges.extend([[i, j], [j, i]])
    edge_index = (torch.tensor(edges, dtype=torch.long).t().contiguous()
                  if edges else torch.zeros((2, 0), dtype=torch.long))
    return Data(x=x, edge_index=edge_index, pos=pos)


def load_model(model_key, device):
    ckpt_path = MODELS[model_key]
    ckpt = torch.load(ckpt_path, map_location=device)
    cfg = ckpt["config"]
    model = GCNDistanceImproved(
        in_channels=len(ELEMENT_LIST),
        hidden_channels=cfg["hidden_channels"],
        out_channels=cfg["out_channels"],
        drop_out=cfg["drop_out"],
        pooling_method=cfg["pooling_method"],
        model_name=cfg["model_name"],
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, cfg


def predict(xyz_path, model_key="qtp00", device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    elements, coords = read_xyz(xyz_path)
    data = build_graph(elements, coords)
    batch = Batch.from_data_list([data]).to(device)
    model, _ = load_model(model_key, device)
    with torch.no_grad():
        out = model(batch.x, batch.edge_index, batch.batch, batch.pos)
    return out.squeeze(0).cpu().numpy()   # shape (40,)


def main():
    ap = argparse.ArgumentParser(description="Predict BEB TICS curve from an XYZ file.")
    ap.add_argument("xyz", help="Path to an .xyz file (elements: H, C, N, O, F)")
    ap.add_argument("--model", choices=list(MODELS), default="qtp00",
                    help="Reference model: 'qtp00' or 'hf' (default: qtp00)")
    ap.add_argument("--plot", action="store_true", help="Show a quick plot of the curve")
    ap.add_argument("--out", default=None, help="Optional path to save the curve as CSV")
    args = ap.parse_args()

    tics = predict(args.xyz, args.model)
    print(f"# Molecule : {os.path.basename(args.xyz)}")
    print(f"# Model    : {args.model}")
    print(f"# Columns  : energy_eV, TICS_1e-16_cm2")
    for e, s in zip(ENERGY_GRID, tics):
        print(f"{e:12.4f}  {s:12.6f}")

    if args.out:
        np.savetxt(args.out, np.column_stack([ENERGY_GRID, tics]),
                   delimiter=",", header="energy_eV,TICS_1e-16_cm2", comments="")
        print(f"# saved -> {args.out}")

    if args.plot:
        import matplotlib.pyplot as plt
        plt.figure(figsize=(6, 4))
        plt.plot(ENERGY_GRID, tics, "o-", lw=1.4, ms=4)
        plt.xscale("log")
        plt.xlabel("Incident electron energy (eV)")
        plt.ylabel(r"TICS ($10^{-16}$ cm$^2$)")
        plt.title(f"{os.path.basename(args.xyz)}  ({args.model})")
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.show()


if __name__ == "__main__":
    main()
