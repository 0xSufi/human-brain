"""End-to-end demo: coordinate + receptor perturbation -> microcircuit +
predicted activity.

Chain: S5 serotonin field (queried at the coordinate's Schaefer-200 parcel)
-> S3 generative microcircuit (H01-trained DDPM + edge model)
-> activity simulation on the generated E/I-weighted circuit, with per-unit
gains modulated by the S5 serotonin modulation prior (baseline vs perturbed).

Dynamics note (documented): the S4-trained operator is validated on the
MICrONS mouse feature schema; the generated human H01-style circuit has a
different node-feature schema, so this demo simulates activity with the same
stochastic E/I rate-network class used by the S5 unit check, parameterized by
the generated circuit's signed, PSD-size-weighted connectivity. The S4
operator remains the validated structure->dynamics model of record.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from src.s3_micro import model as M
from src.s5_chemical import fields as F5

S3_CKPT = ROOT / "checkpoints" / "s3" / "model.pt"
DEMO_DIR = ROOT / "report" / "demo"
SEED = 20260914

DT = 0.05
T_STEPS = 3000
T_BURN = 500
NOISE = 0.1
GAIN_BETA = 0.6  # same convention as src/s5_chemical/run.py


def load_generator(device: str) -> M.Generator:
    blob = torch.load(S3_CKPT, map_location=device, weights_only=False)
    assert blob.get("complete"), "S3 checkpoint incomplete"
    ddpm = M.PointDDPM(**blob["ddpm_cfg"]).to(device)
    ddpm.load_state_dict(blob["ddpm"])
    edge = M.EdgeModel(**blob["edge_cfg"]).to(device)
    edge.load_state_dict(blob["edge"])
    return M.Generator(ddpm, edge, blob["emp"], blob["box"], device)


def signed_weights(circuit: dict) -> np.ndarray:
    """Signed, PSD-size-normalized adjacency W[post, pre] from an S3 circuit."""
    n = len(circuit["node_pos"])
    W = np.zeros((n, n), dtype=np.float32)
    signs = np.where(circuit["etype"] == 1, 1.0, -1.0)  # 1 = excitatory
    sizes = circuit["size"].astype(np.float64)
    sizes = sizes / sizes.mean()  # mean synapse weight = 1
    np.add.at(W, (circuit["post"], circuit["pre"]), signs * sizes)
    return W


def simulate(W: np.ndarray, gain: np.ndarray, rng: np.random.Generator,
             device: str) -> np.ndarray:
    """Stochastic E/I rate network: dx = (-x + g*tanh(Wx + drive))dt + noise."""
    n = W.shape[0]
    Wt = torch.from_numpy(W).to(device)
    g = torch.from_numpy(gain.astype(np.float32)).to(device)
    x = torch.zeros(n, device=device)
    out = []
    for t in range(T_STEPS):
        drive = 0.5 * torch.sin(torch.tensor(t * DT, device=device))
        x = x + DT * (-x + g * torch.tanh(Wt @ x + drive))
        x = x + NOISE * float(np.sqrt(DT)) * torch.randn(n, device=device)
        if t >= T_BURN:
            out.append(x.cpu().numpy())
    return np.array(out).T  # (n, T)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parcel", type=int, default=None,
                    help="Schaefer-200 parcel index (default: highest 5-HT1a)")
    ap.add_argument("--delta", type=float, default=0.5,
                    help="fractional serotonin-field perturbation")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(SEED)
    DEMO_DIR.mkdir(parents=True, exist_ok=True)

    # 1. coordinate -> serotonin field (S5)
    field = F5.load_serotonin_field()
    parcel = args.parcel
    if parcel is None:
        parcel = int(np.argmax(field["field"][:, 0]))  # highest 5-HT1a
    name = field["parcel_names"][parcel]
    base_mod = float(F5.modulation_vector(field)[parcel])
    pert = F5.perturb_field(field, args.delta)
    pert_mod = float(F5.modulation_vector(
        {"field": pert, "weights": field["weights"]})[parcel])

    # 2. generate microcircuit at that coordinate (S3)
    gen = load_generator(device)
    circuit = gen.sample_circuit(rng)
    n = len(circuit["node_pos"])
    W = signed_weights(circuit)

    # 3. predicted activity, baseline vs perturbed (S5-modulated dynamics)
    gain_base = np.full(n, 1.0 + GAIN_BETA * base_mod, dtype=np.float32)
    gain_pert = np.full(n, 1.0 + GAIN_BETA * pert_mod, dtype=np.float32)
    act_base = simulate(W, gain_base, rng, device)
    act_base2 = simulate(W, gain_base, rng, device)  # noise reference
    act_pert = simulate(W, gain_pert, rng, device)

    mb, mp = act_base.mean(1), act_pert.mean(1)
    noise_ref = np.abs(act_base2.mean(1) - mb)  # noise-only per-unit shift
    frac_changed = float(np.mean(np.abs(mp - mb) > noise_ref))

    np.savez(DEMO_DIR / "circuit.npz",
             node_pos=circuit["node_pos"], pre=circuit["pre"],
             post=circuit["post"], etype=circuit["etype"],
             size=circuit["size"], W=W)
    np.savez(DEMO_DIR / "activity.npz", baseline=act_base, perturbed=act_pert)

    result = {
        "input": {"parcel_index": parcel, "parcel_name": name,
                  "serotonin_perturbation_delta": args.delta},
        "serotonin": {"ht1a_ht2a_at_parcel": field["field"][parcel].tolist(),
                      "modulation_baseline": base_mod,
                      "modulation_perturbed": pert_mod},
        "microcircuit": {"n_cells": int(n),
                         "n_synapses": int(len(circuit["pre"])),
                         "frac_excitatory": float(np.mean(
                             circuit["etype"] == 1)),
                         "file": "report/demo/circuit.npz"},
        "predicted_activity": {"file": "report/demo/activity.npz",
                               "n_units": int(n), "n_steps": T_STEPS - T_BURN,
                               "frac_units_changed": frac_changed,
                               "mean_signed_effect": float(np.mean(mp - mb))},
        "dynamics_note": ("Rate-network simulation on the generated circuit "
                          "with S5 serotonin gain modulation; the S4-trained "
                          "operator is validated separately on MICrONS schema "
                          "(see report/metrics_s4_dynamics.json)."),
    }
    (ROOT / "report" / "demo_result.json").write_text(
        json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
