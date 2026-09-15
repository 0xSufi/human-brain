"""S4 dynamics: structure-conditioned neural operator for activity prediction.

Pipeline contract:
  1. build dataset (data/raw/s4 -> data/interim/s4/dataset.pt)
  2. train or load cached checkpoint (checkpoints/s4/model.pt)
  3. evaluate on held-out clips of held-out target units
  4. write report/metrics_s4_dynamics.json, exit 0 iff thresholds pass

Task: given the EM-derived connectivity graph (direct synaptic edges plus
connectome-derived coupling edges), static node features, and the
concurrently recorded activity of context units, predict the activity
traces of held-out target units on a held-out stimulus window.
Baseline (frozen): mean_per_unit — predict each unit's training-window mean.
A constant prediction has zero variance, so its Pearson correlation with the
held-out truth is 0 by definition (documented convention).
"""
from __future__ import annotations

import copy
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from src.common.io import thresholds, write_metrics, exit_for
from src.s4_dynamics.data import build_dataset, download_raw
from src.s4_dynamics.model import DynamicsGNN

CKPT = ROOT / "checkpoints" / "s4"
K = 8               # half-width of dynamic input window (clips)
N_PCA = 16          # global drive channels (PCA of context population)
HIDDEN = 192
LAYERS = 3
DROPOUT = 0.1
BATCH_T = 48        # clips per optimization step
STEPS_PER_EPOCH = 40
EPOCHS = 20
VAL_CLIPS = 12      # last clips of the train window used for model selection
VAL_EVERY = 2       # validate every N epochs
LR = 1e-3
WEIGHT_DECAY = 1e-4
SEED = 20260914


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    """Pearson corr; returns 0.0 when either side has (near) zero variance."""
    sa, sb = a.std(), b.std()
    if sa < 1e-8 or sb < 1e-8:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def norm_adj(edge_index: torch.Tensor, edge_w: torch.Tensor,
             n: int) -> torch.Tensor:
    """Symmetrized, row-normalized weighted adjacency (sparse)."""
    ei = torch.cat([edge_index, edge_index.flip(0)], dim=1)
    ew = torch.cat([edge_w, edge_w])
    deg = torch.zeros(n).index_add_(0, ei[0], ew) + 1e-6
    vals = ew / deg[ei[0]]
    return torch.sparse_coo_tensor(ei, vals, (n, n)).coalesce()


def edge_sets(s: dict) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Support both single (edge_index, edge_w) and multi-relation storage."""
    if "edge_sets" in s:
        return s["edge_sets"]
    return [(s["edge_index"], s["edge_w"])]


def context_drive(y: torch.Tensor, ctx: torch.Tensor,
                  t_train: int) -> torch.Tensor:
    """Global drive: PCA scores of the context population (context units only,
    fit on the train window, applied to all clips). Returns [N_PCA, T]."""
    x = y[ctx, :t_train]
    x = x - x.mean(dim=1, keepdim=True)
    _, _, v = torch.linalg.svd(x, full_matrices=False)
    comp = v[:N_PCA]                                  # [P, t_train] basis over clips
    basis = x @ comp.T                                # [n_ctx, P] loadings
    scores = torch.linalg.lstsq(basis, y[ctx]).solution  # [P, T]
    return scores - scores.mean(dim=1, keepdim=True)


def make_dyn(y: torch.Tensor, drive: torch.Tensor, tgt: torch.Tensor,
             t0: int, t1: int) -> torch.Tensor:
    """Dynamic input for center clips [t0, t1): [B, N, 2K+1+1+N_PCA].

    Context units carry their (z-scored) traces over [t-K, t+K]; target
    units are zero-filled and flagged by the mask channel. Every node also
    receives the global drive channels at clip t."""
    n = y.shape[0]
    yp = torch.nn.functional.pad(y, (K, K), mode="replicate")
    win = yp[:, t0:t1 + 2 * K].unfold(1, 2 * K + 1, 1)  # [N, B, 2K+1]
    dyn = win.permute(1, 0, 2).contiguous()            # [B, N, 2K+1]
    dyn[:, tgt, :] = 0.0
    mask = torch.zeros(n, device=y.device)
    mask[tgt] = 1.0
    mask = mask.view(1, n, 1).expand(dyn.shape[0], n, 1)
    g = drive[:, t0:t1].T.view(t1 - t0, 1, -1).expand(t1 - t0, n, -1)
    return torch.cat([dyn, mask, g], dim=-1)


def prep(s: dict, device: torch.device) -> dict:
    y = s["y"].to(device)
    n = y.shape[0]
    return dict(
        y=y, stat=s["static"].to(device),
        a=[norm_adj(ei, ew, n).to(device) for ei, ew in edge_sets(s)],
        ctx=s["ctx"].to(device), tgt=s["tgt"].to(device),
        drive=context_drive(y, s["ctx"].to(device), s["t_train"]),
        t_train=s["t_train"])


@torch.no_grad()
def mean_corr(model: DynamicsGNN, s: dict, lo: int, hi: int) -> float:
    """Mean Pearson corr over target units on clips [lo, hi)."""
    model.eval()
    tgt = s["tgt"]
    pred = torch.zeros(len(tgt), hi - lo, device=s["y"].device)
    for st in range(lo, hi, BATCH_T):
        en = min(st + BATCH_T, hi)
        dyn = make_dyn(s["y"], s["drive"], tgt, st, en)
        pred[:, :en - st] = model(dyn, s["stat"], s["a"])[:, tgt].T
    truth = s["y"][tgt, lo:hi].cpu().numpy()
    pred = pred.cpu().numpy()
    cs = [pearson(pred[i], truth[i]) for i in range(len(tgt))]
    return float(np.mean([c for c in cs if np.isfinite(c)]))


def train(sample_set: list[dict], device: torch.device) -> DynamicsGNN:
    torch.manual_seed(SEED)
    n_rel = len(edge_sets(sample_set[0]))
    n_dyn = 2 * K + 2 + N_PCA
    n_static = sample_set[0]["static"].shape[1]
    model = DynamicsGNN(n_dyn, n_static, HIDDEN, LAYERS, n_rel,
                        DROPOUT).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR,
                           weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=EPOCHS * len(sample_set) * STEPS_PER_EPOCH)
    lossf = torch.nn.MSELoss()

    prepped = [prep(s, device) for s in sample_set]
    rng = np.random.default_rng(SEED)
    best_val, best_state = -np.inf, None
    for ep in range(EPOCHS):
        t0 = time.time()
        model.train()
        ep_loss, ep_n = 0.0, 0
        for s in prepped:
            hi = s["t_train"] - VAL_CLIPS - BATCH_T
            starts = rng.integers(K, max(hi, K + 1), size=STEPS_PER_EPOCH)
            for st in starts:
                dyn = make_dyn(s["y"], s["drive"], s["tgt"], st, st + BATCH_T)
                pred = model(dyn, s["stat"], s["a"])
                tgt_idx = s["tgt"]
                loss = lossf(pred[:, tgt_idx],
                             s["y"][tgt_idx, st:st + BATCH_T].T)
                opt.zero_grad()
                loss.backward()
                opt.step()
                sched.step()
                ep_loss += float(loss) * len(tgt_idx)
                ep_n += len(tgt_idx)
        if (ep + 1) % VAL_EVERY == 0 or ep == EPOCHS - 1:
            val = float(np.mean([mean_corr(model, s, s["t_train"] - VAL_CLIPS,
                                           s["t_train"]) for s in prepped]))
            if val > best_val:
                best_val, best_state = val, copy.deepcopy(model.state_dict())
        else:
            val = float("nan")
        print(f"[s4] epoch {ep + 1}/{EPOCHS} mse={ep_loss / max(ep_n, 1):.4f} "
              f"val_corr={val:.4f} ({time.time() - t0:.0f}s)", flush=True)
    if best_state is not None:
        model.load_state_dict(best_state)
    print(f"[s4] best val_corr={best_val:.4f}")
    return model


@torch.no_grad()
def evaluate(model: DynamicsGNN, samples: list[dict],
             device: torch.device) -> tuple[float, float]:
    """Mean held-out Pearson corr of S4 vs mean_per_unit baseline."""
    s4_corrs, base_corrs = [], []
    for s_raw in samples:
        s = prep(s_raw, device)
        t_train, T = s["t_train"], s["y"].shape[1]
        tgt = s["tgt"]
        pred = torch.zeros(len(tgt), T - t_train, device=device)
        for st in range(t_train, T, BATCH_T):
            en = min(st + BATCH_T, T)
            dyn = make_dyn(s["y"], s["drive"], tgt, st, en)
            pred[:, :en - st] = model(dyn, s["stat"], s["a"])[:, tgt].T
        truth = s["y"][tgt, t_train:].cpu().numpy()
        pred = pred.cpu().numpy()
        base = np.zeros_like(truth)  # train-window mean in z-space == 0
        for i in range(len(tgt)):
            c = pearson(pred[i], truth[i])
            if np.isfinite(c):
                s4_corrs.append(c)
                base_corrs.append(pearson(base[i], truth[i]))
    return float(np.mean(s4_corrs)), float(np.mean(base_corrs))


def main() -> None:
    download_raw()
    ds_path = build_dataset()
    blob = torch.load(ds_path, weights_only=False)
    samples = blob["samples"]
    n_units = sum(int(s["y"].shape[0]) for s in samples)
    n_edges = sum(int(sum(ei.shape[1] for ei, _ in edge_sets(s)))
                  for s in samples)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[s4] {len(samples)} graph(s), {n_units} units, {n_edges} edges; "
          f"device={device}")

    CKPT.mkdir(parents=True, exist_ok=True)
    ckpt_path = CKPT / "model.pt"
    n_rel = len(edge_sets(samples[0]))
    t0 = time.time()
    if ckpt_path.exists():
        model = DynamicsGNN(2 * K + 2 + N_PCA, samples[0]["static"].shape[1],
                            HIDDEN, LAYERS, n_rel, DROPOUT).to(device)
        model.load_state_dict(torch.load(ckpt_path, weights_only=True))
        train_seconds = json.loads((CKPT / "train_info.json")
                                   .read_text())["train_seconds"] \
            if (CKPT / "train_info.json").exists() else None
        print(f"[s4] loaded checkpoint {ckpt_path}")
    else:
        model = train(samples, device)
        train_seconds = time.time() - t0
        torch.save(model.state_dict(), ckpt_path)
        (CKPT / "train_info.json").write_text(json.dumps({
            "train_seconds": train_seconds,
            "device": torch.cuda.get_device_name(0) if device.type == "cuda"
            else "cpu", "epochs": EPOCHS, "hidden": HIDDEN, "K": K,
            "n_rel": n_rel}))
        print(f"[s4] trained in {train_seconds / 60:.1f} min -> {ckpt_path}")

    s4_corr, baseline_corr = evaluate(model, samples, device)
    metrics = {
        "s4_corr": round(s4_corr, 4),
        "baseline_corr": round(baseline_corr, 4),
        "corr_improvement": round(s4_corr - baseline_corr, 4),
        "n_graphs": len(samples),
        "n_units": n_units,
        "n_edges": n_edges,
    }
    th = thresholds()["s4_dynamics"]
    passed = (metrics["corr_improvement"] >= th["min_corr_improvement"]
              and metrics["s4_corr"] >= th["min_abs_corr"])
    provenance = (
        "REAL DATA: MICrONS functional connectomics open release (Ding et al. "
        "2025, Nature doi:10.1038/s41586-025-08840-3), public bossdb-open-data "
        "S3 (no auth): node_data_v1.pkl / edge_data_v1.pkl "
        "(functional_data/functional_connectomics/node_and_edge_properties/"
        "v1/). Traces = trial-averaged in vivo 2-photon calcium responses to "
        "120 natural-movie clips (in_vivo_mean_resp) of EM-coregistered units. "
        "Edges = direct EM synaptic connectivity among coregistered units "
        "(n_synapses, synapse_size) plus 2-hop coupling edges derived from the "
        "full mm3 connectome (Zenodo 16744240, v1412, open): cosine overlap of "
        "each unit's synaptic-partner profile, incl. cell-type and degree "
        "node features. Held-out: last 30% of clips + 30% of units, "
        "seed 20260914.")
    write_metrics("s4_dynamics", metrics, passed, provenance,
                  extra={"train_seconds": train_seconds,
                         "device": str(device)})
    exit_for(passed)


if __name__ == "__main__":
    main()
