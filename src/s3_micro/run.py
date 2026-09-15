"""S3 micro stage: generative model of H01 microcircuits.

Pipeline (all artifacts cached; re-runs are cheap):
  1. parse H01 c3 synapse Avro export -> data/interim/s3/synapses.npy
  2. build 60-um microcircuit crops + fixed train/val split -> crops.npz
  3. train (or load checkpoints/s3/model.pt):
     - point-cloud DDPM over cell positions (conditioned on n_cells, volume)
     - MLP edge predictor over node-pair geometry (none/ij/ji/reciprocal)
     - empirical conditionals (cell count, edge multiplicity, E/I, weights)
  4. generate as many circuits as held-out crops, compute the four frozen
     metrics, write report/metrics_s3_micro.json, exit 0/1.
"""
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.common.io import thresholds, write_metrics, exit_for  # noqa: E402
from src.s3_micro import prepare_data, metrics as MX, model as M  # noqa: E402

CKPT = ROOT / "checkpoints" / "s3" / "model.pt"
GEN_CACHE = ROOT / "checkpoints" / "s3" / "gen_val_crops.npz"
SEED = 20260914

DDPM_EPOCHS = 8
EDGE_EPOCHS = 4
BATCH_CROPS = 16
MAX_POS_PAIRS = 15000
NEG_FRAC = 1.5


def norm_pos(crop, side=None):
    return ((crop["node_pos"] - crop["origin"]) / crop["box"] * 2 - 1
            ).astype(np.float32)


def train_ddpm(ddpm, crops, side, device):
    opt = torch.optim.AdamW(ddpm.parameters(), lr=2e-4, weight_decay=1e-4)
    order = sorted(range(len(crops)), key=lambda i: len(crops[i]["node_pos"]))
    t0 = time.time()
    for ep in range(DDPM_EPOCHS):
        rng = np.random.default_rng(SEED + ep)
        # bucket by size, shuffle within buckets
        buckets = [order[i:i + BATCH_CROPS * 8] for i in
                   range(0, len(order), BATCH_CROPS * 8)]
        rng.shuffle(buckets)
        batches = []
        for b in buckets:
            sub = [b[i] for i in rng.permutation(len(b))]
            batches += [sub[i:i + BATCH_CROPS]
                        for i in range(0, len(sub), BATCH_CROPS)]
        tot, nb = 0.0, 0
        for batch in batches:
            ns = [len(crops[i]["node_pos"]) for i in batch]
            nmax = max(ns)
            x0 = torch.zeros(len(batch), nmax, 3, device=device)
            mask = torch.zeros(len(batch), nmax, dtype=torch.bool, device=device)
            cond = torch.zeros(len(batch), 2, device=device)
            for r, (i, n) in enumerate(zip(batch, ns)):
                p = norm_pos(crops[i], side)
                x0[r, :n] = torch.from_numpy(p)
                mask[r, :n] = True
                cond[r] = torch.tensor([math.log(n),
                                        math.log(crops[i]["volume"])])
                # random permutation kills index-order leakage
                perm = torch.randperm(n)
                x0[r, :n] = x0[r, :n][perm]
            loss = ddpm.loss(x0, mask, cond)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss.detach()); nb += 1
        if ep % 5 == 4 or ep == 0:
            print(f"  ddpm ep{ep+1}/{DDPM_EPOCHS} loss={tot/nb:.4f} "
                  f"({time.time()-t0:.0f}s)", flush=True)
    return ddpm


def crop_pair_labels(crop):
    """Collapse synapse-level edges to unordered-pair 4-state labels."""
    n = len(crop["node_pos"])
    noauto = crop["pre"] != crop["post"]
    edges = (crop["pre"][noauto].astype(np.int64) * n
             + crop["post"][noauto])
    ii, jj = np.triu_indices(n, k=1)
    has_f = np.isin(ii * n + jj, edges)
    has_r = np.isin(jj * n + ii, edges)
    return ii, jj, has_f, has_r


def edge_batches(crops, side, rng):
    """Return (X, y, p_train, p_true): subsampled pair features/labels plus
    the class frequencies in the subsample and over all pairs (for prior
    correction at generation time)."""
    feats_all, labels_all = [], []
    true_counts = np.zeros(4, np.int64)
    for c in crops:
        n = len(c["node_pos"])
        ii, jj, has_f, has_r = crop_pair_labels(c)
        lab = np.zeros(len(ii), np.int64)
        lab[has_f & ~has_r] = 1
        lab[~has_f & has_r] = 2
        lab[has_f & has_r] = 3
        true_counts += np.bincount(lab, minlength=4)
        pos = lab > 0
        npos = int(pos.sum())
        if npos == 0:
            continue
        keep_pos = np.where(pos)[0]
        if npos > MAX_POS_PAIRS:
            keep_pos = rng.choice(keep_pos, MAX_POS_PAIRS, replace=False)
        nneg = int(len(keep_pos) * NEG_FRAC)
        neg_pool = np.where(~pos)[0]
        keep_neg = rng.choice(neg_pool, min(nneg, len(neg_pool)), replace=False)
        keep = np.concatenate([keep_pos, keep_neg])
        pos_norm = norm_pos(c, side)
        feats_all.append(M.pair_features(pos_norm, ii[keep], jj[keep],
                                         n, c["volume"]))
        labels_all.append(lab[keep])
    X = np.concatenate(feats_all)
    y = np.concatenate(labels_all)
    perm = rng.permutation(len(y))
    p_train = np.bincount(y, minlength=4) / len(y)
    p_true = true_counts / true_counts.sum()
    return X[perm], y[perm], p_train, p_true


def train_edge(edge, crops, side, device):
    opt = torch.optim.AdamW(edge.parameters(), lr=1e-3, weight_decay=1e-5)
    rng = np.random.default_rng(SEED + 999)
    X, y, p_train, p_true = edge_batches(crops, side, rng)
    adj = torch.tensor(np.log(p_true + 1e-12) - np.log(p_train + 1e-12),
                       dtype=torch.float32, device=device)
    edge.log_prior_adj.copy_(adj)
    print(f"  edge priors: train={np.round(p_train,4)} true={np.round(p_true,6)}")
    counts = np.bincount(y, minlength=4).astype(np.float32)
    # negatives are already subsampled to NEG_FRAC x positives, so train with
    # unweighted CE to keep probabilities calibrated up to the prior shift.
    bs = 262144
    t0 = time.time()
    for ep in range(EDGE_EPOCHS):
        perm = rng.permutation(len(y))
        tot, nb, acc = 0.0, 0, 0.0
        for s in range(0, len(y), bs):
            idx = perm[s:s + bs]
            xb = torch.from_numpy(X[idx]).to(device)
            yb = torch.from_numpy(y[idx]).to(device)
            logits = edge(xb)
            loss = torch.nn.functional.cross_entropy(logits, yb)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += float(loss.detach()); nb += 1
            acc += float((logits.argmax(1) == yb).float().mean())
        print(f"  edge ep{ep+1}/{EDGE_EPOCHS} loss={tot/nb:.4f} "
              f"acc={acc/nb:.3f} ({time.time()-t0:.0f}s)", flush=True)
    # global rate calibration on a subset of training crops (all pairs)
    sub = rng.choice(len(crops), min(48, len(crops)), replace=False)
    pred_pos, true_pos, tot_pairs = 0.0, 0.0, 0
    with torch.no_grad():
        for i in sub:
            c = crops[i]
            n = len(c["node_pos"])
            ii, jj, has_f, has_r = crop_pair_labels(c)
            pos_norm = norm_pos(c, side)
            for s in range(0, len(ii), 300_000):
                f_ = torch.from_numpy(M.pair_features(
                    pos_norm, ii[s:s + 300_000], jj[s:s + 300_000], n,
                    c["volume"])).to(device)
                pred_pos += torch.softmax(
                    edge(f_, calibrate=True), -1)[:, 1:].sum().item()
            true_pos += int((has_f | has_r).sum())
            tot_pairs += len(ii)
    gam = (true_pos / tot_pairs) / (pred_pos / tot_pairs)
    edge.rate_calib.copy_(torch.tensor([gam], dtype=torch.float32,
                                       device=device))
    print(f"  edge rate calibration gamma={gam:.3f} "
          f"(pred {pred_pos/tot_pairs:.5f} vs true {true_pos/tot_pairs:.5f})",
          flush=True)
    return edge


def main():
    t_start = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[s3] device={device}", flush=True)
    data = prepare_data.load_crops()
    train_crops = list(data["train"])
    val_crops = list(data["val"])
    side = data["side"]
    print(f"[s3] crops: {len(train_crops)} train / {len(val_crops)} val "
          f"(side={side}um)", flush=True)

    box = np.asarray(data["box"], np.float32)
    if CKPT.exists():
        blob = torch.load(CKPT, map_location=device, weights_only=False)
        assert blob.get("complete"), "partial checkpoint — remove to retrain"
        ddpm = M.PointDDPM(**blob["ddpm_cfg"]).to(device)
        ddpm.load_state_dict(blob["ddpm"])
        edge = M.EdgeModel(**blob["edge_cfg"]).to(device)
        edge.load_state_dict(blob["edge"])
        emp = blob["emp"]
        box = np.asarray(blob["box"], np.float32)
        print("[s3] loaded checkpoint", CKPT)
    else:
        ddpm = M.PointDDPM().to(device)
        edge = M.EdgeModel().to(device)
        emp = M.Empirical(train_crops)
        t0 = time.time()
        CKPT.parent.mkdir(parents=True, exist_ok=True)

        def save(complete):
            torch.save({"ddpm": ddpm.state_dict(), "edge": edge.state_dict(),
                        "ddpm_cfg": {}, "edge_cfg": {}, "emp": emp,
                        "box": box, "complete": complete,
                        "train_minutes": (time.time() - t0) / 60,
                        "device_trained": torch.cuda.get_device_name(0)
                        if device == "cuda" else "cpu"}, CKPT)

        print("[s3] training DDPM ...", flush=True)
        ddpm = train_ddpm(ddpm, train_crops, side, device)
        save(complete=False)  # incremental checkpoint
        print("[s3] training edge model ...", flush=True)
        edge = train_edge(edge, train_crops, side, device)
        save(complete=True)
        train_minutes = (time.time() - t0) / 60
        print(f"[s3] trained in {train_minutes:.1f} min -> {CKPT}", flush=True)

    gen = M.Generator(ddpm, edge, emp, box, device)
    if CKPT.exists() and GEN_CACHE.exists():
        # evaluate-from-cache fast path: reuse the circuits generated by the
        # cached checkpoint (deterministic seed); metrics are recomputed.
        gen_crops = [dict(c) for c in
                     np.load(GEN_CACHE, allow_pickle=True)["gen"]]
        print(f"[s3] loaded {len(gen_crops)} cached generated circuits",
              flush=True)
    else:
        rng = np.random.default_rng(SEED + 1)
        print(f"[s3] generating {len(val_crops)} circuits ...", flush=True)
        t0 = time.time()
        gen_crops = [gen.sample_circuit(rng, volume=c["volume"], box=c["box"],
                                        origin=c["origin"])
                     for c in val_crops]
        print(f"[s3] generation took {(time.time()-t0)/60:.1f} min",
              flush=True)
        np.savez(GEN_CACHE, gen=np.array(gen_crops, dtype=object))

    metrics, extras = MX.compute_metrics(gen_crops, val_crops, seed=SEED)
    print("[s3] metrics:", metrics, flush=True)
    print("[s3] extras:", extras, flush=True)
    thr = thresholds()["s3_micro"]
    passed = (
        metrics["synapse_density_rel_err"] <= thr["synapse_density_rel_tol"]
        and metrics["ei_ratio_abs_err"] <= thr["ei_ratio_abs_tol"]
        and metrics["motif_tvd"] <= thr["motif_distribution_max_tvd"]
        and metrics["weight_ks"] <= thr["weight_distribution_max_ks"]
    )
    extras["total_walltime_min"] = (time.time() - t_start) / 60
    provenance = (
        "H01 release (CC-BY-4.0), c3 synaptic connections Avro export "
        "gs://h01-release/data/20210729/c3/synapses/exported/ (all 166 "
        "shards, ~166M synapses, parsed with fastavro; neuron_id = "
        "agglomerated c3 cell id, verified against the 104 proofread "
        "neurons). Crops: 60x60x~57um boxes over tissue-occupied columns; "
        "node=cell fragment with >=5 in-crop synapses (synapse-centroid "
        "position), edge=synapse (E/I class; weight=bbox volume proxy for "
        "PSD area); synapses touching non-node fragments kept as a counted "
        "background pool. Held-out split seed 20260914."
    )
    write_metrics("s3_micro", metrics, passed, provenance, extra=extras)
    exit_for(passed)


if __name__ == "__main__":
    main()
