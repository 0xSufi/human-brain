"""V2 part1: location-conditioned S3 microcircuit generator.

Pipeline (artifacts cached in checkpoints/s3loc/; re-runs are cheap):
  1. load v1 crops (data/interim/s3/crops.npz) and build/load per-crop
     conditioning vectors from the H01 soma table (s6_field.h01_conditioning)
  2. build/load the BigBrain regional table (s6_field.bigbrain_table):
     Schaefer-100 parcel -> cell density (from the BigBrainRelease.2015
     3D classified volume) + substituted canonical laminar profile
  3. train (or load checkpoints/s3loc/model.pt): a PointDDPM with a 15-d
     conditioning vector ([log n, log vol] + 13-d location vector) and
     CondEmpirical conditionals queried in conditioning space; the v1 edge
     model is reused read-only from checkpoints/s3/model.pt
  4. evaluate on held-out val crops (grouped into layer x sector bins) and
     held-out BigBrain parcels; write report/metrics_v2_part1.json.

Fast path: if checkpoints/s3loc/model.pt and gen_bins.npz exist, training
and generation are skipped and metrics are recomputed from cache (seconds).
"""
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.common.io import write_metrics, exit_for  # noqa: E402
from src.s3_micro import prepare_data, model as M  # noqa: E402
from src.s6_field import h01_conditioning, bigbrain_table, cond_model  # noqa: E402

CKPT_DIR = ROOT / "checkpoints" / "s3loc"
CKPT = CKPT_DIR / "model.pt"
GEN_CACHE = CKPT_DIR / "gen_bins.npz"
V1_CKPT = ROOT / "checkpoints" / "s3" / "model.pt"
SEED = 20260914

DDPM_EPOCHS = 8
BATCH_CROPS = 16
MAX_PER_BIN = 8
GEN_PER_PARCEL = 4
N_SECTORS = 4
MIN_CROPS_PER_BIN = 3
N_PARCELS_HELDOUT = 30


def norm_pos(crop):
    return ((crop["node_pos"] - crop["origin"]) / crop["box"] * 2 - 1
            ).astype(np.float32)


def train_ddpm(ddpm, crops, conds, device):
    opt = torch.optim.AdamW(ddpm.parameters(), lr=2e-4, weight_decay=1e-4)
    order = sorted(range(len(crops)), key=lambda i: len(crops[i]["node_pos"]))
    t0 = time.time()
    for ep in range(DDPM_EPOCHS):
        rng = np.random.default_rng(SEED + ep)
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
            mask = torch.zeros(len(batch), nmax, dtype=torch.bool,
                               device=device)
            cond = torch.zeros(len(batch), 2 + conds.shape[1], device=device)
            for r, (i, n) in enumerate(zip(batch, ns)):
                x0[r, :n] = torch.from_numpy(norm_pos(crops[i]))
                mask[r, :n] = True
                cond[r] = torch.tensor(
                    [math.log(n), math.log(crops[i]["volume"]),
                     *conds[i].tolist()])
                perm = torch.randperm(n)
                x0[r, :n] = x0[r, :n][perm]
            loss = ddpm.loss(x0, mask, cond)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss.detach()); nb += 1
        print(f"  ddpm ep{ep+1}/{DDPM_EPOCHS} loss={tot/nb:.4f} "
              f"({time.time()-t0:.0f}s)", flush=True)
    return ddpm


def build_bins(val_crops, val_cond, train_crops):
    """Held-out H01 bins: dominant layer x x-sector (train-x quantiles)."""
    train_x = np.array([c["origin"][0] for c in train_crops])
    edges = np.quantile(train_x, np.linspace(0, 1, N_SECTORS + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    val_x = np.array([c["origin"][0] for c in val_crops])
    sector = np.clip(np.searchsorted(edges, val_x) - 1, 0, N_SECTORS - 1)
    zlab = np.unique([round(float(c["origin"][2]), 3) for c in val_crops])
    zidx = {z: i for i, z in enumerate(sorted(zlab))}
    slab = np.array([zidx[round(float(c["origin"][2]), 3)]
                     for c in val_crops])
    layer = val_cond[:, :6].argmax(1)
    bins = {}
    for i in range(len(val_crops)):
        bins.setdefault((int(layer[i]), int(sector[i])), []).append(i)
    bins = {k: v for k, v in bins.items() if len(v) >= MIN_CROPS_PER_BIN}
    print(f"[p1] {len(bins)} H01 held-out bins (layer x sector), "
          f"{len(slab)} val crops, {len(zlab)} z-slabs", flush=True)
    return bins, sector, slab, layer


def parcel_vectors(table, cond_stats):
    """Conditioning vectors + H01-space density targets per parcel.

    Density bridge (documented assumption): normalized density transfers
    across datasets — the parcel's z-scored log cell-fraction (vs train
    parcels) is fed as the H01 z-density, and its real target in H01 crop
    units is the ratio-mapped density mean_h01 * frac/mean_frac_train.
    """
    fracs = table["cell_fraction"]
    rng = np.random.default_rng(SEED + 7)
    perm = rng.permutation(len(fracs))
    heldout = np.sort(perm[:N_PARCELS_HELDOUT])
    train_idx = np.sort(perm[N_PARCELS_HELDOUT:])
    mu = np.log10(fracs[train_idx]).mean()
    sd = np.log10(fracs[train_idx]).std() + 1e-9
    z = (np.log10(fracs) - mu) / sd
    canonical = cond_stats["canonical_profile"]
    onehot = np.zeros(6, np.float32)
    onehot[int(np.argmax(canonical))] = 1.0
    conds = np.concatenate([
        np.tile(onehot, (len(fracs), 1)), z[:, None].astype(np.float32),
        np.tile(canonical, (len(fracs), 1))], axis=1)
    target = (cond_stats["mean_crop_density"] * fracs
              / fracs[train_idx].mean())
    return conds, target, heldout, train_idx


def generate(gen, rng, cond_vec, volume, box):
    return gen.sample_circuit(rng, volume=volume, box=box,
                              cond_vec=cond_vec)


def main():
    t_start = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[p1] device={device}", flush=True)

    data = prepare_data.load_crops()
    train_crops, val_crops = list(data["train"]), list(data["val"])
    box = np.asarray(data["box"], np.float32)
    cond = h01_conditioning.load(data)
    cond_train, cond_val = cond["train_cond"], cond["val_cond"]
    print(f"[p1] cond vectors: train {cond_train.shape} val {cond_val.shape}",
          flush=True)
    table, table_meta = bigbrain_table.load()
    print(f"[p1] regional table: {len(table)} parcels", flush=True)

    bins, sector, slab, layer = build_bins(val_crops, cond_val, train_crops)
    dens_train = np.array([len(c["node_pos"]) / c["volume"]
                           for c in train_crops])
    cond_stats = dict(
        canonical_profile=cond["train_profile"].mean(0).astype(np.float32),
        mean_crop_density=float(dens_train.mean()))
    p_conds, p_target, p_held, p_train = parcel_vectors(table, cond_stats)

    # ---------------------------------------------------------- model ----
    emp = cond_model.CondEmpirical(train_crops, cond_train)
    if CKPT.exists():
        blob = torch.load(CKPT, map_location=device, weights_only=False)
        ddpm = M.PointDDPM(**blob["ddpm_cfg"]).to(device)
        ddpm.load_state_dict(blob["ddpm"])
        print("[p1] loaded conditioned checkpoint", CKPT, flush=True)
    else:
        ddpm = M.PointDDPM(cond_dim=2 + cond_train.shape[1]).to(device)
        print("[p1] training conditioned DDPM ...", flush=True)
        t0 = time.time()
        ddpm = train_ddpm(ddpm, train_crops, cond_train, device)
        CKPT_DIR.mkdir(parents=True, exist_ok=True)
        torch.save({"ddpm": ddpm.state_dict(),
                    "ddpm_cfg": {"cond_dim": 2 + cond_train.shape[1]},
                    "train_minutes": (time.time() - t0) / 60,
                    "device_trained": torch.cuda.get_device_name(0)
                    if device == "cuda" else "cpu"}, CKPT)
        print(f"[p1] trained in {(time.time()-t0)/60:.1f} min", flush=True)

    v1 = torch.load(V1_CKPT, map_location=device, weights_only=False)
    edge = M.EdgeModel(**v1["edge_cfg"]).to(device)
    edge.load_state_dict(v1["edge"])
    gen = M.Generator(ddpm, edge, emp, box, device)

    # ------------------------------------------------------- generate ----
    bin_gen = parcel_gen = None
    if GEN_CACHE.exists():
        g = np.load(GEN_CACHE, allow_pickle=True)
        cached_ver = int(g["table_version"]) if "table_version" in g.files \
            else 1
        bin_gen = {tuple(k): v for k, v in g["bin_gen"].item().items()}
        # H01 bins are conditioned on soma-derived vectors (unaffected by the
        # BigBrain label fix); parcel circuits depend on the regional table.
        if cached_ver == bigbrain_table.TABLE_VERSION:
            parcel_gen = g["parcel_gen"].item()
        print(f"[p1] loaded cached bin circuits (table v{cached_ver}); "
              f"parcel cache {'valid' if parcel_gen is not None else 'STALE'}",
              flush=True)
    rng = np.random.default_rng(SEED + 1)
    t0 = time.time()
    if bin_gen is None:
        bin_gen = {}
        for key, idxs in bins.items():
            cvec = cond_val[idxs].mean(0)
            out = []
            for i in idxs[:MAX_PER_BIN]:
                c = val_crops[i]
                out.append(generate(gen, rng, cvec, c["volume"], c["box"]))
            bin_gen[key] = out
    if parcel_gen is None:
        parcel_gen = {}
        for pi in p_held:
            parcel_gen[int(pi)] = [
                generate(gen, rng, p_conds[pi], float(np.prod(box)), box)
                for _ in range(GEN_PER_PARCEL)]
    regenerated = time.time() - t0 > 1.0
    if regenerated:
        print(f"[p1] generation took {(time.time()-t0)/60:.1f} min",
              flush=True)
    if regenerated or not GEN_CACHE.exists():
        CKPT_DIR.mkdir(parents=True, exist_ok=True)
        np.savez(GEN_CACHE,
                 bin_gen=np.array({k: np.array(v, dtype=object)
                                   for k, v in bin_gen.items()},
                                  dtype=object),
                 parcel_gen=np.array(parcel_gen, dtype=object),
                 table_version=bigbrain_table.TABLE_VERSION)

    # -------------------------------------------------------- metrics ----
    val_dens = np.array([len(c["node_pos"]) / c["volume"]
                         for c in val_crops])
    rel_errs, h01_rel, parcel_rel = [], [], []
    for key, idxs in bins.items():
        real = val_dens[idxs].mean()
        gd = np.mean([len(c["node_pos"]) / c["volume"]
                      for c in bin_gen[key]])
        rel_errs.append(abs(gd - real) / real)
        h01_rel.append(rel_errs[-1])
    for pi in p_held:
        real = p_target[pi]
        gd = np.mean([len(c["node_pos"]) / c["volume"]
                      for c in parcel_gen[int(pi)]])
        rel_errs.append(abs(gd - real) / real)
        parcel_rel.append(rel_errs[-1])
    regional_density_rel_err = float(np.mean(rel_errs))

    # laminar profile correlation per (sector x slab) region
    bin_gen_by_ls = {}
    for (l, s), out in bin_gen.items():
        bin_gen_by_ls[(l, s)] = float(np.mean(
            [len(c["node_pos"]) / c["volume"] for c in out]))
    corrs = []
    regions = sorted({(int(s), int(z)) for s, z in zip(sector, slab)})
    for (s, z) in regions:
        m = (sector == s) & (slab == z)
        real_p, gen_p = [], []
        for l in range(6):
            ml = m & (layer == l)
            if ml.sum() < MIN_CROPS_PER_BIN or (l, s) not in bin_gen_by_ls:
                continue
            real_p.append(val_dens[ml].mean())
            gen_p.append(bin_gen_by_ls[(l, s)])
        if len(real_p) >= 4 and np.std(real_p) > 0 and np.std(gen_p) > 0:
            corrs.append(float(np.corrcoef(real_p, gen_p)[0, 1]))
    layer_profile_corr = float(np.mean(corrs)) if corrs else 0.0

    # conditioned improvement on per-crop density prediction
    pred_cond = np.array([emp.predict_density(v) for v in cond_val])
    pred_uncond = emp.predict_density_uncond()
    mae_cond = float(np.abs(pred_cond - val_dens).mean())
    mae_uncond = float(np.abs(pred_uncond - val_dens).mean())
    improvement = 1.0 - mae_cond / mae_uncond
    # reference: v1-style origin-kernel prediction (train-only)
    origins_tr = emp.origins
    d = np.linalg.norm(
        np.stack([c["origin"] for c in val_crops])[:, None, :]
        - origins_tr[None, :, :], axis=-1)
    nn = np.argpartition(d, cond_model.K, axis=1)[:, :cond_model.K]
    w = 1.0 / (np.take_along_axis(d, nn, 1) + 1.0)
    w /= w.sum(1, keepdims=True)
    pred_v1loc = (emp.densities[nn] * w).sum(1)
    mae_v1loc = float(np.abs(pred_v1loc - val_dens).mean())

    metrics = {
        "regional_density_rel_err": regional_density_rel_err,
        "layer_profile_corr": layer_profile_corr,
        "conditioned_improvement": improvement,
        "n_regions_heldout": len(bins) + len(p_held),
    }
    thr = {"regional_density_rel_tol": 0.25, "layer_profile_min_corr": 0.70,
           "conditioned_improvement_min": 0.25, "n_regions_heldout_min": 20}
    passed = (metrics["regional_density_rel_err"]
              <= thr["regional_density_rel_tol"]
              and metrics["layer_profile_corr"]
              >= thr["layer_profile_min_corr"]
              and metrics["conditioned_improvement"]
              >= thr["conditioned_improvement_min"]
              and metrics["n_regions_heldout"]
              >= thr["n_regions_heldout_min"])
    extras = {
        "thresholds_source": "configs/thresholds_v2.yaml "
                             "part1_location_conditioned_s3 (read-only)",
        "regional_table_version": bigbrain_table.TABLE_VERSION,
        # immutable record of the v2.1 pre-correction run (regional table v1,
        # label 1 = background mistaken for cell bodies), for delta reporting
        "superseded_buggy_run": {
            "note": "label-semantics bug (label 1 = background used as cell "
                    "bodies); H01-side metrics unchanged because they do not "
                    "depend on the BigBrain table",
            "metrics": {"regional_density_rel_err": 0.14294641760027593,
                        "layer_profile_corr": 0.859244450745822,
                        "conditioned_improvement": 0.49855936190644345,
                        "n_regions_heldout": 46},
        },
        "n_h01_bins": len(bins), "n_parcels_heldout": int(len(p_held)),
        "h01_bin_rel_err": float(np.mean(h01_rel)),
        "parcel_rel_err": float(np.mean(parcel_rel)),
        "mae_cond": mae_cond, "mae_uncond": mae_uncond,
        "mae_v1_origin_kernel": mae_v1loc,
        "n_profile_regions": len(corrs),
        "total_walltime_min": (time.time() - t_start) / 60,
    }
    extras["delta_vs_buggy_run"] = {
        k: metrics[k] - extras["superseded_buggy_run"]["metrics"][k]
        for k in metrics}
    provenance = (
        "H01 release (CC-BY-4.0): conditioning vectors from the official "
        "soma table data/20210601/c3/tables/somas.csv (49,380 somas with "
        "cortical-layer labels; white-matter/unclassified excluded), "
        "kernel-smoothed over the 31 nearest 60-um crops; crops from the v1 "
        "pipeline (data/interim/s3/crops.npz, 2847 train / 583 val). "
        "BigBrain regional table: BigBrainRelease.2015 3D classified volume "
        "full_cls_400um_2009b_sym (MNI-ICBM152 2009b sym space; labels "
        "verified empirically: 1 = background, 2 = cell bodies) x "
        "Schaefer-100 7-network atlas (FSL MNI152 2mm, "
        "ThomasYeoLab/CBIG, CC-BY-4.0), nearest-neighbor resampled via "
        "affines; parcel density = P(label==2 | tissue), tissue = label>1 "
        "(v2.1 correction: the initial table mistakenly used label 1 = "
        "background as cell bodies; rebuilt and parcel conditioning/"
        "evaluation recomputed). Laminar "
        "profile substitution: no openly downloadable (no-EBRAINS-login) "
        "per-region layer labels exist for BigBrain (Julich-Brain requires "
        "EBRAINS auth), so each region carries the canonical H01 6-layer "
        "profile; Wagstyl 2020 BigBrain layer surfaces "
        "(Layer_Segmentation/3D_Surfaces/PLoSBiology2020) are a documented "
        "future upgrade. Cross-dataset bridge: z-scored log density is "
        "assumed to transfer (fitted on train parcels / train crops only). "
        "Held-out: v1 val crops (split seed 20260914) grouped into layer x "
        "x-sector bins, plus 30 seeded held-out Schaefer parcels."
    )
    write_metrics("v2_part1", metrics, passed, provenance, extra=extras)
    exit_for(passed)


if __name__ == "__main__":
    main()
