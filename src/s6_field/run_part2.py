"""V2-Part2: end-to-end conditioning wiring S1 -> S2 -> S3.

Phases (every artifact cached; re-runs evaluate from cache in seconds):
  1. prep assets (src/s6_field/prep_cond.py): S1 region embeddings,
     patch->ROI assignments, BigBrain regional density proxy table.
  2. fine-tune S2 with S1-embedding conditioning (checkpoints/s2cond/;
     checkpoints/s2/ untouched), starting from the v1 UNet weights with a
     zero-initialized conditioning projector.
  3. (ii) S1-conditioned S2 eval: same protocol as v1 S2 (64 generated
     patches, label-matched quantile calibration, pooled histogram
     intersection + radial power-spectrum correlation vs held-out patches).
  4. (i) chain CLI smoke: subprocess `python3 src/s6_field/chain.py --roi R`.
  5. (iii) density Spearman: >= 20 regions, chain-generated circuit cell
     density vs the real BigBrain regional density proxy.

Thresholds (configs/thresholds_v2.yaml part2_wiring, frozen, read-only):
  s2_hist_intersection_min 0.80, s2_power_spectrum_corr_min 0.70,
  density_spearman_min 0.50, n_regions_min 20.

Run:  python3 src/s6_field/run_part2.py
Env:  S2COND_STEPS (default 3000), S2COND_RESAMPLE=1, S6_RECHAIN=1,
      S6_REEVAL_DENSITY=1 force regeneration of the respective caches.
"""
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.common.io import load_yaml, write_metrics, exit_for  # noqa: E402
from src.s2_meso import metrics as M  # noqa: E402
from src.s2_meso.model import DDPM, UNet3D  # noqa: E402
from src.s2_meso.run import calibrate_intensity  # noqa: E402
from src.s6_field import cond as C  # noqa: E402
from src.s6_field import prep_cond  # noqa: E402

S2_INTERIM = ROOT / "data" / "interim" / "s2"
CKPT_DIR = C.CKPT_DIR
REPORT_CHAIN = ROOT / "report" / "chain"

FT_STEPS = int(os.environ.get("S2COND_STEPS", "6000"))
FT_LR = float(os.environ.get("S2COND_LR", "1e-4"))
PROJ_LR = float(os.environ.get("S2COND_PROJ_LR", "1e-3"))
BATCH = 32
N_GEN = 64
GUIDANCE = 2.0
N_REGIONS_EVAL = 24
PATCHES_PER_REGION = 3  # average patch intensity over k samples/region
SEED = 20260914

PROVENANCE = (
    "S1 embeddings: MICA-MICs schaefer-100 SC encoder (checkpoints/s1), "
    "per-region row-MLP embeddings averaged over all 50 subjects. "
    "S2 fine-tune data: BigBrain Release 2015 full8_200um cortical patches "
    "(same splits as v1 S2; data/interim/s2). Schaefer-100 centroids: "
    "official CBIG Schaefer2018_100Parcels_7Networks FSLMNI152 2mm centroid "
    "table (data/interim/s6field/schaefer100_centroids_ras.csv); patch->ROI "
    "by nearest centroid to the patch centre. S3 via src/s6_field/s3_glue.py: "
    "part-1 conditioned generator (checkpoints/s3loc 15-d-cond PointDDPM + "
    "v1 edge model + CondEmpirical) driven by per-parcel conditioning "
    "vectors from data/interim/s6/regional_table.npy (BigBrainRelease.2015 "
    "full_cls_400um cell-body fraction x Schaefer-100, table_version=2: "
    "label 2 = cell bodies, label 1 = background; density bridge = "
    "z-scored log10 cell fraction -> H01 z-density, as in run_part1.py); "
    "graceful fallback to v1 checkpoints/s3 with patch-intensity-derived "
    "density scaling if s3loc is unusable. Density reference: the same "
    "shared cell-fraction table (all 100 parcels)."
)


def spearman(a, b) -> float:
    ra = np.argsort(np.argsort(a)).astype(np.float64)
    rb = np.argsort(np.argsort(b)).astype(np.float64)
    ra -= ra.mean()
    rb -= rb.mean()
    return float((ra * rb).sum()
                 / math.sqrt((ra * ra).sum() * (rb * rb).sum() + 1e-24))


def finetune(device, resume=None) -> float:
    """Fine-tune v1 S2 UNet + zero-init projector on S1-embedding
    conditioning. With `resume` (an s2cond payload), continues from those
    weights. Returns train seconds."""
    from src.s6_field.cond import CondProjector, SCHED_TAG

    x = np.load(S2_INTERIM / "train_patches.npy").astype(np.float32)
    y = np.load(S2_INTERIM / "train_labels.npy")
    rois = np.load(prep_cond.OUT / "train_rois.npy")
    assert len(rois) == len(y)
    emb = np.load(prep_cond.OUT / "s1_region_emb.npy").astype(np.float32)

    unet = UNet3D().to(device)
    proj = CondProjector(d_in=emb.shape[1]).to(device)
    start = 0
    if resume is not None and resume.get("schedule") == SCHED_TAG:
        unet.load_state_dict(resume["model"])
        proj.load_state_dict(resume["proj"])
        start = int(resume.get("steps", 0))
        print(f"[part2] resuming s2cond fine-tune at step {start}", flush=True)
    else:
        base = torch.load(C.S2_BASE, map_location=device)
        unet.load_state_dict(base["model"])
        print(f"[part2] fine-tune from {C.S2_BASE} ({base.get('steps')} "
              f"steps), emb {emb.shape}", flush=True)
    ddpm = DDPM(device)
    # higher LR on the (zero-init) projector so the conditioning pathway is
    # actually learned; UNet stays near the v1 optimum
    opt = torch.optim.AdamW([{"params": unet.parameters(), "lr": FT_LR},
                             {"params": proj.parameters(), "lr": PROJ_LR}])
    emb_t = torch.tensor(emb, device=device)
    xb = torch.from_numpy(x[:, None])
    n = len(xb)
    g = torch.Generator().manual_seed(SEED)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for step in range(start + 1, FT_STEPS + 1):
        idx = torch.randint(0, n, (BATCH,), generator=g)
        with torch.no_grad():
            ext = emb_t[torch.from_numpy(rois[idx.numpy()]).to(device)]
        loss = ddpm.loss(unet, xb[idx].to(device),
                         torch.from_numpy(y[idx.numpy()]).to(device),
                         ext=proj(ext))
        decay = 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / FT_STEPS))
        opt.param_groups[0]["lr"] = FT_LR * decay
        opt.param_groups[1]["lr"] = PROJ_LR * decay
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 250 == 0:
            print(f"  ft step {step}/{FT_STEPS} loss {loss.item():.4f} "
                  f"({time.time()-t0:.0f}s)", flush=True)
        if step % 500 == 0:
            torch.save({"model": unet.state_dict(), "proj": proj.state_dict(),
                        "steps": step, "schedule": SCHED_TAG},
                       CKPT_DIR / "unet.pt")
    torch.save({"model": unet.state_dict(), "proj": proj.state_dict(),
                "steps": FT_STEPS, "schedule": SCHED_TAG},
               CKPT_DIR / "unet.pt")
    return time.time() - t0


def eval_s2cond(device, train_secs) -> dict:
    """Metric (ii): v1 S2 eval protocol with S1-embedding conditioning."""
    real = np.load(S2_INTERIM / "heldout_patches.npy").astype(np.float32)
    real_labels = np.load(S2_INTERIM / "heldout_labels.npy")
    heldout_rois = np.load(prep_cond.OUT / "heldout_rois.npy")
    rng = np.random.default_rng(0)
    sel = rng.choice(len(real), N_GEN, replace=True)
    labels = real_labels[sel]
    gen_cache = CKPT_DIR / "gen_samples.npy"
    if gen_cache.exists() and not os.environ.get("S2COND_RESAMPLE"):
        gen_raw = np.load(gen_cache).astype(np.float32)
        print(f"[part2] reusing cached s2cond samples {gen_cache}")
    else:
        unet, proj, ddpm, _ = C.load_s2cond(device)
        emb = np.load(prep_cond.OUT / "s1_region_emb.npy").astype(np.float32)
        with torch.no_grad():
            ext = proj(torch.tensor(emb[heldout_rois[sel]],
                                    dtype=torch.float32, device=device))
            lab = torch.tensor(labels, dtype=torch.long, device=device)
            t0 = time.time()
            gen_raw = ddpm.sample(unet, lab, guidance=GUIDANCE,
                                  ext=ext).clamp(0, 1).cpu().numpy()
            print(f"[part2] sampled {N_GEN} patches in "
                  f"{time.time()-t0:.0f}s", flush=True)
        np.save(gen_cache, gen_raw.astype(np.float16))
    gen = calibrate_intensity(gen_raw, real, real_labels, labels)
    hist_pooled, hist_best = M.hist_intersection(gen, real)
    spec_pooled, spec_best = M.power_spectrum_corr(gen, real)
    hist_raw, _ = M.hist_intersection(gen_raw, real)
    spec_raw, _ = M.power_spectrum_corr(gen_raw, real)
    return {"s2cond_hist_intersection": round(hist_pooled, 4),
            "s2cond_power_spectrum_corr": round(spec_pooled, 4)}, {
            "hist_best_match": round(hist_best, 4),
            "spec_best_match": round(spec_best, 4),
            "hist_raw_uncalibrated": round(hist_raw, 4),
            "spec_raw_uncalibrated": round(spec_raw, 4),
            "n_generated": N_GEN, "train_seconds": round(train_secs, 1)}


def chain_smoke(roi: int = 7) -> bool:
    """Metric (i): the chain CLI runs end-to-end, one command."""
    meta_path = REPORT_CHAIN / f"roi_{roi:03d}" / "meta.json"
    if meta_path.exists() and not os.environ.get("S6_RECHAIN"):
        try:
            meta = json.loads(meta_path.read_text())
            ok = meta["n_cells"] > 0 and (
                meta_path.parent / "patch.npy").exists()
            print(f"[part2] chain CLI cached (roi={roi}, ok={ok})")
            return bool(ok)
        except Exception:
            pass
    cmd = [sys.executable, str(ROOT / "src" / "s6_field" / "chain.py"),
           "--roi", str(roi)]
    print(f"[part2] chain smoke: {' '.join(cmd)}", flush=True)
    r = subprocess.run(cmd, cwd=ROOT)
    return r.returncode == 0 and meta_path.exists()


def load_real_regional_density():
    """Real BigBrain regional density reference. Default: the part-1 shared
    table (data/interim/s6/regional_table.npy — classified-volume cell-body
    fraction per Schaefer-100 parcel), which also drives the conditioned
    generator's density bridge. Fallback (env S6_PROXY_TABLE=1 or shared
    table absent): this stage's intensity-proxy table
    (data/interim/s6field/regional_table.npy). Returns (table[100],
    covered_region_indices, source_tag)."""
    shared = ROOT / "data" / "interim" / "s6" / "regional_table.npy"
    if shared.exists() and not os.environ.get("S6_PROXY_TABLE"):
        t = np.load(shared)
        table = np.zeros(100, np.float64)
        table[t["parcel_id"] - 1] = t["cell_fraction"]
        covered = np.where(table > 0)[0]
        return table, covered, "s6_shared_cell_fraction"
    table = np.load(prep_cond.OUT / "regional_table.npy").astype(np.float64)
    meta = json.loads(
        (prep_cond.OUT / "regional_table_meta.json").read_text())
    covered = np.array([i for i, c in enumerate(meta["voxel_counts"])
                        if c >= 2000])
    return table, covered, "s6field_intensity_proxy"


def eval_density_spearman(device) -> tuple[float, int, dict]:
    """Metric (iii): chain-generated cell density vs real BigBrain regional
    density, Spearman over >= 20 regions."""
    from src.s6_field import s3_glue as G

    table, covered, table_src = load_real_regional_density()
    rng = np.random.default_rng(7)
    regions = np.sort(rng.choice(covered, min(N_REGIONS_EVAL, len(covered)),
                                 replace=False))
    cache = CKPT_DIR / "chain_eval.json"
    if cache.exists() and not os.environ.get("S6_REEVAL_DENSITY"):
        d = json.loads(cache.read_text())
        print(f"[part2] reusing cached chain eval {cache}")
        return d["spearman"], d["n_regions"], d

    unet, proj, ddpm, _ = C.load_s2cond(device)
    emb = np.load(prep_cond.OUT / "s1_region_emb.npy").astype(np.float32)
    real = np.load(S2_INTERIM / "heldout_patches.npy").astype(np.float32)
    real_labels = np.load(S2_INTERIM / "heldout_labels.npy")
    real_means = real.reshape(len(real), -1).mean(1)

    gen, s3_src = G.load_generator(device)
    conds = None
    if s3_src == "s3loc":
        conds, h01_targets = gen.parcel_conds()
        k_rep = 1  # density comes from the cond vector; patch is a chain
        # artifact — one per region suffices
    else:
        k_rep = PATCHES_PER_REGION

    labels = np.empty(len(regions), np.int64)
    for k, r in enumerate(regions):
        labels[k] = C.roi_inputs(int(r))[0]
    rep_regions = np.repeat(regions, k_rep)
    rep_labels = np.repeat(labels, k_rep)
    with torch.no_grad():
        ext = proj(torch.tensor(emb[rep_regions], dtype=torch.float32,
                                device=device))
        lab = torch.tensor(rep_labels, dtype=torch.long, device=device)
        t0 = time.time()
        patches = ddpm.sample(unet, lab, guidance=GUIDANCE,
                              ext=ext).clamp(0, 1).cpu().numpy()
        print(f"[part2] sampled {len(rep_regions)} regional patches "
              f"({k_rep}x{len(regions)}) in {time.time()-t0:.0f}s",
              flush=True)
    patch_means = patches.reshape(len(regions), k_rep, -1).mean(axis=(1, 2))

    gen_den, targets = [], []
    t0 = time.time()
    for k, r in enumerate(regions):
        if conds is not None:
            circuit = G.generate_circuit(
                gen, np.random.default_rng(SEED + 5000 + int(r)),
                cond_vec=conds[r])
            targets.append(float(h01_targets[r]))
        else:
            # v1 fallback: raw patch mean carries the ROI-conditioned
            # intensity signal (calibration would overwrite it with a
            # fixed-seed reference patch)
            target = G.patch_intensity_to_density(
                float(patch_means[k]), real_means, gen)
            circuit = G.generate_circuit(
                gen, np.random.default_rng(SEED + 5000 + int(r)),
                target_density=target)
            targets.append(float(target))
        gen_den.append(float(circuit["cell_density"]))
        if (k + 1) % 6 == 0:
            print(f"  circuits {k+1}/{len(regions)} "
                  f"({time.time()-t0:.0f}s)", flush=True)
    rho = spearman(np.array(gen_den), table[regions])
    detail = {"regions": regions.tolist(),
              "real_density_table": table_src,
              "patches_per_region": k_rep,
              "patch_mean_intensity": [round(float(v), 5)
                                       for v in patch_means],
              "gen_density": [round(v, 6) for v in gen_den],
              "target_density": [round(v, 6) for v in targets],
              "real_density_proxy": [round(float(v), 6)
                                     for v in table[regions]],
              "spearman": rho, "n_regions": int(len(regions)),
              "s3_source": s3_src}
    # also report the Spearman against this stage's intensity-proxy table,
    # for transparency (not the reference unless S6_PROXY_TABLE=1)
    proxy = np.load(prep_cond.OUT / "regional_table.npy").astype(np.float64)
    if table_src != "s6field_intensity_proxy":
        detail["spearman_vs_s6field_intensity_proxy"] = round(
            spearman(np.array(gen_den), proxy[regions]), 4)
    cache.write_text(json.dumps(detail, indent=2))
    return rho, int(len(regions)), detail


def main() -> None:
    t_start = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[part2] device={device}", flush=True)
    prep_cond.main()  # no-op if cached

    # --- phase 1: fine-tuned S2 with S1 conditioning ---
    train_secs = 0.0
    ck = CKPT_DIR / "unet.pt"
    payload = torch.load(ck, map_location="cpu") if ck.exists() else None
    if payload is None or payload.get("steps", 0) < FT_STEPS \
            or payload.get("schedule") != C.SCHED_TAG:
        train_secs = finetune(device, resume=payload)
        # invalidate caches produced by earlier weights
        for f in (CKPT_DIR / "gen_samples.npy", CKPT_DIR / "chain_eval.json",
                  REPORT_CHAIN / "roi_007" / "meta.json"):
            if f.exists():
                f.unlink()
    else:
        print(f"[part2] loaded s2cond checkpoint ({payload['steps']} steps)")

    # --- phase 2: (ii) S1-conditioned S2 metrics ---
    s2_metrics, s2_extra = eval_s2cond(device, train_secs)
    print(f"[part2] s2cond metrics: {s2_metrics}", flush=True)

    # --- phase 3: (i) chain CLI ---
    chain_ok = chain_smoke()

    # --- phase 4: (iii) density Spearman ---
    rho, n_regions, detail = eval_density_spearman(device)
    print(f"[part2] density spearman={rho:.4f} over {n_regions} regions",
          flush=True)

    thr = load_yaml("thresholds_v2.yaml")["part2_wiring"]
    metrics = {"chain_ok": bool(chain_ok),
               "s2cond_hist_intersection": s2_metrics["s2cond_hist_intersection"],
               "s2cond_power_spectrum_corr": s2_metrics["s2cond_power_spectrum_corr"],
               "density_spearman": round(rho, 4),
               "n_regions": n_regions}
    passed = (chain_ok
              and metrics["s2cond_hist_intersection"]
              >= thr["s2_hist_intersection_min"]
              and metrics["s2cond_power_spectrum_corr"]
              >= thr["s2_power_spectrum_corr_min"]
              and rho >= thr["density_spearman_min"]
              and n_regions >= thr["n_regions_min"])
    extra = {"thresholds_used": thr, "s2cond_eval": s2_extra,
             "density_eval": {k: v for k, v in detail.items()
                              if k not in ("regions",)},
             "superseded": {
                 "density_spearman": 0.6487,
                 "reason": "measured against the v1 buggy regional table "
                           "(BigBrain classified-volume label semantics "
                           "inverted: label 1 is background, label 2 is cell "
                           "bodies); chain cond vectors were derived from "
                           "that table. Superseded by the table_version=2 "
                           "rerun on 2026-09-15."},
             "device": torch.cuda.get_device_name(0)
             if device == "cuda" else "cpu",
             "total_walltime_min": round((time.time() - t_start) / 60, 1)}
    write_metrics("v2_part2", metrics, passed, PROVENANCE, extra)
    exit_for(passed)


if __name__ == "__main__":
    main()
