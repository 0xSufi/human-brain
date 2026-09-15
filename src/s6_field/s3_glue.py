"""Glue between the wiring chain and S3 (src/s3_micro is owned by another
agent and is never modified here).

Two generator paths:

1. Conditioned (preferred): part 1's checkpoints/s3loc/model.pt — a PointDDPM
   whose cond_mlp takes a 15-d vector ([log n, log vol] + 13-d location
   conditioning: layer one-hot, z-scored log density, laminar profile; see
   src/s6_field/h01_conditioning.py). The blob stores only the DDPM
   ({ddpm, ddpm_cfg, ...}), so the v1 edge model is reused read-only from
   checkpoints/s3/model.pt and the empirical conditionals are part 1's
   CondEmpirical (src/s6_field/cond_model.py), queried by conditioning
   vector. v1's PointDDPM is instantiated and its cond_mlp layer swapped to
   the 15-d shape in-place before loading the state dict — no s3_micro edit.
   Per-parcel conditioning vectors are built with part 1's own density
   bridge (run_part1.parcel_vectors): z-scored log10 BigBrain cell fraction
   -> H01 z-density.

2. Fallback (v1): checkpoints/s3/model.pt Generator; region-dependent cell
   density is injected by rescaling the empirical cell-count conditional
   (DensityScaledEmpirical) toward a target density derived from the
   S2-generated patch.
"""
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.s3_micro import model as S3M  # noqa: E402

S3_V1 = ROOT / "checkpoints" / "s3" / "model.pt"
S3_LOC = ROOT / "checkpoints" / "s3loc" / "model.pt"

N_CELLS_MIN, N_CELLS_MAX = 200, 3500  # v1-fallback clamp (pair count bound)


class DensityScaledEmpirical:
    """Delegating wrapper around S3's Empirical: rescales n_cells (and edges
    proportionally, keeping average degree) toward a target cell density for
    the given crop volume. All other conditionals pass through untouched."""

    def __init__(self, emp, target_density: float, volume: float):
        self._emp = emp
        self._n_target = int(np.clip(round(target_density * volume),
                                     N_CELLS_MIN, N_CELLS_MAX))

    def __getattr__(self, k):
        return getattr(self._emp, k)

    def query(self, origin, rng):
        q = self._emp.query(origin, rng)
        n0 = max(q["n_cells"], 1)
        f = self._n_target / n0
        q["n_cells"] = self._n_target
        q["edges"] = int(round(q["edges"] * f))
        return q


class ConditionedS3:
    """Part-1 conditioned S3 generator assembled from s3loc DDPM + v1 edge
    model + CondEmpirical. Mirrors v1 Generator.sample_circuit, with the
    empirical query and DDPM conditioning driven by a 13-d location vector."""

    def __init__(self, device):
        from src.s3_micro import prepare_data
        from src.s6_field import cond_model, h01_conditioning

        blob = torch.load(S3_LOC, map_location=device, weights_only=False)
        cond_dim = int(blob.get("ddpm_cfg", {}).get("cond_dim", 2))
        ddpm = S3M.PointDDPM().to(device)
        if cond_dim != 2:  # swap cond_mlp to the conditioned width in-place
            dim = ddpm.cond_mlp[0].out_features
            ddpm.cond_mlp = nn.Sequential(
                nn.Linear(cond_dim, dim), nn.SiLU(),
                nn.Linear(dim, dim)).to(device)
        ddpm.load_state_dict(blob["ddpm"])
        ddpm.eval()

        v1 = torch.load(S3_V1, map_location=device, weights_only=False)
        edge = S3M.EdgeModel(**v1["edge_cfg"]).to(device)
        edge.load_state_dict(v1["edge"])
        edge.eval()

        data = prepare_data.load_crops()
        train_crops = list(data["train"])
        cond = h01_conditioning.load(data)
        emp = cond_model.CondEmpirical(train_crops, cond["train_cond"])
        self.ddpm, self.edge, self.emp = ddpm, edge, emp
        self.box = np.asarray(data["box"], np.float32)
        self.device = device
        self.cond_dim = cond_dim
        self.cond_stats = dict(
            canonical_profile=cond["train_profile"].mean(0).astype(np.float32),
            mean_crop_density=float(np.mean(
                [len(c["node_pos"]) / c["volume"] for c in train_crops])))

    def parcel_conds(self):
        """(100, 13) conditioning vectors + H01-unit density targets per
        Schaefer parcel, via part 1's bridge (z-scored log cell fraction)."""
        from src.s6_field import bigbrain_table
        from src.s6_field.run_part1 import parcel_vectors

        table, _ = bigbrain_table.load()
        conds, target, _, _ = parcel_vectors(table, self.cond_stats)
        return conds, target

    @torch.no_grad()
    def sample_circuit(self, rng, cond_vec, volume=None, box=None):
        """v1 Generator.sample_circuit body, cond_vec-driven (see module
        docstring; src/s3_micro is not modified)."""
        box = np.asarray(box if box is not None else self.box, np.float32)
        volume = float(volume) if volume is not None else float(np.prod(box))
        q = self.emp.query_cond(np.asarray(cond_vec, np.float32), rng)
        n = q["n_cells"]
        cond = torch.tensor([[math.log(n), math.log(volume),
                              *np.asarray(cond_vec, np.float32)]],
                            dtype=torch.float32, device=self.device)
        pos = self.ddpm.sample(n, cond, self.device).cpu().numpy()  # [-1,1]^3
        ii, jj = np.triu_indices(n, k=1)
        chunks = []
        for s in range(0, len(ii), 2_000_000):
            feats = torch.from_numpy(S3M.pair_features(
                pos, ii[s:s + 2_000_000], jj[s:s + 2_000_000], n, volume)
            ).to(self.device)
            chunks.append(torch.softmax(self.edge(feats, calibrate=True), -1)
                          .cpu().numpy())
        probs = np.concatenate(chunks)
        gam = float(self.edge.rate_calib.item())
        if gam != 1.0:
            probs[:, 1:] *= gam
        exp_edges = float((probs[:, 1] + probs[:, 2]
                           + 2 * probs[:, 3]).sum())
        if exp_edges > 0:
            probs[:, 1:] *= min(q["edges"] / exp_edges, 50.0)
        tot_pos = probs[:, 1:].sum(1)
        over = tot_pos > 1.0
        if over.any():
            probs[over, 1:] /= tot_pos[over, None]
            tot_pos = np.minimum(tot_pos, 1.0)
        probs[:, 0] = 1.0 - tot_pos
        u = rng.random(len(ii))
        c0 = probs[:, 0]
        c1 = c0 + probs[:, 1]
        c2 = c1 + probs[:, 2]
        m_ij = (u >= c0) & (u < c1)
        m_ji = (u >= c1) & (u < c2)
        m_both = u >= c2
        pre, post = [], []
        pre += ii[m_ij].tolist(); post += jj[m_ij].tolist()
        pre += jj[m_ji].tolist(); post += ii[m_ji].tolist()
        pre += ii[m_both].tolist(); post += jj[m_both].tolist()
        pre += jj[m_both].tolist(); post += ii[m_both].tolist()
        pre = np.array(pre, np.int32)
        post = np.array(post, np.int32)
        mult = self.emp.sample_mult(rng, len(pre))
        rep = np.repeat(np.arange(len(pre)), mult)
        pre_syn, post_syn = pre[rep], post[rep]
        etype = (rng.random(len(rep)) < q["p_exc"]).astype(np.uint8)
        size = self.emp.sample_size(rng, len(rep))
        n_bg = q["n_bg"]
        bg_etype = (rng.random(n_bg) < q["p_exc_bg"]).astype(np.uint8)
        bg_logs = self.emp.bg_logsize_pool[
            rng.integers(len(self.emp.bg_logsize_pool), size=n_bg)]
        bg_size = np.exp(bg_logs
                         + rng.normal(0, 0.02, size=n_bg)).astype(np.float32)
        pos_um = (pos + 1) / 2 * box
        return {
            "cid": -1,
            "node_pos": pos_um.astype(np.float32),
            "origin": np.zeros(3, np.float32),
            "pre": pre_syn, "post": post_syn,
            "etype": etype, "size": size,
            "bg_etype": bg_etype, "bg_size": bg_size,
            "volume": float(volume),
            "box": box,
            "cell_density": n / volume,
        }


def load_generator(device, prefer_conditioned: bool = True):
    """Return (generator, source). Tries the part-1 conditioned checkpoint
    first; any failure (absent, incompatible) falls back to the v1
    checkpoints/s3/model.pt Generator."""
    if prefer_conditioned and S3_LOC.exists():
        try:
            gen = ConditionedS3(device)
            print(f"[s3_glue] loaded conditioned generator (s3loc, "
                  f"cond_dim={gen.cond_dim})")
            return gen, "s3loc"
        except Exception as e:
            print(f"[s3_glue] s3loc unusable ({e}); falling back to v1")
    blob = torch.load(S3_V1, map_location=device, weights_only=False)
    assert blob.get("complete"), "partial v1 checkpoint"
    ddpm = S3M.PointDDPM(**blob["ddpm_cfg"]).to(device)
    ddpm.load_state_dict(blob["ddpm"])
    edge = S3M.EdgeModel(**blob["edge_cfg"]).to(device)
    edge.load_state_dict(blob["edge"])
    gen = S3M.Generator(ddpm, edge, blob["emp"],
                        np.asarray(blob["box"], np.float32), device)
    print(f"[s3_glue] loaded v1 generator from {S3_V1}")
    return gen, "s3_v1"


def empirical_density_range(gen) -> tuple[float, float]:
    """Feasible density bounds (cells/um^3) from the empirical cell-count
    pool, given the v1-fallback density wrapper's n_cells clamp."""
    vol = float(np.prod(gen.box))
    lo = max(N_CELLS_MIN / vol,
             float(np.percentile(gen.emp.n_cells_pool, 10)) / vol * 0.5)
    hi = min(N_CELLS_MAX / vol,
             float(np.percentile(gen.emp.n_cells_pool, 90)) / vol * 1.2)
    return lo, hi


def generate_circuit(gen, rng: np.random.Generator, target_density=None,
                     cond_vec=None, volume=None, box=None) -> dict:
    """Generate one circuit. Conditioned generator + cond_vec: location
    conditioning drives composition (density included). v1 fallback:
    target_density rescales the empirical cell count."""
    if isinstance(gen, ConditionedS3):
        assert cond_vec is not None, "conditioned generator needs cond_vec"
        return gen.sample_circuit(rng, cond_vec, volume=volume, box=box)
    assert target_density is not None, "v1 generator needs target_density"
    box = np.asarray(box if box is not None else gen.box, np.float32)
    volume = float(volume) if volume is not None else float(np.prod(box))
    orig_emp = gen.emp
    gen.emp = DensityScaledEmpirical(orig_emp, target_density, volume)
    try:
        crop = gen.sample_circuit(rng, volume=volume, box=box, origin=None)
    finally:
        gen.emp = orig_emp
    crop["cell_density"] = len(crop["node_pos"]) / volume
    return crop


def patch_intensity_to_density(patch_mean: float, real_patch_means,
                               gen) -> float:
    """Global monotone calibration (v1-fallback path only): map a generated
    patch's mean intensity onto the feasible H01 density range using the
    real held-out patch intensity distribution (2nd/98th percentiles)."""
    m_lo, m_hi = np.percentile(real_patch_means, [2, 98])
    d_lo, d_hi = empirical_density_range(gen)
    f = float(np.clip((patch_mean - m_lo) / max(m_hi - m_lo, 1e-6), 0, 1))
    return d_lo + f * (d_hi - d_lo)
