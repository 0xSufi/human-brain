"""Whole-brain query API (v2 part 3).

    reconstruct(x, y, z, resolution=60.0, receptor_state=None, seed=None)
        -> dict(circuit=..., activity=..., provenance=...)

Coordinates are MNI-152 mm (2009b sym space, matching the BigBrain volumes).
Cortical coordinates route through the S1->S2->S3 conditioning chain
(src/s6_field/chain.py) via the Schaefer-100 atlas; extra-cortical
coordinates (subcortex, cerebellum, white matter) use the local BigBrain
classified-volume cell fraction as the density target for the S3 generator
(documented degraded path — no S1 embedding exists there).

receptor_state: None or {"delta": fractional serotonin-field perturbation}.
Activity is the S5-convention rate-network simulation on the generated
circuit with serotonin gain modulation (same convention as src/demo).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np

from src.s5_chemical import fields as F5

S6_RAW = ROOT / "data" / "raw" / "s6"
ATLAS = S6_RAW / "schaefer100_7net_2mm.nii.gz"
CLS_VOL = S6_RAW / "full_cls_400um_2009b_sym.nii.gz"

_cache: dict = {}


def _atlas():
    if "atlas" not in _cache:
        import nibabel as nib
        img = nib.load(str(ATLAS))
        _cache["atlas"] = (np.asarray(img.dataobj).astype(np.int16),
                           img.affine)
    return _cache["atlas"]


def _cls():
    if "cls" not in _cache:
        import nibabel as nib
        img = nib.load(str(CLS_VOL))
        _cache["cls"] = (np.asarray(img.dataobj), img.affine)
    return _cache["cls"]


def localize(x: float, y: float, z: float) -> dict:
    """MNI mm -> Schaefer-100 parcel (cortical) or None (extra-cortical)."""
    lab_vol, affine = _atlas()
    ijk = np.round(np.linalg.inv(affine) @ np.array([x, y, z, 1.0]))[:3].astype(int)
    if np.any(ijk < 0) or np.any(ijk >= lab_vol.shape):
        return {"roi": None, "label": -1, "reason": "outside atlas volume"}
    label = int(lab_vol[tuple(ijk)])
    if label <= 0:
        return {"roi": None, "label": 0, "reason": "not a cortical parcel "
                "(subcortex/cerebellum/WM/CSF)"}
    return {"roi": label - 1, "label": label}


def local_cell_fraction(x: float, y: float, z: float, radius_mm: float = 4.0) -> float:
    """BigBrain classified-volume cell-body fraction in a ball around the point."""
    vol, affine = _cls()
    center = np.linalg.inv(affine) @ np.array([x, y, z, 1.0])
    res = abs(affine[0, 0])  # 0.4 mm isotropic
    r = max(int(round(radius_mm / res)), 1)
    c = center[:3].astype(int)
    lo = np.maximum(c - r, 0)
    hi = np.minimum(c + r + 1, vol.shape)
    block = vol[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
    tissue = block > 1  # verified: 1 = background, 2..9 = tissue classes
    if tissue.sum() == 0:
        return 0.0
    return float((block[tissue] == 2).mean())  # 2 = cell bodies (verified)


def _get_chain():
    if "chain" not in _cache:
        from src.s6_field import chain
        _cache["chain"] = chain
    return _cache["chain"]


def _get_s3():
    if "s3" not in _cache:
        from src.s6_field import s3_glue
        device = "cuda" if _torch_cuda() else "cpu"
        gen, src = s3_glue.load_generator(device)  # returns (generator, source)
        _cache["s3"] = (s3_glue, gen, device)
    return _cache["s3"]


def _torch_cuda() -> bool:
    import torch
    return torch.cuda.is_available()


def _simulate_activity(circuit: dict, modulation: float, seed: int):
    """S5-convention E/I rate simulation (shared code with src/demo)."""
    import torch
    from src.demo.run_demo import signed_weights, simulate
    torch.manual_seed(seed)  # simulate() draws from torch's global RNG
    rng = np.random.default_rng(seed)
    W = signed_weights(circuit)
    n = W.shape[0]
    gain = np.full(n, 1.0 + 0.6 * modulation, dtype=np.float32)
    device = "cuda" if _torch_cuda() else "cpu"
    return simulate(W, gain, rng, device)


def reconstruct(x: float, y: float, z: float, resolution: float = 60.0,
                receptor_state: dict | None = None, seed: int | None = None
                ) -> dict:
    """Query the generative brain field at an MNI coordinate."""
    t0 = time.time()
    seed = 20260914 if seed is None else int(seed)
    import torch
    torch.manual_seed(seed)  # S3 DDIM sampling draws from torch's global RNG
    loc = localize(x, y, z)

    field = F5.load_serotonin_field()
    delta = 0.0 if receptor_state is None else float(receptor_state.get("delta", 0.0))
    pert = F5.perturb_field(field, delta) if delta else field

    if loc["roi"] is not None:
        roi = loc["roi"]
        meta = _get_chain().run(roi, seed=seed)  # S1 -> S2 -> S3
        circuit_path = ROOT / "report" / "chain" / f"roi_{roi:03d}" / "circuit.npz"
        c = np.load(circuit_path)
        circuit = {k: c[k] for k in c.files}
        modulation = float(F5.modulation_vector(
            {"field": pert["field"] if isinstance(pert, dict) else pert,
             "weights": field["weights"]})[roi]) if roi < 200 else 0.0
        path = "cortical_chain (S1 embedding -> S2 patch -> S3 circuit)"
    else:
        s3_glue, gen, _ = _get_s3()
        frac = local_cell_fraction(x, y, z)
        rng = np.random.default_rng(seed)
        if gen.__class__.__name__ == "ConditionedS3":
            # same density bridge as part1's parcel_vectors: z-scored log10
            # cell fraction + canonical laminar profile (no layer structure
            # outside cortex -> canonical H01 profile; documented)
            from src.s6_field import bigbrain_table
            table, _ = bigbrain_table.load()
            fracs = np.asarray(table["cell_fraction"])
            mu = np.log10(fracs).mean()
            sd = np.log10(fracs).std() + 1e-9
            z = (np.log10(max(frac, 1e-4)) - mu) / sd
            prof = gen.cond_stats["canonical_profile"]
            onehot = np.zeros(6, np.float32)
            onehot[int(np.argmax(prof))] = 1.0
            cond_vec = np.concatenate([onehot, [z], prof]).astype(np.float32)
            circuit = s3_glue.generate_circuit(gen, rng, cond_vec=cond_vec)
        else:
            lo, hi = s3_glue.empirical_density_range(gen)
            target = lo + min(frac / 0.45, 1.0) * (hi - lo)
            circuit = s3_glue.generate_circuit(gen, rng, target)
        modulation = float(np.mean(F5.modulation_vector(
            {"field": pert["field"] if isinstance(pert, dict) else pert,
             "weights": field["weights"]})))
        path = ("extra-cortical fallback (local BigBrain cell fraction -> "
                "conditioned S3 density); " + loc["reason"])

    activity = _simulate_activity(circuit, modulation, seed)
    return {
        "circuit": circuit,
        "activity": activity,
        "provenance": {
            "coordinate_mni_mm": [x, y, z],
            "resolution_um": resolution,
            "localization": loc,
            "generator_path": path,
            "receptor_state": receptor_state,
            "serotonin_modulation": modulation,
            "seed": seed,
            "latency_s": time.time() - t0,
        },
    }
