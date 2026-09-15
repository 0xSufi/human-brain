"""S1-conditioned S2 wrapper (v2 part 2).

CondProjector maps a 128-d S1 region embedding to the S2 UNet's cond_dim
additive vector. Its final layer is zero-initialized, so a freshly built
projector leaves the v1 S2 checkpoint bit-identical in behavior; fine-tuning
(run_part2.py) then learns the conditioning. Checkpoints live in
checkpoints/s2cond/ and never overwrite checkpoints/s2/.
"""
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.s2_meso.model import COND_DIM, DDPM, UNet3D  # noqa: E402

CKPT_DIR = ROOT / "checkpoints" / "s2cond"
S2_BASE = ROOT / "checkpoints" / "s2" / "unet.pt"
INTERIM6 = ROOT / "data" / "interim" / "s6field"
SCHED_TAG = "s2cond_ft_v1"


class CondProjector(nn.Module):
    def __init__(self, d_in: int = 128, d_out: int = COND_DIM, hid: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, hid), nn.SiLU(), nn.Linear(hid, d_out))
        nn.init.zeros_(self.net[2].weight)
        nn.init.zeros_(self.net[2].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def load_region_emb() -> np.ndarray:
    p = INTERIM6 / "s1_region_emb.npy"
    if not p.exists():
        from src.s6_field import prep_cond
        prep_cond.main()
    return np.load(p)


def load_s2cond(device, require_trained: bool = True):
    """Return (unet, proj, ddpm, payload). Falls back to the v1 checkpoint
    plus a fresh zero-init projector only when require_trained=False."""
    unet = UNet3D().to(device)
    proj = CondProjector().to(device)
    path = CKPT_DIR / "unet.pt"
    payload = None
    if path.exists():
        payload = torch.load(path, map_location=device)
        unet.load_state_dict(payload["model"])
        proj.load_state_dict(payload["proj"])
    else:
        assert not require_trained, f"missing conditioned checkpoint {path}"
        base = torch.load(S2_BASE, map_location=device)
        unet.load_state_dict(base["model"])
    unet.eval()
    proj.eval()
    return unet, proj, DDPM(device), payload


def roi_inputs(roi: int):
    """ROI index -> (octant label, S1 embedding row) conditioning pair."""
    emb = load_region_emb()
    cents = prep_centroids()
    from src.s6_field.prep_cond import octant_of
    label = int(octant_of(cents[roi])[0])
    return label, emb[roi]


def prep_centroids() -> np.ndarray:
    from src.s6_field.prep_cond import load_centroids
    return load_centroids()
