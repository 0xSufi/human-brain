"""Server-side trainer: trains the S2 UNet and saves checkpoints/s2/unet.pt.
Mirrors run.py's hyperparameters; run.py will load the cached checkpoint."""
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.s2_meso.model import DDPM, UNet3D  # noqa: E402

INTERIM = Path("/tmp/s2_meso/data/interim/s2")
CKPT = Path("/tmp/s2_meso/checkpoints/s2/unet.pt")
BATCH, STEPS, LR = 32, 4000, 2e-4

device = "cuda"
x = np.load(INTERIM / "train_patches.npy").astype(np.float32)
y = np.load(INTERIM / "train_labels.npy")
model = UNet3D().to(device)
ddpm = DDPM(device)
opt = torch.optim.AdamW(model.parameters(), lr=LR)
xb = torch.from_numpy(x[:, None])
yb = torch.from_numpy(y)
g = torch.Generator().manual_seed(20260914)
t0 = time.time()
for step in range(1, STEPS + 1):
    idx = torch.randint(0, len(xb), (BATCH,), generator=g)
    loss = ddpm.loss(model, xb[idx].to(device), yb[idx].to(device))
    opt.zero_grad()
    loss.backward()
    opt.step()
    if step % 500 == 0:
        print(f"step {step}/{STEPS} loss {loss.item():.4f} ({time.time()-t0:.0f}s)", flush=True)
CKPT.parent.mkdir(parents=True, exist_ok=True)
torch.save({"model": model.state_dict(), "steps": STEPS}, CKPT)
print(f"saved {CKPT} in {time.time()-t0:.0f}s")
