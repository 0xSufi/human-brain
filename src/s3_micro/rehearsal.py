"""End-to-end rehearsal on the prepared full-data crops: short training ->
generation -> metrics. Does not touch the real checkpoint. Debug tool only.
"""
import sys, time
sys.path.insert(0, "/workspace")
import numpy as np
import torch

from src.s3_micro import prepare_data as P, model as M, metrics as MX, run as R

d = np.load("data/interim/s3/crops.npz", allow_pickle=True)
train_crops = [dict(c) for c in d["train"]]
val_crops = [dict(c) for c in d["val"]]
box = d["box"]
print(f"crops: {len(train_crops)} train / {len(val_crops)} val", flush=True)

device = "cuda"
R.DDPM_EPOCHS = 1
R.EDGE_EPOCHS = 1
ddpm = M.PointDDPM().to(device)
edge = M.EdgeModel().to(device)
emp = M.Empirical(train_crops)
t0 = time.time()
ddpm = R.train_ddpm(ddpm, train_crops, P.CROP_SIDE_UM, device)
print(f"ddpm 1 epoch {time.time()-t0:.0f}s", flush=True)
t0 = time.time()
edge = R.train_edge(edge, train_crops, P.CROP_SIDE_UM, device)
print(f"edge 1 epoch {time.time()-t0:.0f}s", flush=True)

gen = M.Generator(ddpm, edge, emp, box, device)
rng = np.random.default_rng(1)
t0 = time.time()
gen_crops = [gen.sample_circuit(rng, volume=c["volume"], box=c["box"])
             for c in val_crops[:10]]
print(f"gen 10 circuits {time.time()-t0:.0f}s", flush=True)
g = gen_crops[0]
print("gen0 nodes", len(g["node_pos"]), "graph_syn", len(g["etype"]),
      "bg_syn", len(g["bg_etype"]), flush=True)
t0 = time.time()
metrics, extras = MX.compute_metrics(gen_crops, val_crops[:10])
print("metrics time %.0fs" % (time.time() - t0), flush=True)
print(metrics, flush=True)
print(extras, flush=True)
