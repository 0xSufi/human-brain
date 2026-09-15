"""Perisomatic E/I test: synapses landing on the soma-containing c3 segment
within ~15 um of the official soma centroid are perisomatic, hence
predominantly inhibitory (basket-cell input). The dominant export `type`
value in this set is inhibitory.
"""
import sys
sys.path.insert(0, "/workspace")
import numpy as np
import pandas as pd

syn = np.load("data/interim/s3/syn_partial.npy", mmap_mode="r")
somas = pd.read_csv("data/raw/s3/somas.csv")

post = np.asarray(syn["post"])
t = np.asarray(syn["type"])
# synapse positions back in voxel units (x,y at 8nm, z at 33nm)
sx = np.asarray(syn["x"]) / 8e-3
sy = np.asarray(syn["y"]) / 8e-3
sz = np.asarray(syn["z"]) / 33e-3

sm = somas.dropna(subset=["c3_rep_strict"]).copy()
sm["c3_rep_strict"] = sm["c3_rep_strict"].astype(np.int64)

# index synapses by post id
order = np.argsort(post, kind="stable")
post_s = post[order]
u, idx, cnt = np.unique(post_s, return_index=True, return_counts=True)
pos_in_u = {v: i for i, v in enumerate(u)}

# only neurons (skip glia)
sm = sm[sm["celltype"].isin(["PYRAMIDAL", "INTERNEURON", "SPINY_STELLATE",
                             "SPINY_ATYPICAL", "UNCLASSIFIED_NEURON",
                             "C_SHAPED"])]
t1_count, t2_count = 0, 0
per_soma_frac = []
R_VOX = np.array([15e3 / 8, 15e3 / 8, 15e3 / 33.0])  # 15um in voxels
for _, row in sm.iterrows():
    cid = row["c3_rep_strict"]
    j = pos_in_u.get(cid)
    if j is None:
        continue
    i0, c = idx[j], cnt[j]
    sel = order[i0:i0 + c]
    dx = sx[sel] - row["x"]
    dy = sy[sel] - row["y"]
    dz = sz[sel] - row["z"]
    near = (dx / R_VOX[0]) ** 2 + (dy / R_VOX[1]) ** 2 + (dz / R_VOX[2]) ** 2 < 1
    tt = t[sel][near]
    if len(tt) >= 3:
        t1_count += int((tt == 1).sum())
        t2_count += int((tt == 2).sum())
        per_soma_frac.append((tt == 1).mean())
per_soma_frac = np.array(per_soma_frac)
print(f"somas with >=3 perisomatic synapses: {len(per_soma_frac)}")
print(f"perisomatic synapses: type1={t1_count} type2={t2_count}")
print(f"mean per-soma type1 fraction: {per_soma_frac.mean():.3f}, "
      f"median {np.median(per_soma_frac):.3f}")
