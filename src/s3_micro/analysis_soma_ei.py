"""Decisive E/I mapping test: join official H01 soma table (with celltype)
to outgoing synapse types in the export. Excitatory cell classes
(PYRAMIDAL, SPINY_STELLATE) must make ~pure excitatory output synapses;
interneuron classes ~pure inhibitory output.
"""
import sys
sys.path.insert(0, "/workspace")
import numpy as np
import pandas as pd

syn = np.load("data/interim/s3/syn_partial.npy", mmap_mode="r")
somas = pd.read_csv("data/raw/s3/somas.csv")
print(somas["celltype"].value_counts())

# outgoing type by pre neuron id
pre = np.asarray(syn["pre"])
t = np.asarray(syn["type"])
order = np.argsort(pre, kind="stable")
pre_s, t_s = pre[order], t[order]
u, idx, cnt = np.unique(pre_s, return_index=True, return_counts=True)
sel = cnt >= 5
t1 = np.array([(t_s[i:i + c] == 1).mean() for i, c in zip(idx[sel], cnt[sel])])
cells = u[sel]

for col in ("c3_rep_strict", "c3_rep_manual"):
    sm = somas.dropna(subset=[col]).copy()
    sm[col] = sm[col].astype(np.int64)
    m = np.isin(cells, sm[col].values)
    cmap = dict(zip(sm[col].values, sm["celltype"].values))
    ct = np.array([cmap[c] for c in cells[m]])
    print(f"\n== {col}: matched {m.sum()} cells")
    for cls in np.unique(ct):
        f = t1[m][ct == cls]
        if len(f) < 5:
            continue
        print(f"  {cls:20s} n={len(f):4d}  mean type1 frac={f.mean():.3f}  "
              f"median={np.median(f):.3f}")
