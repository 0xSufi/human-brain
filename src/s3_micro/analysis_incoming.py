"""Incoming-synapse E/I composition onto soma-containing c3 segments, by
official celltype. Dendritic/somatic input to both pyramidal cells and
interneurons is majority excitatory (~75-85%), so the majority type here is
excitatory. Combined with the perisomatic test (type1 dominant = inhibitory)
this pins the mapping.
"""
import sys
sys.path.insert(0, "/workspace")
import numpy as np
import pandas as pd

syn = np.load("data/interim/s3/syn_partial.npy", mmap_mode="r")
somas = pd.read_csv("data/raw/s3/somas.csv")

post = np.asarray(syn["post"])
t = np.asarray(syn["type"])
order = np.argsort(post, kind="stable")
post_s, t_s = post[order], t[order]
u, idx, cnt = np.unique(post_s, return_index=True, return_counts=True)
sel = cnt >= 10
t1frac = np.array([(t_s[i:i + c] == 1).mean() for i, c in zip(idx[sel], cnt[sel])])
cells = u[sel]

for col in ("c3_rep_strict",):
    sm = somas.dropna(subset=[col]).copy()
    sm[col] = sm[col].astype(np.int64)
    m = np.isin(cells, sm[col].values)
    cmap = dict(zip(sm[col].values, sm["celltype"].values))
    ct = np.array([cmap[c] for c in cells[m]])
    print(f"== {col}: matched {m.sum()} soma segments with >=10 sampled inputs")
    for cls in ("PYRAMIDAL", "INTERNEURON", "SPINY_STELLATE", "SPINY_ATYPICAL",
                "ASTROCYTE", "OLIGO"):
        f = t1frac[m][ct == cls]
        if len(f) < 5:
            continue
        print(f"  {cls:15s} n={len(f):4d}  mean type1 frac={f.mean():.3f} "
              f"median={np.median(f):.3f}")
