"""Ad-hoc analysis: parse available shards, cache partial table, test per-cell
E/I purity of outgoing synapses (interneurons should be ~15-20% of cells and
make ~pure inhibitory output; pyramidal cells ~pure excitatory output)."""
import sys
sys.path.insert(0, "/workspace")
from pathlib import Path
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from src.s3_micro.prepare_data import parse_shard

shards = [p for p in sorted(Path("data/raw/s3").glob("export*"))
          if not p.name.endswith((".json", ".part"))]
print("shards:", len(shards), flush=True)
with ProcessPoolExecutor(10) as ex:
    parts = list(ex.map(parse_shard, shards))
syn = np.concatenate(parts)
np.save("data/interim/s3/syn_partial.npy", syn)
print("synapses:", len(syn), flush=True)

pre = syn["pre"]
t = syn["type"]
order = np.argsort(pre, kind="stable")
pre_s = pre[order]
t_s = t[order]
u, idx, cnt = np.unique(pre_s, return_index=True, return_counts=True)
sel = cnt >= 15
t1frac = np.array([(t_s[i:i + c] == 1).mean()
                   for i, c in zip(idx[sel], cnt[sel])])
print("cells with >=15 sampled outgoing synapses:", len(t1frac), flush=True)
hist, _ = np.histogram(t1frac, bins=[0, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1.0001])
print("t1-fraction histogram:", hist, flush=True)
pure1 = (t1frac >= 0.9).sum()
pure2 = (t1frac <= 0.1).sum()
print(f"pure type1-output cells: {pure1} ({pure1/len(t1frac)*100:.1f}%), "
      f"pure type2-output cells: {pure2} ({pure2/len(t1frac)*100:.1f}%)", flush=True)
