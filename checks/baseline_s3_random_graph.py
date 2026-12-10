import sys, numpy as np
sys.path.insert(0,'.')
from src.s3_micro import prepare_data, metrics as MX
d=prepare_data.load_crops(); tr=list(d['train']); va=list(d['val'])
print('n train/val',len(tr),len(va))
rng=np.random.default_rng(1)
pool=np.concatenate([c['size'] for c in tr[:400]]); bgpool=np.concatenate([c['bg_size'] for c in tr[:400]])
pe=np.concatenate([c['etype'] for c in tr]).mean(); pebg=np.concatenate([c['bg_etype'] for c in tr]).mean()
def er(v, T):
    n=len(T['node_pos']); keep=T['pre']!=T['post']
    key=np.unique(T['pre'][keep].astype(np.int64)*n+T['post'][keep]); m=len(key); nsyn=int(keep.sum())
    i=rng.integers(0,n,m*2); j=rng.integers(0,n,m*2); ok=i!=j; i,j=i[ok][:m],j[ok][:m]
    pick=np.concatenate([np.arange(len(i)), rng.integers(0,max(len(i),1),max(nsyn-len(i),0))]) if len(i) else np.zeros(0,int)
    nb=len(T['bg_etype'])
    return dict(node_pos=rng.random((n,3)).astype(np.float32),pre=i[pick],post=j[pick],
        etype=(rng.random(len(pick))<pe).astype(np.uint8),size=rng.choice(pool,len(pick)),
        bg_etype=(rng.random(nb)<pebg).astype(np.uint8),bg_size=rng.choice(bgpool,nb),volume=v['volume'])
base=[er(v, tr[rng.integers(len(tr))]) for v in va]
print('BASELINE random graph + random-train-crop counts:',MX.compute_metrics(base,va,seed=20260914))
# spatial leakage: nearest train crop distance for val crops
to=np.stack([c['origin'] for c in tr]); vo=np.stack([c['origin'] for c in va])
dm=np.array([np.sort(np.linalg.norm(to-o,axis=1))[0] for o in vo])
print('val crop -> nearest train crop origin distance um: median',np.median(dm),'max',dm.max(),'box',d['box'])
gen=[dict(c) for c in np.load('checkpoints/s3/gen_val_crops.npz',allow_pickle=True)['gen']]
print('MODEL:',MX.compute_metrics(gen,va,seed=20260914)[0])
# per-crop agreement: does the model beat copying the nearest train crop's density?
dv=np.array([(len(c['etype'])+len(c['bg_etype']))/c['volume'] for c in va])
dg=np.array([(len(c['etype'])+len(c['bg_etype']))/c['volume'] for c in gen])
dn=np.array([(len(tr[k]['etype'])+len(tr[k]['bg_etype']))/tr[k]['volume'] for k in [np.argmin(np.linalg.norm(to-o,axis=1)) for o in vo]])
print('per-crop density corr: model vs val %.3f ; nearest-train-crop copy vs val %.3f'%(np.corrcoef(dg,dv)[0,1],np.corrcoef(dn,dv)[0,1]))
