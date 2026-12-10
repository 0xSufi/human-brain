import numpy as np, yaml
fc=np.load('data/interim/s1/fc.npy'); seed=int(yaml.safe_load(open('configs/pipeline.yaml'))['seed'])
order=np.random.RandomState(seed).permutation(len(fc)); tr,te=order[:40],order[40:]
iu=np.triu_indices(100,1); ut=fc[:,iu[0],iu[1]].astype(np.float64)
z=np.load('checkpoints/s1dit/eval_cache.npz'); pred=z['pred_raw_ut']; samp=z['samples_raw_ut']
assert list(z['test_idx'])==list(te)
gm=np.tanh(np.arctanh(np.clip(ut[tr],-.999,.999)).mean(0))
C=np.array([[np.corrcoef(pred[k],ut[s])[0,1] for s in te] for k in range(10)])
print('DiT: r(pred_k, own subject)=%.4f  r(pred_k, other test subjects)=%.4f'%(np.diag(C).mean(),(C.sum()-np.trace(C))/90))
print('identification acc (pred_k best matches own subj):',np.mean(C.argmax(1)==np.arange(10)))
# residual after removing group mean
R=np.array([[np.corrcoef(pred[k]-gm,ut[s]-gm)[0,1] for s in te] for k in range(10)])
print('mean-removed: own=%.4f other=%.4f'%(np.diag(R).mean(),(R.sum()-np.trace(R))/90))
print('r(pred, group mean):',np.round([np.corrcoef(p,gm)[0,1] for p in pred],3))
def cosm(A,B): A=A/np.linalg.norm(A,axis=1,keepdims=True);B=B/np.linalg.norm(B,axis=1,keepdims=True);return A@B.T
cs=cosm(samp.reshape(-1,samp.shape[-1]),ut[tr]).max(1)
print('individual samples: nearest-train cosine min/median/max',cs.min().round(3),np.median(cs).round(3),cs.max().round(3))
print('real held-out subjects nearest-train cosine max',cosm(ut[te],ut[tr]).max(1).max().round(3),' real train-train nearest (excluding self) median',np.median(np.sort(cosm(ut[tr],ut[tr]),1)[:,-2]).round(3))
