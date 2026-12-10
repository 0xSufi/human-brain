import sys, numpy as np, yaml
sys.path.insert(0, '.')
from scipy.ndimage import gaussian_filter
# ---- S1: group-mean baseline
sc=np.load('data/interim/s1/sc.npy'); fc=np.load('data/interim/s1/fc.npy')
seed=int(yaml.safe_load(open('configs/pipeline.yaml'))['seed'])
order=np.random.RandomState(seed).permutation(len(fc)); tr,te=order[:40],order[40:]
iu=np.triu_indices(fc.shape[-1],1); ut=fc[:,iu[0],iu[1]].astype(np.float64)
z=np.arctanh(np.clip(ut,-.999,.999)); gm=np.tanh(z[tr].mean(0))
rs=[np.corrcoef(gm,ut[i])[0,1] for i in te]
print('S1 seed',seed,'group-mean baseline r=',np.mean(rs),np.round(rs,4))
# memorization gate for the group mean / between real subjects
def cos(a,b): return a@b/np.linalg.norm(a)/np.linalg.norm(b)
print('S1 group-mean max cosine to a train subj:',max(cos(gm,ut[i]) for i in tr))
print('S1 real test subj: max cosine to nearest train subj:',np.round([max(cos(ut[j],ut[i]) for i in tr) for j in te],3))
# ---- S2: smoothed-noise baseline with the same calibration
from src.s2_meso import metrics as M
from src.s2_meso.run import calibrate_intensity
real=np.load('data/interim/s2/heldout_patches.npy').astype(np.float32); rl=np.load('data/interim/s2/heldout_labels.npy')
rng=np.random.default_rng(0); labels=rng.choice(rl,64,replace=True)
for sig in (1.0,2.0,3.0):
    noise=np.stack([gaussian_filter(rng.standard_normal(real.shape[1:]),sig) for _ in range(64)]).astype(np.float32)
    noise=(noise-noise.min())/(noise.max()-noise.min())
    cal=calibrate_intensity(noise,real,rl,labels)
    print(f'S2 smoothed-noise sigma={sig}: raw hist={M.hist_intersection(noise,real)[0]:.3f} calibrated hist={M.hist_intersection(cal,real)[0]:.3f} spec={M.power_spectrum_corr(cal,real)[0]:.3f}')
gen=np.load('checkpoints/s2/gen_samples.npy').astype(np.float32)
print('S2 model raw hist/spec',M.hist_intersection(gen,real)[0],M.power_spectrum_corr(gen,real)[0])
tr_p=np.load('data/interim/s2/train_patches.npy')[:64].astype(np.float32)
print('S2 real train patches vs heldout hist/spec',M.hist_intersection(tr_p,real)[0],M.power_spectrum_corr(tr_p,real)[0])
