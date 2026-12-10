import sys, numpy as np, torch
sys.path.insert(0,'.')
from src.demo.run_demo import simulate
from src.s5_chemical import fields as F5
W=np.load('report/demo/circuit.npz')['W']; n=W.shape[0]
f=F5.load_serotonin_field(); print('Schaefer-200 field names at idx 0,49,50,99:',[f['parcel_names'][i] for i in (0,49,50,99)])
rng=np.random.default_rng(0); torch.manual_seed(0)
g=np.full(n,1+0.6*(-0.848),np.float32); gp=np.full(n,1+0.6*(-0.772),np.float32)
a=simulate(W,g,rng,'cpu').mean(1); b=simulate(W,g,rng,'cpu').mean(1); c=simulate(W,g,rng,'cpu').mean(1); p=simulate(W,gp,rng,'cpu').mean(1)
ref=np.abs(b-a)
print('NULL (no perturbation, third baseline run): frac "changed" = %.3f'%np.mean(np.abs(c-a)>ref))
print('PERTURBED (+50%% 5-HT):                      frac "changed" = %.3f'%np.mean(np.abs(p-a)>ref))
