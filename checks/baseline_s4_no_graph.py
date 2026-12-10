import sys, numpy as np, torch
sys.path.insert(0,'.')
import src.s4_dynamics.run as R
from src.s4_dynamics.model import DynamicsGNN
blob=torch.load('data/interim/s4/dataset.pt',weights_only=False,map_location='cpu'); s=blob['samples'][0]
dev=torch.device('cpu')
y=s['y'].numpy(); ctx=s['ctx'].numpy(); tgt=s['tgt'].numpy(); tt=s['t_train']; T=y.shape[1]
print('units',y.shape,'ctx',len(ctx),'tgt',len(tgt),'t_train',tt)
def mc(pred): return np.mean([R.pearson(pred[i],y[tgt[i],tt:]) for i in range(len(tgt))])
pm=y[ctx].mean(0)
print('baseline A: context population mean per clip ->',mc(np.tile(pm[tt:],(len(tgt),1))))
p=R.prep(s,dev); drive=p['drive'].cpu().numpy()  # [16,T]
X=np.c_[drive.T,np.ones(T)]
for lam in (1,10,100):
    W=np.linalg.solve(X[:tt].T@X[:tt]+lam*np.eye(X.shape[1]),X[:tt].T@y[tgt,:tt].T)
    print(f'baseline B: per-unit ridge on 16 context PCs (no graph), lam={lam} ->',mc((X[tt:]@W).T))
n_rel=len(R.edge_sets(s))
m=DynamicsGNN(2*R.K+2+R.N_PCA,s['static'].shape[1],R.HIDDEN,R.LAYERS,n_rel,R.DROPOUT).to(dev)
m.load_state_dict(torch.load('checkpoints/s4/model.pt',weights_only=True,map_location='cpu'))
print('model (real graph):',R.evaluate(m,[s],dev))
# ablation: shuffle which node each graph row/col refers to (destroys structure-activity correspondence)
g=torch.Generator().manual_seed(0); n=y.shape[0]
import copy
s2=copy.copy(s); perm=torch.randperm(n,generator=g)
s2['edge_sets']=[(perm[ei],ew) for ei,ew in R.edge_sets(s)] if 'edge_sets' in s else None
if s2['edge_sets'] is None:
    s2.pop('edge_sets'); s2['edge_index']=perm[s['edge_index']]
print('model (node-shuffled graph):',R.evaluate(m,[s2],dev))
s3=copy.copy(s)
es=[(ei[:, :1], ew[:1]*0) for ei,ew in R.edge_sets(s)]
if 'edge_sets' in s: s3['edge_sets']=es
else: s3['edge_index'],s3['edge_w']=es[0]
print('model (edges removed):',R.evaluate(m,[s3],dev))
