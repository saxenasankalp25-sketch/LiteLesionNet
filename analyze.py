import json,glob,numpy as np,torch
from sklearn.metrics import accuracy_score,precision_recall_fscore_support as prf,balanced_accuracy_score
from train import y,TE,X,pred
from model import build
import scipy.stats as st
yt=y[TE];R={}
P={}
for n in ['base','lamnp','eca_graph','eca_lam','full','noprior','shuf05','mbv3s','mbv2']:
    r=[]
    for s in range(3):
        try:q=np.load(f'runs/{n}_{s}_logits.npy').argmax(1);json.load(open(f'runs/{n}_{s}.json'))
        except Exception:continue
        P[n,s]=q;p=prf(yt,q,average='macro',zero_division=0);r.append([accuracy_score(yt,q),p[0],p[1],p[2]])
    r=np.array(r)*100;R[n]=dict(k=len(r),mean=r.mean(0).tolist(),sd=(r.std(0,ddof=1) if len(r)>1 else r.std(0)).tolist(),runs=r.tolist())
    print(n,len(r),r.mean(0).round(2),np.array(R[n]['sd']).round(2),r[:,0].round(2),r[:,3].round(2))
# paired leaf-image bootstrap of acc / macroF1 differences vs full, pooled over seeds
D=np.load('meta.npz');g=D['G'][TE];ug,gi=np.unique(g,return_inverse=True)
rng=np.random.default_rng(0)
def f1w(q,w):
    tp=np.bincount(yt,w*(q==yt),38);pp=np.bincount(q,w,38);ap=np.bincount(yt,w,38);return (2*tp/np.maximum(pp+ap,1e-9)).mean()
W=[np.bincount(rng.integers(len(ug),size=len(ug)),minlength=len(ug))[gi].astype(float) for _ in range(1000)]
sd=[s for s in range(3) if ('noprior',s) in P]
for n in R:
    if n=='noprior':continue
    ss=[s for s in sd if (n,s) in P]
    da=[np.mean([(w*((P['noprior',s]==yt)*1.-(P[n,s]==yt))).sum()/w.sum() for s in ss])*100 for w in W]
    df=[np.mean([f1w(P['noprior',s],w)-f1w(P[n,s],w) for s in ss])*100 for w in W[:400]]
    R[n]['dacc']=np.percentile(da,[2.5,50,97.5]).tolist();R[n]['df1']=np.percentile(df,[2.5,50,97.5]).tolist();print('LLN -',n,np.round(R[n]['dacc'],2),np.round(R[n]['df1'],2))
json.dump(R,open('summary.json','w'))
