import numpy as np,torch,torch.nn.functional as F,json,time
from train import TE,y,get
from model import build
torch.set_num_threads(1)
rng=np.random.default_rng(5);sub=np.sort(np.concatenate([rng.permutation(TE[y[TE]==c])[:50] for c in range(38)]));yt=y[sub];x=get(sub)
g=torch.Generator().manual_seed(0);nz=torch.randn(x.shape,generator=g)
def blur(x,s):
    if s==0:return x
    k=torch.exp(-torch.arange(-6,7)**2/(2*s*s));k=k/k.sum();w=k.view(1,1,1,-1).expand(3,1,1,-1)
    return F.conv2d(F.conv2d(F.pad(x,(6,)*4,mode='reflect'),w,groups=3),w.transpose(2,3),groups=3)
C={'Gaussian noise (σ)':([0,.02,.04,.08],lambda s:(x+s*nz).clamp(0,1)),'Gaussian blur (σ, px)':([0,.5,1,1.5],lambda s:blur(x,s)),'Brightness factor':([1,.8,.6,.4],lambda s:x*s)}
R={'n':len(sub)}
for n in ['noprior','base','lamnp','eca_graph','shuf05','mbv3s','mbv2']:
    ms=[]
    for s in range(3):
        try:m=build(n);m.load_state_dict(torch.load(f'runs/{n}_{s}.pt'));ms.append(m.eval())
        except FileNotFoundError:pass
    R[n]={}
    for c,(L,f) in C.items():
        R[n][c]=[]
        for s in L:
            z=f(s)
            with torch.no_grad():a=[np.mean(np.concatenate([m(z[i:i+128]).argmax(1).numpy() for i in range(0,len(z),128)])==yt)*100 for m in ms]
            R[n][c].append([float(np.mean(a)),float(np.std(a,ddof=1)) if len(a)>1 else 0])
        print(n,c,[round(v[0],1) for v in R[n][c]],flush=True)
R['levels']={c:v[0] for c,v in C.items()}
json.dump(R,open('robust.json','w'))
