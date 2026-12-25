import torch,torch.nn.functional as F,numpy as np,time,sys,json,os
from sklearn.metrics import f1_score,accuracy_score
from model import build
torch.set_num_threads(1)
D=np.load('meta.npz',allow_pickle=False);y=D['y'];sp=D['sp'];X=np.load('X96.npy',mmap_mode='r')
def cap(s,n,seed=2026):
    r=np.random.default_rng(seed);o=[]
    for c in range(38):
        i=np.where((sp==s)&(y==c))[0];r.shuffle(i);o.append(i[:n])
    return np.sort(np.concatenate(o))
TR,VA,TE=cap(0,200),cap(1,40),np.where(sp==2)[0]
get=lambda i:torch.from_numpy(X[np.sort(i)]).permute(0,3,1,2).float()/255
def aug(x,g):
    B=x.shape[0]
    if torch.rand(1,generator=g)<.5:x=x.flip(3)
    x=torch.rot90(x,int(torch.randint(4,(1,),generator=g)),(2,3))
    m=torch.rand(B,generator=g)<.5;x=torch.where(m[:,None,None,None],x.flip(2),x)
    x=F.pad(x,(8,)*4,mode='reflect');a,b=torch.randint(0,17,(2,),generator=g).tolist();x=x[:,:,a:a+96,b:b+96]
    s=lambda r:1+r*(2*torch.rand(B,1,1,1,generator=g)-1)
    x=x*s(.2);mu=x.mean((1,2,3),keepdim=True);return ((x-mu)*s(.2)+mu).clamp(0,1)
def pred(m,idx):
    m.eval()
    with torch.no_grad(): return torch.cat([m(get(idx[i:i+128]).to(memory_format=torch.channels_last)) for i in range(0,len(idx),128)]).numpy()
def run(name,seed,E=15,bs=64):
    out=f'runs/{name}_{seed}'
    torch.manual_seed(seed);g=torch.Generator().manual_seed(seed);rng=np.random.default_rng(seed)
    m=build(name).to(memory_format=torch.channels_last)
    dec=[p for p in m.parameters() if p.ndim>1];nd=[p for p in m.parameters() if p.ndim<=1]
    op=torch.optim.AdamW([dict(params=dec,weight_decay=.05),dict(params=nd,weight_decay=0)],lr=3e-3)
    n=len(TR)//bs;sc=torch.optim.lr_scheduler.OneCycleLR(op,3e-3,total_steps=E*n,pct_start=.2)
    h=[];t0=time.time()
    for e in range(E):
        m.train();p=rng.permutation(TR);L=A=0
        for k in range(n):
            i=np.sort(p[k*bs:k*bs+bs]);x=aug(get(i),g).to(memory_format=torch.channels_last);t=torch.from_numpy(y[i])
            o=m(x);l=F.cross_entropy(o,t,label_smoothing=.05);op.zero_grad();l.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(),5.);op.step();sc.step();L+=l.item();A+=(o.argmax(1)==t).float().mean().item()
        v=pred(m,VA);vl=F.cross_entropy(torch.from_numpy(v),torch.from_numpy(y[VA])).item()
        h.append(dict(e=e+1,loss=L/n,acc=A/n,vloss=vl,vacc=accuracy_score(y[VA],v.argmax(1)),t=time.time()-t0));print(name,seed,h[-1],flush=True)
    o=pred(m,TE);q=o.argmax(1);r=dict(name=name,seed=seed,hist=h,acc=accuracy_score(y[TE],q),f1=f1_score(y[TE],q,average='macro'))
    print('TEST',name,seed,r['acc'],r['f1'],flush=True)
    np.save(out+'_logits.npy',o.astype(np.float32));torch.save(m.state_dict(),out+'.pt');json.dump(r,open(out+'.json','w'))
if __name__=='__main__':
    print(len(TR),len(VA),len(TE))
    import itertools
    for s,n in ([(int(q[-1]),q[:-2]) for q in sys.argv[1:]] or itertools.product(range(3),['full'])):
        if 1:
            lk=f'runs/{n}_{s}.v2lock'
            try: os.close(os.open(lk,os.O_CREAT|os.O_EXCL))
            except FileExistsError: continue
            run(n,s)
